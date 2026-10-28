"""Phase 6: XGBoost training and prediction for HydroBC."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from time import perf_counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from hydrobc.evaluation import deterministic_metrics


@dataclass(frozen=True)
class ModelTrainingDiagnostics:
    """Training diagnostics for one XGBoost model."""

    model_key: str
    model_mode: str
    ensemble_strategy: str
    target_mode: str
    objective: str
    early_stopping_strategy: str
    validation_fold: int | None
    cv_folds_used: tuple[int, ...]
    n_train_rows: int
    n_validation_rows: int
    n_final_rows: int
    n_features_requested: int
    n_features_used: int
    excluded_all_missing_features: tuple[str, ...]
    best_iteration: int
    best_score: float | None
    fit_seconds_initial: float
    fit_seconds_refit: float
    fit_seconds_total: float
    target_mean: float
    target_std: float
    target_p01: float
    target_p50: float
    target_p99: float


@dataclass(frozen=True)
class TrainingRunDiagnostics:
    """Training diagnostics for a global or month-specific model set."""

    continent: str
    model_mode: str
    ensemble_strategy: str
    target_mode: str
    split_scheme: str
    models_trained: tuple[str, ...]
    feature_scaling: str
    prediction_floor_strategy: str
    total_fit_seconds: float
    training_wall_seconds: float


def load_feature_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def feature_names_for_mode(manifest: Mapping[str, Any], model_mode: str) -> list[str]:
    """Return the explicit Phase-5 feature list for one model mode."""
    features = [
        *manifest["static_features"],
        *manifest["initial_condition_features"],
        *manifest["forecast_features"],
    ]
    if model_mode == "global":
        features.extend(manifest["temporal_features_global"])
    elif model_mode == "by_initial_month":
        features.extend(manifest["temporal_features_by_initial_month"])
    else:
        raise ValueError(f"Unknown model mode: {model_mode}")
    # Preserve order while removing accidental duplicates.
    return list(dict.fromkeys(str(v) for v in features))


def _objective_for_month(training_cfg: Mapping[str, Any], month: int | None) -> str:
    default = str(training_cfg.get("objective", "reg:squarederror"))
    if month is None:
        return default
    overrides = training_cfg.get("objective_by_initial_month", {})
    if isinstance(overrides, Mapping):
        value = overrides.get(str(int(month)), overrides.get(int(month)))
        if value:
            return str(value)
    return default


def _params_for_month(training_cfg: Mapping[str, Any], month: int | None) -> dict[str, Any]:
    params = dict(training_cfg.get("xgboost_params", {}))
    if month is not None:
        overrides = training_cfg.get("params_by_initial_month", {})
        if isinstance(overrides, Mapping):
            specific = overrides.get(str(int(month)), overrides.get(int(month)))
            if isinstance(specific, Mapping):
                params.update(specific)
    params["objective"] = _objective_for_month(training_cfg, month)
    params.setdefault("tree_method", "hist")
    params.setdefault("n_estimators", 2000)
    params.setdefault("learning_rate", 0.03)
    params.setdefault("max_depth", 8)
    params.setdefault("min_child_weight", 10.0)
    params.setdefault("subsample", 0.8)
    params.setdefault("colsample_bytree", 0.8)
    params.setdefault("reg_lambda", 1.0)
    params.setdefault("reg_alpha", 0.0)
    params.setdefault("max_bin", 256)
    params.setdefault("random_state", int(training_cfg.get("random_seed", 42)))
    params.setdefault("eval_metric", str(training_cfg.get("eval_metric", "rmse")))
    n_jobs = training_cfg.get("n_jobs", "auto")
    if n_jobs == "auto" or n_jobs is None:
        n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    params.setdefault("n_jobs", int(n_jobs))
    device = training_cfg.get("device", "cpu")
    if device:
        params.setdefault("device", str(device))
    return params


def _training_label(frame: pd.DataFrame, target: str, target_mode: str) -> np.ndarray:
    observed = frame[target].to_numpy(dtype=np.float32)
    if target_mode == "direct":
        return observed
    if target_mode == "residual":
        if "Streamflow" not in frame:
            raise ValueError("Residual training requires the Streamflow predictor in mm/day.")
        return observed - frame["Streamflow"].to_numpy(dtype=np.float32)
    if target_mode == "log_residual":
        if "Streamflow" not in frame:
            raise ValueError("Log-residual training requires the Streamflow predictor in mm/day.")
        raw = frame["Streamflow"].to_numpy(dtype=np.float32)
        if np.any(observed < 0) or np.any(raw < 0):
            raise ValueError("Log-residual training requires non-negative observed and raw streamflow.")
        return (np.log1p(observed.astype(np.float64)) - np.log1p(raw.astype(np.float64))).astype(np.float32)
    raise ValueError(f"Unknown target mode: {target_mode}")


def _prediction_from_model_output(
    raw: np.ndarray,
    model_output: np.ndarray,
    target_mode: str,
) -> np.ndarray:
    """Transform an XGBoost output back to specific discharge in mm/day."""
    raw_arr = np.asarray(raw, dtype=np.float64)
    output_arr = np.asarray(model_output, dtype=np.float64)
    if target_mode == "direct":
        corrected = output_arr
    elif target_mode == "residual":
        corrected = raw_arr + output_arr
    elif target_mode == "log_residual":
        if np.any(raw_arr < 0):
            raise ValueError("Log-residual prediction requires non-negative raw streamflow.")
        log_corrected = np.log1p(raw_arr) + output_arr
        max_log = np.log1p(np.finfo(np.float32).max)
        corrected = np.expm1(np.minimum(log_corrected, max_log))
    else:
        raise ValueError(f"Unknown target mode: {target_mode}")
    return corrected.astype(np.float32)


def _sample_weights(
    frame: pd.DataFrame,
    strategy: str,
) -> np.ndarray | None:
    """Return training-row weights for the configured weighting strategy."""

    strategy = str(strategy).strip().lower()

    if strategy in {"none", "uniform", ""}:
        return None

    if strategy != "station_balanced":
        raise ValueError(
            "Unknown sample_weight_strategy: "
            f"{strategy!r}. Available: none, station_balanced"
        )

    if "station_id" not in frame.columns:
        raise ValueError(
            "station_balanced weighting requires station_id."
        )

    counts = (
        frame.groupby(
            "station_id",
            observed=True,
        )["station_id"]
        .transform("size")
        .to_numpy(dtype=np.float64)
    )

    weights = 1.0 / counts

    mean_weight = float(
        np.mean(weights)
    )

    if (
        not np.isfinite(mean_weight)
        or mean_weight <= 0.0
    ):
        raise RuntimeError(
            "Invalid station-balanced sample weights."
        )

    weights /= mean_weight

    return weights



def _remove_all_missing_features(frame: pd.DataFrame, features: Sequence[str]) -> tuple[list[str], tuple[str, ...]]:
    missing_columns = [name for name in features if name not in frame.columns]
    if missing_columns:
        raise ValueError(f"Training table is missing requested features: {missing_columns[:10]}")
    excluded = tuple(name for name in features if not np.isfinite(frame[name].to_numpy(dtype=float)).any())
    used = [name for name in features if name not in excluded]
    if not used:
        raise ValueError("All requested features are completely missing.")
    return used, excluded


def _sample_frame_by_random_key(
    frames: Sequence[pd.DataFrame],
    *,
    max_rows: int | None,
    seed: int,
) -> pd.DataFrame:
    """Combine chunks, optionally retaining a deterministic uniform row sample."""
    if not frames:
        return pd.DataFrame()
    if max_rows is None:
        return pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(seed)
    kept: pd.DataFrame | None = None
    for frame in frames:
        if frame.empty:
            continue
        part = frame.copy()
        part["__hydrobc_sample_key"] = rng.random(len(part))
        if kept is None:
            kept = part
        else:
            kept = pd.concat([kept, part], ignore_index=True)
        if len(kept) > max_rows:
            kept = kept.nsmallest(max_rows, "__hydrobc_sample_key")
    if kept is None:
        return pd.DataFrame()
    return kept.drop(columns="__hydrobc_sample_key").reset_index(drop=True)


def read_training_table(
    path: str | Path,
    *,
    columns: Sequence[str],
    model_mode: str,
    month: int | None,
    max_rows: int | None,
    seed: int,
) -> pd.DataFrame:
    """Read train-eligible rows from a Phase-5 Parquet product.

    A directory is processed file-by-file, which is important for the optional
    member-level strategy. When ``max_rows`` is set, uniform random-key sampling
    limits the in-memory table without changing the row-selection logic.
    """
    path = Path(path)
    wanted = list(dict.fromkeys(columns))
    if path.is_dir():
        files = sorted(path.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No Parquet parts found under {path}")
        chunks: list[pd.DataFrame] = []
        # To keep memory bounded under a row cap, reduce incrementally.
        rng = np.random.default_rng(seed)
        kept: pd.DataFrame | None = None
        for file in files:
            frame = pd.read_parquet(file, columns=wanted)
            frame = frame.loc[frame["train_eligible"].astype(bool)]
            if model_mode == "by_initial_month" and month is not None:
                frame = frame.loc[frame["initial_month"].astype(int) == int(month)]
            if frame.empty:
                continue
            if max_rows is None:
                chunks.append(frame)
                continue
            frame = frame.copy()
            frame["__hydrobc_sample_key"] = rng.random(len(frame))
            kept = frame if kept is None else pd.concat([kept, frame], ignore_index=True)
            if len(kept) > max_rows:
                kept = kept.nsmallest(max_rows, "__hydrobc_sample_key")
        if max_rows is not None:
            if kept is None:
                return pd.DataFrame(columns=wanted)
            return kept.drop(columns="__hydrobc_sample_key").reset_index(drop=True)
        return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=wanted)

    frame = pd.read_parquet(path, columns=wanted)
    frame = frame.loc[frame["train_eligible"].astype(bool)]
    if model_mode == "by_initial_month" and month is not None:
        frame = frame.loc[frame["initial_month"].astype(int) == int(month)]
    if max_rows is not None and len(frame) > max_rows:
        frame = frame.sample(n=max_rows, random_state=seed)
    return frame.reset_index(drop=True)


def _select_tree_count_multifold_cv(
    frame: pd.DataFrame,
    *,
    features: Sequence[str],
    target: str,
    target_mode: str,
    params: Mapping[str, Any],
    early_stopping_rounds: int,
    valid_folds: Sequence[int],
) -> tuple[int, float | None, float, dict[str, float]]:
    """Select the boosting-round count using explicit multi-fold CV.

    Every non-negative ``cv_fold`` is used once as validation. XGBoost
    aggregates the validation metric equally across folds at each boosting
    round, avoiding the instability of choosing the tree count from one
    arbitrarily selected fold.
    """
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError("Phase 6 requires xgboost; it is included in environment.yml.") from exc

    folds_arr = frame["cv_fold"].to_numpy(dtype=int)
    fold_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in valid_folds:
        valid_idx = np.flatnonzero(folds_arr == int(fold))
        train_idx = np.flatnonzero((folds_arr >= 0) & (folds_arr != int(fold)))
        if train_idx.size == 0 or valid_idx.size == 0:
            raise ValueError(
                f"Cross-validation fold {fold} has empty training or validation subset."
            )
        fold_pairs.append((train_idx, valid_idx))

    x_all = frame.loc[:, list(features)].to_numpy(dtype=np.float32)
    y_all = _training_label(frame, target, target_mode)
    dtrain = xgb.DMatrix(x_all, label=y_all, feature_names=list(features))

    cv_params = dict(params)
    num_boost_round = int(cv_params.pop("n_estimators", 2000))
    n_jobs = int(cv_params.pop("n_jobs", 1))
    random_state = int(cv_params.pop("random_state", 42))
    eval_metric = str(cv_params.pop("eval_metric", "rmse"))
    cv_params["nthread"] = n_jobs
    cv_params["seed"] = random_state

    cv_start = perf_counter()
    cv_result = xgb.cv(
        params=cv_params,
        dtrain=dtrain,
        num_boost_round=num_boost_round,
        folds=fold_pairs,
        metrics=(eval_metric,),
        early_stopping_rounds=int(early_stopping_rounds),
        verbose_eval=False,
        shuffle=False,
        seed=random_state,
    )
    fit_seconds = perf_counter() - cv_start

    if cv_result.empty:
        raise RuntimeError("XGBoost multi-fold CV returned no boosting rounds.")

    best_iteration = len(cv_result) - 1
    score_col = f"test-{eval_metric}-mean"
    std_col = f"test-{eval_metric}-std"
    best_score = (
        float(cv_result.iloc[-1][score_col])
        if score_col in cv_result.columns
        else None
    )
    summary: dict[str, float] = {
        "selected_n_estimators": float(best_iteration + 1),
        "cv_rounds_returned": float(len(cv_result)),
    }
    if best_score is not None:
        summary["cv_best_score_mean"] = best_score
    if std_col in cv_result.columns:
        summary["cv_best_score_std"] = float(cv_result.iloc[-1][std_col])
    return best_iteration, best_score, float(fit_seconds), summary


def _grouped_oof_metric_summary(
    frame: pd.DataFrame,
    corrected: np.ndarray,
    *,
    minimum_group_cases: int,
) -> dict[str, float]:
    """Summarize OOF deterministic skill using the Phase-7 grouping contract.

    Each ``station_id × initial_month × lead`` group contributes equally to the
    aggregate medians, irrespective of record length or CV-fold size. This is
    intentionally closer to Phase 7 than row-wise RMSE used by standard
    XGBoost early stopping.
    """
    required = {"station_id", "initial_month", "lead"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            "Grouped OOF tree selection requires columns: " + ", ".join(missing)
        )

    identity_cols = ["station_id"]
    if "continent" in frame.columns:
        identity_cols.insert(0, "continent")
    work = frame.loc[:, [*identity_cols, "initial_month", "lead", "target_qobs_specific_mmday", "Streamflow"]].copy()
    work["corrected"] = np.asarray(corrected, dtype=float)

    rows: list[dict[str, float]] = []
    group_cols = [*identity_cols, "initial_month", "lead"]
    for _, group in work.groupby(group_cols, sort=False, observed=True):
        obs = group["target_qobs_specific_mmday"].to_numpy(dtype=float)
        raw = group["Streamflow"].to_numpy(dtype=float)
        cor = group["corrected"].to_numpy(dtype=float)
        valid = np.isfinite(obs) & np.isfinite(raw) & np.isfinite(cor)
        if int(valid.sum()) < int(minimum_group_cases):
            continue
        raw_metrics = deterministic_metrics(obs[valid], raw[valid])
        cor_metrics = deterministic_metrics(obs[valid], cor[valid])
        rows.append(
            {
                "RMSE": cor_metrics["RMSE"],
                "MAE": cor_metrics["MAE"],
                "KGE": cor_metrics["KGE"],
                "RMSE_delta": cor_metrics["RMSE"] - raw_metrics["RMSE"],
                "MAE_delta": cor_metrics["MAE"] - raw_metrics["MAE"],
                "KGE_delta": cor_metrics["KGE"] - raw_metrics["KGE"],
            }
        )

    if not rows:
        raise ValueError(
            "Grouped OOF tree selection produced no groups with enough valid cases."
        )
    metrics = pd.DataFrame(rows)
    summary: dict[str, float] = {"n_groups": float(len(metrics))}
    for name in ["RMSE", "MAE", "KGE", "RMSE_delta", "MAE_delta", "KGE_delta"]:
        values = metrics[name].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        summary[f"median_{name}"] = float(np.median(finite)) if finite.size else np.nan
        summary[f"mean_{name}"] = float(np.mean(finite)) if finite.size else np.nan
    return summary


def _choose_grouped_oof_tree_count(
    candidate_summaries: Mapping[str, Mapping[str, float]],
    *,
    tolerance_fraction: float,
) -> tuple[int, bool, int]:
    """Choose model complexity from grouped OOF summaries.

    Candidates that improve the raw forecast in median grouped RMSE are
    preferred whenever at least one such candidate exists. The complexity
    tolerance is then applied only inside that improving subset. If no
    candidate improves the raw forecast, selection falls back to the best
    corrected candidate for diagnostic continuity and reports that the
    baseline gate did not pass.
    """
    finite_scores: dict[int, float] = {}
    improving_scores: dict[int, float] = {}
    for key, summary in candidate_summaries.items():
        n_estimators = int(key)
        score = float(summary["median_RMSE"])
        delta = float(summary["median_RMSE_delta"])
        if not np.isfinite(score):
            continue
        finite_scores[n_estimators] = score
        if np.isfinite(delta) and delta < 0.0:
            improving_scores[n_estimators] = score

    if not finite_scores:
        raise RuntimeError("Grouped OOF selection produced no finite median RMSE scores.")

    baseline_gate_passed = bool(improving_scores)
    selection_pool = improving_scores if baseline_gate_passed else finite_scores
    best_rmse = min(selection_pool.values())
    tolerance = max(0.0, float(tolerance_fraction))
    threshold = best_rmse * (1.0 + tolerance)
    eligible = [n for n, score in selection_pool.items() if score <= threshold]
    return min(eligible), baseline_gate_passed, len(improving_scores)


def _select_tree_count_grouped_oof_grid(
    frame: pd.DataFrame,
    *,
    features: Sequence[str],
    target: str,
    target_mode: str,
    params: Mapping[str, Any],
    valid_folds: Sequence[int],
    tree_count_candidates: Sequence[int],
    minimum_group_cases: int = 5,
    tolerance_fraction: float = 0.01,
    sample_weight_strategy: str = "none",
) -> tuple[int, float, float, dict[str, Any]]:
    """Select tree count from grouped out-of-fold predictions.

    One maximum-length model is fitted per inner fold. Candidate tree counts are
    evaluated from prefixes of those fitted boosters using ``iteration_range``.
    This is equivalent to fitting every candidate independently for deterministic
    boosting settings, while substantially reducing pooled-global runtime. OOF
    predictions are scored at the Phase-7 station × initialization-month × lead
    aggregation before the baseline-aware complexity rule is applied.
    """
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError("Phase 6 requires xgboost; it is included in environment.yml.") from exc

    candidates = sorted({int(value) for value in tree_count_candidates if int(value) > 0})
    if not candidates:
        raise ValueError("tree_count_candidates must contain at least one positive integer.")

    folds_arr = frame["cv_fold"].to_numpy(dtype=int)
    x_all = frame.loc[:, list(features)]
    raw_all = frame["Streamflow"].to_numpy(dtype=float)
    max_trees = max(candidates)
    oof_by_candidate = {
        n_estimators: np.full(len(frame), np.nan, dtype=np.float32)
        for n_estimators in candidates
    }

    start = perf_counter()
    for fold in valid_folds:
        is_valid = folds_arr == int(fold)
        is_train = (folds_arr >= 0) & ~is_valid
        if not is_train.any() or not is_valid.any():
            raise ValueError(
                f"Cross-validation fold {fold} has empty training or validation subset."
            )

        fold_params = dict(params)
        fold_params["n_estimators"] = int(max_trees)
        model = xgb.XGBRegressor(**fold_params)
        train_frame = frame.loc[is_train]
        y_train = _training_label(train_frame, target, target_mode)
        sample_weight = _sample_weights(
            train_frame,
            sample_weight_strategy,
        )
        model.fit(
            x_all.loc[is_train],
            y_train,
            sample_weight=sample_weight,
            verbose=False,
        )
        x_valid = x_all.loc[is_valid]
        for n_estimators in candidates:
            prediction = model.predict(
                x_valid, iteration_range=(0, int(n_estimators))
            ).astype(np.float32)
            oof_by_candidate[n_estimators][is_valid] = prediction

    candidate_summaries: dict[str, dict[str, float]] = {}
    for n_estimators in candidates:
        oof_model_output = oof_by_candidate[n_estimators]
        valid_prediction = np.isfinite(oof_model_output)
        if not valid_prediction.all():
            missing = int((~valid_prediction).sum())
            raise RuntimeError(
                f"Grouped OOF selection left {missing} training rows without predictions."
            )
        corrected = _prediction_from_model_output(
            raw_all,
            oof_model_output,
            target_mode,
        )
        summary = _grouped_oof_metric_summary(
            frame,
            corrected,
            minimum_group_cases=minimum_group_cases,
        )
        candidate_summaries[str(n_estimators)] = summary

    fit_seconds = float(perf_counter() - start)
    tolerance = max(0.0, float(tolerance_fraction))
    selected, baseline_gate_passed, n_improving = _choose_grouped_oof_tree_count(
        candidate_summaries,
        tolerance_fraction=tolerance,
    )

    selected_summary = candidate_summaries[str(selected)]
    cv_summary: dict[str, Any] = {
        "selection_method": "grouped_oof_grid",
        "selection_metric": "median_group_RMSE",
        "selection_tolerance_fraction": tolerance,
        "minimum_group_cases": float(minimum_group_cases),
        "tree_count_candidates": [int(v) for v in candidates],
        "fold_fit_strategy": "single_max_tree_fit_with_iteration_prefixes",
        "maximum_candidate_trees": float(max_trees),
        "baseline_gate_passed": baseline_gate_passed,
        "n_candidates_improving_raw_rmse": float(n_improving),
        "selected_n_estimators": float(selected),
        "selected_median_RMSE": float(selected_summary["median_RMSE"]),
        "selected_median_KGE": float(selected_summary["median_KGE"]),
        "selected_median_RMSE_delta": float(selected_summary["median_RMSE_delta"]),
        "selected_median_KGE_delta": float(selected_summary["median_KGE_delta"]),
        "candidate_metrics": candidate_summaries,
    }
    return selected - 1, float(selected_summary["median_RMSE"]), fit_seconds, cv_summary


def _fit_single_model(
    frame: pd.DataFrame,
    *,
    requested_features: Sequence[str],
    target: str,
    target_mode: str,
    model_mode: str,
    ensemble_strategy: str,
    model_key: str,
    params: Mapping[str, Any],
    early_stopping_rounds: int,
    validation_fold: int | None,
    early_stopping_strategy: str = "single_fold",
    tree_count_candidates: Sequence[int] | None = None,
    grouped_oof_minimum_cases: int = 5,
    grouped_oof_tolerance_fraction: float = 0.01,
    sample_weight_strategy: str = "none",
    model_path: str | Path,
    metadata_path: str | Path,
) -> ModelTrainingDiagnostics:
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError("Phase 6 requires xgboost; it is included in environment.yml.") from exc

    if frame.empty:
        raise ValueError(f"No training rows are available for model {model_key}.")
    observed_values = frame[target].to_numpy(dtype=float)
    valid_label = np.isfinite(observed_values)
    if target_mode in {"residual", "log_residual"}:
        raw_values = frame["Streamflow"].to_numpy(dtype=float)
        valid_label &= np.isfinite(raw_values)
        if target_mode == "log_residual":
            valid_label &= (observed_values >= 0.0) & (raw_values >= 0.0)
    frame = frame.loc[valid_label].reset_index(drop=True)
    features, excluded = _remove_all_missing_features(frame, requested_features)
    folds = frame["cv_fold"].to_numpy(dtype=int)
    valid_folds = sorted(int(v) for v in np.unique(folds) if v >= 0)
    if not valid_folds:
        raise ValueError("No non-negative cv_fold values are available for early stopping.")

    strategy = str(early_stopping_strategy).strip().lower()
    cv_summary: dict[str, Any] = {}
    chosen_fold: int | None = None

    if strategy == "single_fold":
        chosen_fold = max(valid_folds) if validation_fold is None else int(validation_fold)
        if chosen_fold not in valid_folds:
            raise ValueError(
                f"Requested validation fold {chosen_fold} is absent; available={valid_folds}"
            )

        is_valid = folds == chosen_fold
        is_train = (folds >= 0) & ~is_valid
        if not is_train.any() or not is_valid.any():
            raise ValueError("Early-stopping split has empty training or validation subset.")

        x_train = frame.loc[is_train, features]
        y_train = _training_label(frame.loc[is_train], target, target_mode)
        x_valid = frame.loc[is_valid, features]
        y_valid = _training_label(frame.loc[is_valid], target, target_mode)

        initial_params = dict(params)
        initial_params["early_stopping_rounds"] = int(early_stopping_rounds)
        model = xgb.XGBRegressor(**initial_params)
        fit_start = perf_counter()
        model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
        fit_seconds_initial = perf_counter() - fit_start
        best_iteration = int(
            getattr(model, "best_iteration", int(params.get("n_estimators", 1)) - 1)
        )
        best_score_raw = getattr(model, "best_score", None)
        best_score = None if best_score_raw is None else float(best_score_raw)
        n_train_rows = int(is_train.sum())
        n_validation_rows = int(is_valid.sum())
    elif strategy == "multifold_cv":
        best_iteration, best_score, fit_seconds_initial, cv_summary = (
            _select_tree_count_multifold_cv(
                frame,
                features=features,
                target=target,
                target_mode=target_mode,
                params=params,
                early_stopping_rounds=early_stopping_rounds,
                valid_folds=valid_folds,
            )
        )
        # Under multi-fold CV each eligible row is used once for validation and
        # the final model is fitted on the complete training table.
        n_train_rows = len(frame)
        n_validation_rows = len(frame)
    elif strategy == "grouped_oof_grid":
        candidates = tree_count_candidates or (10, 25, 50, 100, 200, 400, 800)
        best_iteration, best_score, fit_seconds_initial, cv_summary = (
            _select_tree_count_grouped_oof_grid(
                frame,
                features=features,
                target=target,
                target_mode=target_mode,
                params=params,
                valid_folds=valid_folds,
                tree_count_candidates=candidates,
                minimum_group_cases=grouped_oof_minimum_cases,
                tolerance_fraction=grouped_oof_tolerance_fraction,
                sample_weight_strategy=sample_weight_strategy,
            )
        )
        n_train_rows = len(frame)
        n_validation_rows = len(frame)
    else:
        raise ValueError(
            "Unknown early_stopping_strategy: "
            f"{early_stopping_strategy!r}. Available: single_fold, multifold_cv, grouped_oof_grid"
        )

    # Refit on all training rows using the CV-selected tree count.
    final_params = dict(params)
    final_params["n_estimators"] = best_iteration + 1
    final_model = xgb.XGBRegressor(**final_params)
    y_all = _training_label(frame, target, target_mode)
    final_sample_weight = _sample_weights(
        frame,
        sample_weight_strategy,
    )
    refit_start = perf_counter()
    final_model.fit(
        frame[features],
        y_all,
        sample_weight=final_sample_weight,
        verbose=False,
    )
    fit_seconds_refit = perf_counter() - refit_start

    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.save_model(model_path)

    y_target = frame[target].to_numpy(dtype=float)
    diagnostics = ModelTrainingDiagnostics(
        model_key=model_key,
        model_mode=model_mode,
        ensemble_strategy=ensemble_strategy,
        target_mode=target_mode,
        objective=str(params["objective"]),
        early_stopping_strategy=strategy,
        validation_fold=chosen_fold,
        cv_folds_used=tuple(valid_folds),
        n_train_rows=n_train_rows,
        n_validation_rows=n_validation_rows,
        n_final_rows=len(frame),
        n_features_requested=len(requested_features),
        n_features_used=len(features),
        excluded_all_missing_features=excluded,
        best_iteration=best_iteration,
        best_score=best_score,
        fit_seconds_initial=float(fit_seconds_initial),
        fit_seconds_refit=float(fit_seconds_refit),
        fit_seconds_total=float(fit_seconds_initial + fit_seconds_refit),
        target_mean=float(np.nanmean(y_target)),
        target_std=float(np.nanstd(y_target)),
        target_p01=float(np.nanquantile(y_target, 0.01)),
        target_p50=float(np.nanquantile(y_target, 0.50)),
        target_p99=float(np.nanquantile(y_target, 0.99)),
    )
    metadata = {
        "diagnostics": asdict(diagnostics),
        "features": features,
        "requested_features": list(requested_features),
        "target": target,
        "target_mode": target_mode,
        "params": final_params,
        "validation_fold": chosen_fold,
        "validation_folds": valid_folds,
        "early_stopping_strategy": strategy,
        "cv_summary": cv_summary,
        "feature_scaling": "none_tree_based_model",
        "sample_weight_strategy": sample_weight_strategy,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return diagnostics


def train_xgboost_models(
    *,
    continent: str,
    training_parquet: str | Path,
    feature_manifest_path: str | Path,
    model_output_dir: str | Path,
    qc_path: str | Path,
    model_mode: str,
    ensemble_strategy: str,
    target_mode: str,
    training_cfg: Mapping[str, Any],
    initial_month: int | None = None,
) -> TrainingRunDiagnostics:
    """Train global or initialization-month-specific XGBoost models."""
    training_wall_start = perf_counter()
    manifest = load_feature_manifest(feature_manifest_path)
    requested_features = feature_names_for_mode(manifest, model_mode)
    target = str(manifest["target"])
    base_columns = [
        *requested_features,
        target,
        "Streamflow",
        "train_eligible",
        "cv_fold",
        "continent",
        "station_id",
        "lead",
        "initial_month",
    ]
    max_rows = training_cfg.get("max_training_rows")
    if ensemble_strategy == "members":
        member_cfg = training_cfg.get("member_strategy", {})
        max_rows = member_cfg.get("max_training_rows", max_rows)
    max_rows = None if max_rows in (None, 0, "null") else int(max_rows)
    seed = int(training_cfg.get("random_seed", 42))
    model_output_dir = Path(model_output_dir)

    months: list[int | None]
    if model_mode == "global":
        months = [None]
    elif initial_month is not None:
        months = [int(initial_month)]
    else:
        months = list(range(1, 13))

    keys: list[str] = []
    diagnostics_all: list[dict[str, Any]] = []
    for month in months:
        key = "global" if month is None else f"month_{month:02d}"
        frame = read_training_table(
            training_parquet,
            columns=base_columns,
            model_mode=model_mode,
            month=month,
            max_rows=max_rows,
            seed=seed + (0 if month is None else month),
        )
        if frame.empty:
            # Month-specific models should fail loudly only when explicitly requested.
            if initial_month is not None:
                raise ValueError(f"No training rows available for initialization month {month}.")
            continue
        params = _params_for_month(training_cfg, month)
        model_dir = model_output_dir / key
        diag = _fit_single_model(
            frame,
            requested_features=requested_features,
            target=target,
            target_mode=target_mode,
            model_mode=model_mode,
            ensemble_strategy=ensemble_strategy,
            model_key=key,
            params=params,
            early_stopping_rounds=int(training_cfg.get("early_stopping_rounds", 100)),
            validation_fold=training_cfg.get("validation_fold"),
            early_stopping_strategy=str(
                training_cfg.get("early_stopping_strategy", "multifold_cv")
            ),
            tree_count_candidates=training_cfg.get("tree_count_candidates"),
            grouped_oof_minimum_cases=int(training_cfg.get("grouped_oof_minimum_cases", 5)),
            grouped_oof_tolerance_fraction=float(
                training_cfg.get("grouped_oof_tolerance_fraction", 0.01)
            ),
            sample_weight_strategy=str(
                training_cfg.get(
                    "sample_weight_strategy",
                    "none",
                )
            ),
            model_path=model_dir / "model.json",
            metadata_path=model_dir / "metadata.json",
        )
        keys.append(key)
        diagnostics_all.append(asdict(diag))

    if not keys:
        raise ValueError("No XGBoost models were trained.")
    total_fit_seconds = float(sum(item["fit_seconds_total"] for item in diagnostics_all))
    training_wall_seconds = float(perf_counter() - training_wall_start)
    run = TrainingRunDiagnostics(
        continent=continent,
        model_mode=model_mode,
        ensemble_strategy=ensemble_strategy,
        target_mode=target_mode,
        split_scheme=str(training_cfg.get("split_scheme", "configured_in_phase5")),
        models_trained=tuple(keys),
        feature_scaling="none (XGBoost tree models do not require standardized predictors)",
        prediction_floor_strategy=str(training_cfg.get("prediction_floor", {}).get("strategy", "zero")),
        total_fit_seconds=total_fit_seconds,
        training_wall_seconds=training_wall_seconds,
    )
    qc_path = Path(qc_path)
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc_path.write_text(
        json.dumps({"run": asdict(run), "models": diagnostics_all}, indent=2),
        encoding="utf-8",
    )
    return run


def _load_model_bundle(model_dir: Path, key: str):
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError("Prediction requires xgboost.") from exc
    directory = model_dir / key
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    model = xgb.XGBRegressor()
    model.load_model(directory / "model.json")
    return model, metadata


def apply_prediction_floor(
    corrected: np.ndarray,
    frame: pd.DataFrame,
    *,
    strategy: str = "zero",
    fixed_value: float = 0.0,
    historical_column: str = "historical_model_lowflow_floor_mmday",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a configurable hydrological floor after ML correction.

    ``historical_model_quantile`` uses only historical model information and is
    therefore deployable to ungauged basins. Observed low-flow floors are not
    supported here because they would create an observation dependency at
    application time.
    """
    values = np.asarray(corrected, dtype=np.float32).copy()
    floor = np.full(values.shape, np.nan, dtype=np.float32)
    if strategy == "none":
        return values, floor, np.zeros(values.shape, dtype=np.int8)
    if strategy == "zero":
        floor[:] = 0.0
    elif strategy == "fixed":
        floor[:] = np.float32(fixed_value)
    elif strategy == "historical_model_quantile":
        if historical_column not in frame.columns:
            raise ValueError(
                f"Prediction floor strategy {strategy!r} requires column {historical_column!r}."
            )
        floor = frame[historical_column].to_numpy(dtype=np.float32)
        # A missing historical floor falls back to zero rather than leaving a
        # potentially negative hydrological prediction.
        floor = np.where(np.isfinite(floor), floor, 0.0).astype(np.float32)
    else:
        raise ValueError(f"Unknown prediction floor strategy: {strategy}")
    floored = np.maximum(values, floor)
    applied = (np.isfinite(values) & np.isfinite(floor) & (floored > values)).astype(np.int8)
    return floored.astype(np.float32), floor.astype(np.float32), applied


def predict_frame(
    frame: pd.DataFrame,
    *,
    model_dir: str | Path,
    model_mode: str,
    target_mode: str,
    prediction_floor: Mapping[str, Any] | None = None,
    clip_negative: bool | None = None,
) -> pd.DataFrame:
    """Apply one global model or the appropriate month-specific model to a frame."""
    model_dir = Path(model_dir)
    predictions = np.full(len(frame), np.nan, dtype=np.float32)
    unfloored = np.full(len(frame), np.nan, dtype=np.float32)
    floor_values = np.full(len(frame), np.nan, dtype=np.float32)
    floor_applied = np.zeros(len(frame), dtype=np.int8)
    raw_outputs = np.full(len(frame), np.nan, dtype=np.float32)
    floor_cfg = dict(prediction_floor or {})
    if clip_negative is not None and not prediction_floor:
        floor_cfg["strategy"] = "zero" if clip_negative else "none"
    floor_strategy = str(floor_cfg.get("strategy", "zero"))

    groups: list[tuple[str, np.ndarray]]
    if model_mode == "global":
        groups = [("global", np.arange(len(frame), dtype=int))]
    elif model_mode == "by_initial_month":
        groups = []
        months = frame["initial_month"].to_numpy(dtype=int)
        for month in sorted(np.unique(months)):
            groups.append((f"month_{month:02d}", np.flatnonzero(months == month)))
    else:
        raise ValueError(f"Unknown model mode: {model_mode}")

    for key, idx in groups:
        if idx.size == 0:
            continue
        model, metadata = _load_model_bundle(model_dir, key)
        features = list(metadata["features"])
        missing = [name for name in features if name not in frame.columns]
        if missing:
            raise ValueError(f"Prediction table lacks model features: {missing[:10]}")
        model_output = model.predict(frame.iloc[idx][features]).astype(np.float32)
        raw_outputs[idx] = model_output
        raw = frame.iloc[idx]["Streamflow"].to_numpy(dtype=np.float32)
        corrected = _prediction_from_model_output(raw, model_output, target_mode)
        unfloored[idx] = corrected
        floored, floor, applied = apply_prediction_floor(
            corrected,
            frame.iloc[idx],
            strategy=floor_strategy,
            fixed_value=float(floor_cfg.get("fixed_value_mmday", 0.0)),
            historical_column=str(
                floor_cfg.get("historical_column", "historical_model_lowflow_floor_mmday")
            ),
        )
        predictions[idx] = floored
        floor_values[idx] = floor
        floor_applied[idx] = applied

    output = frame.copy()
    output["xgb_model_output"] = raw_outputs
    output["qbc_unfloored_specific_mmday"] = unfloored
    output["prediction_floor_mmday"] = floor_values
    output["prediction_floor_applied"] = floor_applied
    output["qbc_specific_mmday"] = predictions
    return output


def prediction_output_columns(frame: pd.DataFrame) -> list[str]:
    preferred = [
        "continent", "station_index", "station_id", "subid", "network_id",
        "init_time", "valid_time", "lead", "initial_month", "valid_month",
        "member", "source_member_id", "split", "cv_fold", "target_available",
        "metric_eligible", "test_metric_eligible", "target_qobs_specific_mmday",
        "Streamflow", "Streamflow_m3s", "historical_model_lowflow_floor_mmday",
        "xgb_model_output", "qbc_unfloored_specific_mmday", "prediction_floor_mmday",
        "prediction_floor_applied", "qbc_specific_mmday",
    ]
    return [name for name in preferred if name in frame.columns]



def apply_ensemble_mean_shift_frame(
    frame: pd.DataFrame,
    lookup: pd.DataFrame,
    *,
    target_mode: str = "residual",
    prediction_floor: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply one common additive ensemble-mean correction to every member.

    The ensemble-mean model is first transformed back to physical discharge.
    The difference between corrected and raw ensemble-mean discharge is then
    applied identically to every member in mm/day. This preserves absolute
    ensemble spread before application of the configured prediction floor.
    """
    join_keys = ["station_id", "subid", "init_time", "valid_time", "lead"]
    missing_member = [name for name in join_keys if name not in frame.columns]
    if missing_member:
        raise ValueError(f"Member prediction table lacks join keys: {missing_member}")
    # The direct-from-forecast path builds member rows by repeating the
    # ensemble-mean prediction frame. In that case the payload columns below
    # may already be present in ``frame``. Drop them before the merge so pandas
    # does not create ``*_x``/``*_y`` suffixes and the lookup remains the single
    # authoritative source of the common member correction.
    lookup_payload = [name for name in lookup.columns if name not in join_keys]
    duplicate_payload = [name for name in lookup_payload if name in frame.columns]
    if duplicate_payload:
        frame = frame.drop(columns=duplicate_payload)

    merged = frame.merge(lookup, on=join_keys, how="left", validate="many_to_one")
    if merged["ensemble_mean_model_output"].isna().any():
        n_missing = int(merged["ensemble_mean_model_output"].isna().sum())
        raise ValueError(f"Missing ensemble-mean model output for {n_missing} member rows.")

    floor_cfg = dict(prediction_floor or {})
    floor_strategy = str(floor_cfg.get("strategy", "zero"))
    raw = merged["Streamflow"].to_numpy(dtype=np.float32)

    if (
        "member_correction_mmday" not in merged.columns
        or merged["member_correction_mmday"].isna().any()
    ):
        n_missing = (
            len(merged)
            if "member_correction_mmday" not in merged.columns
            else int(merged["member_correction_mmday"].isna().sum())
        )
        raise ValueError(
            f"Missing ensemble-mean correction for {n_missing} member rows."
        )

    correction = merged["member_correction_mmday"].to_numpy(dtype=np.float32)
    corrected = raw + correction
    floored, floor, applied = apply_prediction_floor(
        corrected,
        merged,
        strategy=floor_strategy,
        fixed_value=float(floor_cfg.get("fixed_value_mmday", 0.0)),
        historical_column=str(
            floor_cfg.get("historical_column", "historical_model_lowflow_floor_mmday")
        ),
    )

    merged["xgb_model_output"] = merged["ensemble_mean_model_output"].astype(np.float32)
    merged["qbc_unfloored_specific_mmday"] = corrected.astype(np.float32)
    merged["prediction_floor_mmday"] = floor
    merged["prediction_floor_applied"] = applied
    merged["qbc_specific_mmday"] = floored
    merged["member_correction_strategy"] = "ensemble_mean_shift"
    return merged


def predict_members_with_mean_shift(
    *,
    members_input_path: str | Path,
    mean_predictions_path: str | Path,
    output_path: str | Path,
    target_mode: str,
    prediction_floor: Mapping[str, Any] | None = None,
    compression: str = "zstd",
) -> None:
    """Apply one additive ensemble-mean correction to every raw member.

    The XGBoost model is evaluated only on the ensemble-mean feature table. The
    resulting correction is then joined back to member-level predictors using
    forecast identity keys. This is intended for models trained with
    ensemble_strategy=mean and avoids applying a model trained on smoothed
    ensemble-mean predictors to noisier member-level predictors.

    For residual targets the common correction is exactly the predicted
    residual. For direct targets it is the difference between the predicted
    ensemble-mean discharge and the raw ensemble-mean discharge. Prediction
    floors are applied after shifting each member, so spread is preserved unless
    a member crosses the configured floor.
    """
    members_input_path = Path(members_input_path)
    mean_predictions_path = Path(mean_predictions_path)
    output_path = Path(output_path)

    mean = pd.read_parquet(mean_predictions_path)
    join_keys = ["station_id", "subid", "init_time", "valid_time", "lead"]
    missing_mean = [name for name in join_keys if name not in mean.columns]
    if missing_mean:
        raise ValueError(f"Ensemble-mean predictions lack join keys: {missing_mean}")
    if mean.duplicated(join_keys).any():
        raise ValueError("Ensemble-mean predictions are not unique on forecast join keys.")

    if "xgb_model_output" not in mean.columns:
        raise ValueError("Ensemble-mean correction requires xgb_model_output.")
    if target_mode == "residual":
        shift = mean["xgb_model_output"].to_numpy(dtype=np.float32)
    elif target_mode == "direct":
        required = ["qbc_unfloored_specific_mmday", "Streamflow"]
        missing = [name for name in required if name not in mean.columns]
        if missing:
            raise ValueError(f"Direct mean-shift prediction lacks columns: {missing}")
        shift = (
            mean["qbc_unfloored_specific_mmday"].to_numpy(dtype=np.float32)
            - mean["Streamflow"].to_numpy(dtype=np.float32)
        )
    elif target_mode == "log_residual":
        shift = (
            mean["qbc_unfloored_specific_mmday"].to_numpy(dtype=np.float32)
            - mean["Streamflow"].to_numpy(dtype=np.float32)
        )
    else:
        raise ValueError(f"Unknown target mode: {target_mode}")

    lookup = mean[join_keys].copy()
    lookup["ensemble_mean_model_output"] = mean["xgb_model_output"].to_numpy(dtype=np.float32)
    lookup["member_correction_mmday"] = shift

    floor_cfg = dict(prediction_floor or {})
    floor_strategy = str(floor_cfg.get("strategy", "zero"))

    files = sorted(members_input_path.rglob("*.parquet")) if members_input_path.is_dir() else [members_input_path]
    if not files:
        raise FileNotFoundError(f"No Parquet parts found under {members_input_path}")

    for file in files:
        frame = pd.read_parquet(file)
        merged = apply_ensemble_mean_shift_frame(
            frame,
            lookup,
            target_mode=target_mode,
            prediction_floor=floor_cfg,
        )

        if members_input_path.is_dir():
            rel = file.relative_to(members_input_path)
            out_file = output_path / rel
        else:
            out_file = output_path
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cols = prediction_output_columns(merged)
        extra = [
            name for name in (
                "ensemble_mean_model_output",
                "member_correction_mmday",
                "member_correction_strategy",
            )
            if name in merged.columns and name not in cols
        ]
        merged[cols + extra].to_parquet(out_file, index=False, compression=compression)


def predict_members_with_mean_shift_from_forecast(
    *,
    forecast_member_path: str | Path,
    mean_predictions_path: str | Path,
    output_path: str | Path,
    target_mode: str,
    prediction_floor: Mapping[str, Any] | None = None,
    compression: str = "zstd",
) -> None:
    """Apply ensemble-mean corrections directly to the raw forecast-member NetCDF.

    This avoids materializing the full member-level Phase-5 feature table when the
    trained model uses ensemble-mean predictors and the chosen member correction is
    ``ensemble_mean_shift``. Only member streamflow and the metadata already present
    in the ensemble-mean prediction table are required.
    """
    forecast_member_path = Path(forecast_member_path)
    mean_predictions_path = Path(mean_predictions_path)
    output_path = Path(output_path)

    if not forecast_member_path.exists():
        raise FileNotFoundError(forecast_member_path)
    if not mean_predictions_path.exists():
        raise FileNotFoundError(mean_predictions_path)

    mean = pd.read_parquet(mean_predictions_path)
    join_keys = ["station_id", "subid", "init_time", "valid_time", "lead"]
    missing_mean = [name for name in join_keys if name not in mean.columns]
    if missing_mean:
        raise ValueError(f"Ensemble-mean predictions lack join keys: {missing_mean}")
    if mean.duplicated(join_keys).any():
        raise ValueError("Ensemble-mean predictions are not unique on forecast join keys.")

    if "xgb_model_output" not in mean.columns:
        raise ValueError("Ensemble-mean correction requires xgb_model_output.")
    if target_mode == "residual":
        shift = mean["xgb_model_output"].to_numpy(dtype=np.float32)
    elif target_mode in {"direct", "log_residual"}:
        required = ["qbc_unfloored_specific_mmday", "Streamflow"]
        missing = [name for name in required if name not in mean.columns]
        if missing:
            raise ValueError(f"{target_mode} mean-shift prediction lacks columns: {missing}")
        shift = (
            mean["qbc_unfloored_specific_mmday"].to_numpy(dtype=np.float32)
            - mean["Streamflow"].to_numpy(dtype=np.float32)
        )
    else:
        raise ValueError(f"Unknown target mode: {target_mode}")

    mean = mean.copy()
    mean["ensemble_mean_model_output"] = mean["xgb_model_output"].to_numpy(dtype=np.float32)
    mean["member_correction_mmday"] = shift
    mean["init_time"] = pd.to_datetime(mean["init_time"])
    mean["valid_time"] = pd.to_datetime(mean["valid_time"])

    floor_cfg = dict(prediction_floor or {})

    with xr.open_dataset(forecast_member_path) as members:
        required_vars = ["specific_discharge", "subid", "init_time", "source_member_id"]
        missing = [name for name in required_vars if name not in members]
        if missing:
            raise ValueError(f"Forecast member NetCDF lacks required variables: {missing}")
        required_dims = {"init_time", "lead", "member", "subid"}
        if not required_dims.issubset(set(members.dims)):
            raise ValueError(
                "Forecast member NetCDF must contain init_time, lead, member and subid dimensions."
            )

        forecast_init_times = pd.DatetimeIndex(members["init_time"].values).normalize()
        init_lookup = {stamp: i for i, stamp in enumerate(forecast_init_times)}
        forecast_subids = np.asarray(members["subid"].values, dtype=np.int64)
        subid_lookup = {int(value): i for i, value in enumerate(forecast_subids)}
        lead_values = np.asarray(members["lead"].values, dtype=np.int16)
        lead_lookup = {int(value): i for i, value in enumerate(lead_values)}
        nmember = int(members.sizes["member"])
        member_axis = np.arange(nmember, dtype=np.int16)

        for init_time, base in mean.groupby("init_time", sort=True):
            stamp = pd.Timestamp(init_time).normalize()
            if stamp not in init_lookup:
                raise ValueError(f"Forecast member NetCDF lacks initialization {stamp:%Y-%m}.")
            init_index = init_lookup[stamp]
            base = base.copy().reset_index(drop=True)

            try:
                subid_pos = np.asarray(
                    [subid_lookup[int(value)] for value in base["subid"].to_numpy()],
                    dtype=np.int64,
                )
            except KeyError as exc:
                raise ValueError(f"Mean prediction SUBID absent from forecast member NetCDF: {exc}") from exc
            try:
                lead_pos = np.asarray(
                    [lead_lookup[int(value)] for value in base["lead"].to_numpy()],
                    dtype=np.int64,
                )
            except KeyError as exc:
                raise ValueError(f"Mean prediction lead absent from forecast member NetCDF: {exc}") from exc

            raw_all = np.asarray(
                members["specific_discharge"].isel(init_time=init_index).values,
                dtype=np.float32,
            )
            # Canonical Phase-4 layout is lead x member x subid.
            expected_shape = (len(lead_values), nmember, len(forecast_subids))
            if raw_all.shape != expected_shape:
                raise ValueError(
                    f"Unexpected specific_discharge shape {raw_all.shape}; expected {expected_shape}."
                )
            raw = raw_all[lead_pos[:, None], member_axis[None, :], subid_pos[:, None]]

            frame = base.loc[base.index.repeat(nmember)].reset_index(drop=True)
            frame["member"] = np.tile(member_axis, len(base))
            source_member = np.asarray(
                members["source_member_id"].isel(init_time=init_index).values,
                dtype=np.int16,
            )
            if source_member.shape != (nmember,):
                raise ValueError(
                    f"Unexpected source_member_id shape {source_member.shape}; expected {(nmember,)}."
                )
            frame["source_member_id"] = source_member[frame["member"].to_numpy(dtype=np.int16)]
            frame["Streamflow"] = raw.reshape(-1).astype(np.float32)
            frame["Streamflow_specific_mmday"] = frame["Streamflow"].to_numpy(dtype=np.float32)

            lookup = base[join_keys + ["ensemble_mean_model_output", "member_correction_mmday"]]
            corrected = apply_ensemble_mean_shift_frame(
                frame,
                lookup,
                target_mode=target_mode,
                prediction_floor=floor_cfg,
            )

            year_dir = output_path / f"init_year={stamp.year:04d}"
            year_dir.mkdir(parents=True, exist_ok=True)
            out_file = year_dir / f"part-{stamp:%Y%m}.parquet"
            cols = prediction_output_columns(corrected)
            extra = [
                name
                for name in (
                    "ensemble_mean_model_output",
                    "member_correction_mmday",
                    "member_correction_strategy",
                )
                if name in corrected.columns and name not in cols
            ]
            corrected[cols + extra].to_parquet(
                out_file,
                index=False,
                compression=compression,
            )

def predict_parquet(
    *,
    input_path: str | Path,
    output_path: str | Path,
    model_dir: str | Path,
    model_mode: str,
    target_mode: str,
    prediction_floor: Mapping[str, Any] | None = None,
    clip_negative: bool | None = None,
    compression: str = "zstd",
) -> None:
    """Apply trained models to a Parquet file or partitioned dataset.

    Partitioned member datasets are processed part-by-part to avoid loading all
    ensemble members into memory at once.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    if input_path.is_dir():
        files = sorted(input_path.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No Parquet parts found under {input_path}")
        for file in files:
            rel = file.relative_to(input_path)
            out_file = output_path / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.read_parquet(file)
            pred = predict_frame(
                frame,
                model_dir=model_dir,
                model_mode=model_mode,
                target_mode=target_mode,
                prediction_floor=prediction_floor,
                clip_negative=clip_negative,
            )
            pred[prediction_output_columns(pred)].to_parquet(
                out_file, index=False, compression=compression
            )
        return

    frame = pd.read_parquet(input_path)
    pred = predict_frame(
        frame,
        model_dir=model_dir,
        model_mode=model_mode,
        target_mode=target_mode,
        prediction_floor=prediction_floor,
        clip_negative=clip_negative,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pred[prediction_output_columns(pred)].to_parquet(
        output_path, index=False, compression=compression
    )
