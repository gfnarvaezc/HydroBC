"""Phase 7: deterministic and probabilistic evaluation for HydroBC.

The module deliberately separates score calculation from plotting. Metric
products are written in tidy/long Parquet tables and probabilistic verification
cases are retained so figures can later be redesigned without recomputing the
member-level ensemble scores.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from hydrobc.sources.hype.time_series import read_hype_time_matrix


@dataclass(frozen=True)
class EvaluationDiagnostics:
    continent: str
    n_historical_metric_rows: int
    n_forecast_cases: int
    n_forecast_metric_rows: int
    n_statistically_eligible_forecast_groups: int
    low_flow_quantile: float
    high_flow_quantile: float
    minimum_members: int
    minimum_forecast_cases: int
    threshold_source: str


def _finite_pair(observed: np.ndarray, simulated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    obs = np.asarray(observed, dtype=float)
    sim = np.asarray(simulated, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    return obs[mask], sim[mask]


def deterministic_metrics(observed: np.ndarray, simulated: np.ndarray) -> dict[str, float]:
    """Hydrologically standard deterministic metrics with explicit KGE variants."""
    obs, sim = _finite_pair(observed, simulated)
    if obs.size == 0:
        return {name: np.nan for name in (
            "KGE", "KGE2012", "NSE", "RMSE", "MAE", "PBIAS", "correlation",
            "variability_ratio", "bias_ratio", "NRMSE_std",
        )}

    mean_o = float(np.mean(obs))
    mean_s = float(np.mean(sim))
    std_o = float(np.std(obs, ddof=0))
    std_s = float(np.std(sim, ddof=0))
    rmse = float(np.sqrt(np.mean((sim - obs) ** 2)))
    mae = float(np.mean(np.abs(sim - obs)))

    if obs.size >= 2 and std_o > 0.0 and std_s > 0.0:
        correlation = float(np.corrcoef(obs, sim)[0, 1])
    else:
        correlation = np.nan

    alpha = std_s / std_o if std_o > 0.0 else np.nan
    beta = mean_s / mean_o if mean_o != 0.0 else np.nan
    if np.isfinite(correlation) and np.isfinite(alpha) and np.isfinite(beta):
        kge = 1.0 - float(np.sqrt((correlation - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    else:
        kge = np.nan

    cv_o = std_o / mean_o if mean_o != 0.0 else np.nan
    cv_s = std_s / mean_s if mean_s != 0.0 else np.nan
    gamma = cv_s / cv_o if np.isfinite(cv_o) and cv_o != 0.0 and np.isfinite(cv_s) else np.nan
    if np.isfinite(correlation) and np.isfinite(gamma) and np.isfinite(beta):
        kge2012 = 1.0 - float(np.sqrt((correlation - 1.0) ** 2 + (gamma - 1.0) ** 2 + (beta - 1.0) ** 2))
    else:
        kge2012 = np.nan

    denom_nse = float(np.sum((obs - mean_o) ** 2))
    nse = 1.0 - float(np.sum((sim - obs) ** 2) / denom_nse) if denom_nse > 0.0 else np.nan
    sum_o = float(np.sum(obs))
    pbias = 100.0 * float(np.sum(sim - obs) / sum_o) if sum_o != 0.0 else np.nan
    nrmse_std = rmse / std_o if std_o > 0.0 else np.nan

    return {
        "KGE": kge,
        "KGE2012": kge2012,
        "NSE": nse,
        "RMSE": rmse,
        "MAE": mae,
        "PBIAS": pbias,
        "correlation": correlation,
        "variability_ratio": alpha,
        "bias_ratio": beta,
        "NRMSE_std": nrmse_std,
    }


def ensemble_crps(members: np.ndarray, observation: float, *, fair: bool = False) -> float:
    """CRPS for an empirical ensemble, optionally using the fair finite-M form."""
    x = np.asarray(members, dtype=float)
    x = x[np.isfinite(x)]
    if not np.isfinite(observation) or x.size == 0:
        return np.nan
    if fair and x.size < 2:
        return np.nan
    x.sort()
    m = x.size
    first = float(np.mean(np.abs(x - observation)))
    # Sum over all ordered pairs |x_i - x_j| in O(M log M).
    weights = 2.0 * np.arange(m, dtype=float) - m + 1.0
    ordered_pair_sum = 2.0 * float(np.sum(weights * x))
    if fair:
        second = ordered_pair_sum / (2.0 * m * (m - 1.0))
    else:
        second = ordered_pair_sum / (2.0 * m * m)
    return first - second


def _valid_year_selection(
    dates: pd.DatetimeIndex,
    observed: np.ndarray,
    simulated: np.ndarray,
    *,
    min_year_fraction: float,
    min_valid_years: int,
    resolution: str,
) -> np.ndarray:
    pair = np.isfinite(observed) & np.isfinite(simulated)
    valid_years: list[int] = []
    years = np.unique(dates.year)
    for year in years:
        idx = dates.year == year
        if resolution == "daily":
            expected = 366 if pd.Timestamp(f"{year}-12-31").is_leap_year else 365
        elif resolution == "monthly":
            expected = 12
        else:
            raise ValueError(f"Unknown resolution: {resolution}")
        if int(pair[idx].sum()) / expected >= min_year_fraction:
            valid_years.append(int(year))
    if len(valid_years) < min_valid_years:
        return np.zeros(len(dates), dtype=bool)
    return pair & np.isin(dates.year, valid_years)


def _metric_rows(
    *,
    observed: np.ndarray,
    simulated: np.ndarray,
    base: Mapping[str, object],
    n_valid: int,
) -> list[dict[str, object]]:
    values = deterministic_metrics(observed, simulated)
    units = {
        "KGE": "1", "KGE2012": "1", "NSE": "1", "RMSE": "mm/day",
        "MAE": "mm/day", "PBIAS": "%", "correlation": "1",
        "variability_ratio": "1", "bias_ratio": "1", "NRMSE_std": "1",
    }
    return [
        {**base, "metric": name, "value": value, "units": units[name], "n": int(n_valid)}
        for name, value in values.items()
    ]


def historical_metric_table(
    *,
    continent: str,
    observations_daily: xr.Dataset,
    observations_monthly: xr.Dataset,
    historical_monthly: xr.Dataset,
    historical_cout_path: str | Path,
    start_year: int,
    end_year: int,
    min_year_fraction: float = 0.75,
    min_valid_years: int = 5,
    chunksize: int = 64,
    missing_value: float = -9999.0,
) -> pd.DataFrame:
    """Evaluate the continuous HYPE initialization/historical simulation."""
    subids = np.asarray(observations_daily["subid"].values, dtype=np.int64)
    station_ids = (
        np.asarray(observations_daily["station_id"].values).astype(str)
        if "station_id" in observations_daily
        else subids.astype(str)
    )
    eligible = np.asarray(observations_daily["station_eligible"].values, dtype=bool)
    area_obs = np.asarray(observations_daily["area_obs_km2"].values, dtype=float)
    area_model = np.asarray(observations_daily["area_model_km2"].values, dtype=float)

    start = f"{start_year:04d}-01-01"
    end = f"{end_year:04d}-12-31"
    sim_dates, sim_q = read_hype_time_matrix(
        historical_cout_path,
        subids=subids,
        start_date=start,
        end_date=end,
        chunksize=chunksize,
        missing_value=missing_value,
    )
    obs_dates = pd.DatetimeIndex(observations_daily["time"].values)
    obs_q = np.asarray(observations_daily["qobs_m3s"].values, dtype=float)
    common = sim_dates.intersection(obs_dates)
    sim_pos = sim_dates.get_indexer(common)
    obs_pos = obs_dates.get_indexer(common)
    sim_specific = sim_q[sim_pos].astype(float) * 86.4 / area_model[None, :]
    obs_specific = obs_q[obs_pos].astype(float) * 86.4 / area_obs[None, :]

    rows: list[dict[str, object]] = []
    for j, subid in enumerate(subids):
        if not eligible[j]:
            continue
        mask = _valid_year_selection(
            common, obs_specific[:, j], sim_specific[:, j],
            min_year_fraction=min_year_fraction,
            min_valid_years=min_valid_years,
            resolution="daily",
        )
        base = {
            "continent": continent, "family": "historical_deterministic",
            "product": "historical", "resolution": "daily",
            "station_id": station_ids[j], "subid": int(subid),
            "initial_month": pd.NA, "lead": pd.NA, "valid_month": pd.NA,
            "reference": "observations",
        }
        rows.extend(_metric_rows(
            observed=obs_specific[mask, j], simulated=sim_specific[mask, j],
            base=base, n_valid=int(mask.sum()),
        ))

    # Monthly scores use the QC-controlled monthly observation product.
    hist_times = pd.DatetimeIndex(historical_monthly["time"].values)
    obs_month_times = pd.DatetimeIndex(observations_monthly["time"].values)
    common_month = hist_times.intersection(obs_month_times)
    common_month = common_month[(common_month.year >= start_year) & (common_month.year <= end_year)]
    hist_pos = hist_times.get_indexer(common_month)
    obs_m_pos = obs_month_times.get_indexer(common_month)
    hsub = np.asarray(historical_monthly["subid"].values, dtype=np.int64)
    hlookup = {int(v): i for i, v in enumerate(hsub)}
    hidx = np.asarray([hlookup[int(v)] for v in subids], dtype=int)
    sim_month = np.asarray(historical_monthly["specific_discharge"].values[hist_pos][:, hidx], dtype=float)
    obs_month = np.asarray(observations_monthly["qobs_specific_mmday"].values[obs_m_pos], dtype=float)
    for j, subid in enumerate(subids):
        if not eligible[j]:
            continue
        mask = _valid_year_selection(
            common_month, obs_month[:, j], sim_month[:, j],
            min_year_fraction=min_year_fraction,
            min_valid_years=min_valid_years,
            resolution="monthly",
        )
        base = {
            "continent": continent, "family": "historical_deterministic",
            "product": "historical", "resolution": "monthly",
            "station_id": station_ids[j], "subid": int(subid),
            "initial_month": pd.NA, "lead": pd.NA, "valid_month": pd.NA,
            "reference": "observations",
        }
        rows.extend(_metric_rows(
            observed=obs_month[mask, j], simulated=sim_month[mask, j],
            base=base, n_valid=int(mask.sum()),
        ))
    return pd.DataFrame(rows)


def _observation_climatology(
    observations_monthly: xr.Dataset,
    *,
    low_quantile: float,
    high_quantile: float,
    min_years: int,
) -> dict[tuple[int, int], dict[str, object]]:
    subids = np.asarray(observations_monthly["subid"].values, dtype=np.int64)
    times = pd.DatetimeIndex(observations_monthly["time"].values)
    q = np.asarray(observations_monthly["qobs_specific_mmday"].values, dtype=float)
    valid = (
        np.asarray(observations_monthly["monthly_valid"].values, dtype=bool)
        if "monthly_valid" in observations_monthly
        else np.isfinite(q)
    )
    out: dict[tuple[int, int], dict[str, object]] = {}
    for j, subid in enumerate(subids):
        for month in range(1, 13):
            mask = (times.month == month) & valid[:, j] & np.isfinite(q[:, j])
            values = q[mask, j]
            vt = times[mask]
            if values.size < min_years:
                continue
            low = float(np.quantile(values, low_quantile))
            high = float(np.quantile(values, high_quantile))
            out[(int(subid), month)] = {
                "values": values.astype(np.float64),
                "times": vt.to_period("M"),
                "low": low,
                "high": high,
                "p_low": float(np.mean(values <= low)),
                "p_high": float(np.mean(values >= high)),
            }
    return out


def _iter_parquet_parts(path: str | Path) -> Iterable[pd.DataFrame]:
    path = Path(path)
    if path.is_dir():
        files = sorted(path.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No Parquet parts found under {path}")
        for file in files:
            yield pd.read_parquet(file)
    else:
        yield pd.read_parquet(path)


def _case_from_group(
    group: pd.DataFrame,
    *,
    climatology: Mapping[tuple[int, int], Mapping[str, object]],
    minimum_members: int,
) -> dict[str, object] | None:
    first = group.iloc[0]
    y = float(first["target_qobs_specific_mmday"])
    if not np.isfinite(y):
        return None
    subid = int(first["subid"])
    valid_month = int(first["valid_month"])
    clim = climatology.get((subid, valid_month))
    if clim is None:
        return None
    raw = group["Streamflow"].to_numpy(dtype=float)
    corrected = group["qbc_specific_mmday"].to_numpy(dtype=float)
    raw = raw[np.isfinite(raw)]
    corrected = corrected[np.isfinite(corrected)]
    if raw.size < minimum_members or corrected.size < minimum_members:
        return None

    valid_period = pd.Timestamp(first["valid_time"]).to_period("M")
    clim_values = np.asarray(clim["values"], dtype=float)
    clim_times = pd.PeriodIndex(clim["times"], freq="M")
    loo = clim_values[clim_times != valid_period]
    if loo.size == 0:
        loo = clim_values

    low = float(clim["low"])
    high = float(clim["high"])
    obs_low = float(y <= low)
    obs_high = float(y >= high)
    raw_prob_low = float(np.mean(raw <= low))
    raw_prob_high = float(np.mean(raw >= high))
    bc_prob_low = float(np.mean(corrected <= low))
    bc_prob_high = float(np.mean(corrected >= high))

    def summaries(values: np.ndarray, prefix: str) -> dict[str, float]:
        quantiles = np.quantile(values, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        return {
            f"{prefix}_mean": float(np.mean(values)),
            f"{prefix}_median": float(quantiles[3]),
            f"{prefix}_spread": float(np.std(values, ddof=0)),
            f"{prefix}_p05": float(quantiles[0]), f"{prefix}_p10": float(quantiles[1]),
            f"{prefix}_p25": float(quantiles[2]), f"{prefix}_p75": float(quantiles[4]),
            f"{prefix}_p90": float(quantiles[5]), f"{prefix}_p95": float(quantiles[6]),
            f"{prefix}_crps": ensemble_crps(values, y, fair=False),
            f"{prefix}_fair_crps": ensemble_crps(values, y, fair=True),
        }

    floor_rate = (
        float(np.mean(group["prediction_floor_applied"].to_numpy(dtype=float)))
        if "prediction_floor_applied" in group.columns
        else np.nan
    )
    mean_floor = (
        float(np.nanmean(group["prediction_floor_mmday"].to_numpy(dtype=float)))
        if "prediction_floor_mmday" in group.columns
        else np.nan
    )
    row: dict[str, object] = {
        "continent": first.get("continent", ""),
        "station_id": str(first["station_id"]), "subid": subid,
        "network_id": int(first.get("network_id", -1)),
        "init_time": pd.Timestamp(first["init_time"]),
        "valid_time": pd.Timestamp(first["valid_time"]),
        "initial_month": int(first["initial_month"]),
        "valid_month": valid_month, "lead": int(first["lead"]),
        "qobs_specific_mmday": y,
        "n_members_raw": int(raw.size), "n_members_corrected": int(corrected.size),
        "low_threshold_mmday": low, "high_threshold_mmday": high,
        "obs_low_event": obs_low, "obs_high_event": obs_high,
        "raw_prob_low": raw_prob_low, "raw_prob_high": raw_prob_high,
        "corrected_prob_low": bc_prob_low, "corrected_prob_high": bc_prob_high,
        "climatology_prob_low": float(clim["p_low"]),
        "climatology_prob_high": float(clim["p_high"]),
        "climatology_crps": ensemble_crps(loo, y, fair=False),
        "floor_application_rate": floor_rate,
        "mean_prediction_floor_mmday": mean_floor,
    }
    row.update(summaries(raw, "raw"))
    row.update(summaries(corrected, "corrected"))
    row["raw_brier_low"] = (raw_prob_low - obs_low) ** 2
    row["raw_brier_high"] = (raw_prob_high - obs_high) ** 2
    row["corrected_brier_low"] = (bc_prob_low - obs_low) ** 2
    row["corrected_brier_high"] = (bc_prob_high - obs_high) ** 2
    row["climatology_brier_low"] = (float(clim["p_low"]) - obs_low) ** 2
    row["climatology_brier_high"] = (float(clim["p_high"]) - obs_high) ** 2
    for p, lo, hi in ((50, 25, 75), (80, 10, 90), (90, 5, 95)):
        for prefix in ("raw", "corrected"):
            lower = row[f"{prefix}_p{lo:02d}"]
            upper = row[f"{prefix}_p{hi:02d}"]
            row[f"{prefix}_coverage{p}"] = float(lower <= y <= upper)
            row[f"{prefix}_width{p}"] = float(upper - lower)
    return row


def forecast_verification_cases(
    *,
    member_predictions_path: str | Path,
    observations_monthly: xr.Dataset,
    low_quantile: float = 0.10,
    high_quantile: float = 0.90,
    minimum_members: int = 20,
    min_climatology_years: int = 5,
    evaluation_flag: str = "test_metric_eligible",
) -> pd.DataFrame:
    """Build one score-rich row per forecast verification case."""
    climatology = _observation_climatology(
        observations_monthly,
        low_quantile=low_quantile,
        high_quantile=high_quantile,
        min_years=min_climatology_years,
    )
    keys = ["station_id", "subid", "init_time", "valid_time", "initial_month", "valid_month", "lead"]
    cases: list[dict[str, object]] = []
    for frame in _iter_parquet_parts(member_predictions_path):
        if evaluation_flag in frame.columns:
            frame = frame.loc[frame[evaluation_flag].astype(bool)]
        else:
            frame = frame.loc[np.isfinite(frame["target_qobs_specific_mmday"].to_numpy(dtype=float))]
        if frame.empty:
            continue
        for _, group in frame.groupby(keys, sort=False, dropna=False):
            row = _case_from_group(group, climatology=climatology, minimum_members=minimum_members)
            if row is not None:
                cases.append(row)
    return pd.DataFrame(cases)


def _safe_skill(score: float, reference: float) -> float:
    return 1.0 - score / reference if np.isfinite(score) and np.isfinite(reference) and reference != 0.0 else np.nan


def forecast_metric_table(
    cases: pd.DataFrame,
    *,
    minimum_cases: int = 5,
) -> pd.DataFrame:
    """Aggregate cases to station x initialization-month x lead scores.

    Skill scores are reported only when at least ``minimum_cases`` independent
    verifying dates are available for the group. The verification-case table
    remains untouched, so single cases are still available for exploratory plots.
    """
    if minimum_cases < 1:
        raise ValueError("minimum_cases must be at least 1.")
    if cases.empty:
        return pd.DataFrame()
    grouping = ["continent", "station_id", "subid", "initial_month", "lead", "valid_month"]
    rows: list[dict[str, object]] = []
    for keys, group in cases.groupby(grouping, sort=False, dropna=False):
        base = dict(zip(grouping, keys, strict=True))
        n_cases = int(len(group))
        statistically_eligible = n_cases >= minimum_cases
        base["statistically_eligible"] = statistically_eligible
        y = group["qobs_specific_mmday"].to_numpy(dtype=float)
        for product, pred_col in (("raw", "raw_mean"), ("corrected", "corrected_mean")):
            pred = group[pred_col].to_numpy(dtype=float)
            dmetrics = deterministic_metrics(y, pred)
            if not statistically_eligible:
                dmetrics = {name: np.nan for name in dmetrics}
            dunits = {
                "KGE": "1", "KGE2012": "1", "NSE": "1", "RMSE": "mm/day",
                "MAE": "mm/day", "PBIAS": "%", "correlation": "1",
                "variability_ratio": "1", "bias_ratio": "1", "NRMSE_std": "1",
            }
            for name, value in dmetrics.items():
                rows.append({**base, "family": "forecast_deterministic", "product": product,
                             "resolution": "monthly", "metric": name, "value": value,
                             "units": dunits[name], "n": n_cases, "reference": "observations"})

            crps = float(np.nanmean(group[f"{product}_crps"]))
            fair_crps = float(np.nanmean(group[f"{product}_fair_crps"]))
            clim_crps = float(np.nanmean(group["climatology_crps"]))
            prob_values = {
                "CRPS": (crps, "mm/day", "observations"),
                "fair_CRPS": (fair_crps, "mm/day", "observations"),
                "CRPSS_climatology": (_safe_skill(crps, clim_crps), "1", "observed_climatology"),
                "Brier_low": (float(np.nanmean(group[f"{product}_brier_low"])), "1", "observations"),
                "Brier_high": (float(np.nanmean(group[f"{product}_brier_high"])), "1", "observations"),
                "spread_rms": (float(np.sqrt(np.nanmean(group[f"{product}_spread"] ** 2))), "mm/day", "observations"),
            }
            rmse_mean = dmetrics["RMSE"]
            prob_values["spread_skill_ratio"] = (
                prob_values["spread_rms"][0] / rmse_mean if np.isfinite(rmse_mean) and rmse_mean > 0 else np.nan,
                "1", "observations",
            )
            for event in ("low", "high"):
                bs = prob_values[f"Brier_{event}"][0]
                bs_clim = float(np.nanmean(group[f"climatology_brier_{event}"]))
                prob_values[f"BSS_climatology_{event}"] = (
                    _safe_skill(bs, bs_clim), "1", "observed_climatology"
                )
            for interval in (50, 80, 90):
                prob_values[f"coverage_{interval}"] = (
                    float(np.nanmean(group[f"{product}_coverage{interval}"])), "1", "observations"
                )
                prob_values[f"interval_width_{interval}"] = (
                    float(np.nanmean(group[f"{product}_width{interval}"])), "mm/day", "observations"
                )
            for name, (value, unit, reference) in prob_values.items():
                if not statistically_eligible:
                    value = np.nan
                rows.append({**base, "family": "forecast_probabilistic", "product": product,
                             "resolution": "monthly", "metric": name, "value": value,
                             "units": unit, "n": n_cases, "reference": reference})

        # Skill of the corrected distribution relative to the raw forecast.
        raw_crps = float(np.nanmean(group["raw_crps"]))
        corrected_crps = float(np.nanmean(group["corrected_crps"]))
        rows.append({**base, "family": "forecast_probabilistic", "product": "corrected",
                     "resolution": "monthly", "metric": "CRPSS_raw",
                     "value": (_safe_skill(corrected_crps, raw_crps) if statistically_eligible else np.nan), "units": "1",
                     "n": n_cases, "reference": "raw_forecast"})
        for event in ("low", "high"):
            raw_bs = float(np.nanmean(group[f"raw_brier_{event}"]))
            corr_bs = float(np.nanmean(group[f"corrected_brier_{event}"]))
            rows.append({**base, "family": "forecast_probabilistic", "product": "corrected",
                         "resolution": "monthly", "metric": f"BSS_raw_{event}",
                         "value": (_safe_skill(corr_bs, raw_bs) if statistically_eligible else np.nan), "units": "1",
                         "n": n_cases, "reference": "raw_forecast"})
        if "floor_application_rate" in group:
            rows.append({**base, "family": "postprocessing_diagnostic", "product": "corrected",
                         "resolution": "monthly", "metric": "floor_application_rate",
                         "value": float(np.nanmean(group["floor_application_rate"])), "units": "1",
                         "n": n_cases, "reference": "none"})
    return pd.DataFrame(rows)


def reliability_table(
    cases: pd.DataFrame,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Create reusable reliability-diagram data pooled by init month and lead."""
    if cases.empty:
        return pd.DataFrame()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, object]] = []
    for product in ("raw", "corrected"):
        for event in ("low", "high"):
            pcol = f"{product}_prob_{event}" if f"{product}_prob_{event}" in cases else f"{product}_prob_{event}"
            ocol = f"obs_{event}_event"
            for (continent, init_month, lead), group in cases.groupby(
                ["continent", "initial_month", "lead"], sort=False
            ):
                probs = group[pcol].to_numpy(dtype=float)
                obs = group[ocol].to_numpy(dtype=float)
                idx = np.clip(np.digitize(probs, bins, right=True) - 1, 0, n_bins - 1)
                for b in range(n_bins):
                    use = idx == b
                    if not use.any():
                        continue
                    rows.append({
                        "continent": continent, "initial_month": int(init_month), "lead": int(lead),
                        "product": product, "event": event, "probability_bin": b,
                        "bin_left": float(bins[b]), "bin_right": float(bins[b + 1]),
                        "mean_forecast_probability": float(np.mean(probs[use])),
                        "observed_frequency": float(np.mean(obs[use])), "n": int(use.sum()),
                    })
    return pd.DataFrame(rows)
