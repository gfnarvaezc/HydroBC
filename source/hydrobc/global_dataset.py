"""Global pooled Phase-5 dataset construction for HydroBC."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from hydrobc.splitting import entity_holdout_labels


@dataclass(frozen=True)
class GlobalDatasetDiagnostics:
    """Summary of one pooled multi-continent Phase-5 dataset."""

    continents: tuple[str, ...]
    default_split_scheme: str
    test_fraction: float
    n_cv_folds: int
    n_stations: int
    n_networks: int
    n_rows: int
    n_rows_with_target: int
    n_train_eligible_rows: int
    n_test_metric_eligible_rows: int
    station_train_count: int
    station_test_count: int
    network_train_count: int
    network_test_count: int
    network_overlap: int
    per_continent: dict[str, dict[str, int]]


def _entity_key(continent: pd.Series, values: pd.Series) -> pd.Series:
    return continent.astype(str) + ":" + values.astype(str)


def _weighted_folds(
    entities: Sequence[str],
    weights: Sequence[float],
    *,
    n_folds: int,
    seed: int,
) -> dict[str, int]:
    """Assign entities to folds while balancing effective eligible-row weight."""
    entities_arr = np.asarray(entities, dtype=object)
    weights_arr = np.asarray(weights, dtype=float)
    if entities_arr.size == 0:
        return {}
    if entities_arr.size != weights_arr.size:
        raise ValueError("entities and weights must have equal length.")
    folds = min(max(2, int(n_folds)), entities_arr.size)
    rng = np.random.default_rng(seed)
    random_rank = rng.permutation(entities_arr.size)
    sort_key = np.lexsort((random_rank, -weights_arr))
    loads = np.zeros(folds, dtype=float)
    mapping: dict[str, int] = {}
    for idx in sort_key:
        fold = int(np.argmin(loads))
        entity = str(entities_arr[idx])
        mapping[entity] = fold
        loads[fold] += float(max(weights_arr[idx], 1.0))
    return mapping


def _manifest_contract(manifest: Mapping[str, object]) -> dict[str, object]:
    keys = [
        "target",
        "static_features",
        "initial_condition_features",
        "forecast_features",
        "temporal_features_global",
        "temporal_features_by_initial_month",
        "leakage_exclusions",
        "units",
    ]
    return {key: manifest.get(key) for key in keys}


def build_global_dataset(
    *,
    inputs: Mapping[str, str | Path],
    output_dir: str | Path,
    default_split_scheme: str,
    test_fraction: float,
    random_seed: int,
    n_cv_folds: int,
    parquet_compression: str = "zstd",
    qc_path: str | Path | None = None,
) -> GlobalDatasetDiagnostics:
    """Pool continent Phase-5 tables and rebuild spatial splits globally.

    Outer station/network holdouts are created independently within each
    continent so every sufficiently populated continent contributes to both
    training and test sets. Inner CV folds are then balanced globally using the
    number of available target rows as entity weights.
    """
    if default_split_scheme not in {"station_holdout", "network_holdout"}:
        raise ValueError(
            "Global pooling currently supports station_holdout or network_holdout."
        )
    if not 0.0 < float(test_fraction) < 1.0:
        raise ValueError("test_fraction must be in (0, 1).")

    output_dir = Path(output_dir)
    parts_dir = output_dir / "global_mean_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog_parts: list[pd.DataFrame] = []
    manifests: dict[str, dict[str, object]] = {}
    source_dirs: dict[str, Path] = {}

    for continent, raw_path in inputs.items():
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(path)
        source_dirs[continent] = path.parent
        probe = pd.read_parquet(
            path,
            columns=[
                "continent",
                "station_id",
                "network_id",
                "target_available",
                "metric_eligible",
            ],
        )
        if probe.empty:
            raise ValueError(f"Input dataset is empty for {continent}: {path}")
        observed_continents = set(probe["continent"].dropna().astype(str).unique())
        if observed_continents != {continent}:
            raise ValueError(
                f"Continent column mismatch for {continent}: {sorted(observed_continents)}"
            )
        grouped = (
            probe.groupby(["continent", "station_id", "network_id"], observed=True)
            .agg(
                target_rows=("target_available", "sum"),
                metric_rows=("metric_eligible", "sum"),
            )
            .reset_index()
        )
        catalog_parts.append(grouped)

        manifest_path = path.parent / f"feature_manifest_{continent}.json"
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)
        manifests[continent] = json.loads(manifest_path.read_text(encoding="utf-8"))

    catalog = pd.concat(catalog_parts, ignore_index=True)
    catalog["station_uid"] = _entity_key(catalog["continent"], catalog["station_id"])
    catalog["network_uid"] = _entity_key(catalog["continent"], catalog["network_id"])

    contracts = {continent: _manifest_contract(value) for continent, value in manifests.items()}
    first_continent = next(iter(inputs))
    reference_contract = contracts[first_continent]
    inconsistent = [name for name, value in contracts.items() if value != reference_contract]
    if inconsistent:
        raise ValueError(
            "Feature manifests are not compatible across continents: "
            + ", ".join(inconsistent)
        )

    # Create continent-stratified outer splits. This preserves the operational
    # distinction between station interpolation and complete-network transfer.
    station_split_map: dict[str, str] = {}
    network_split_map: dict[str, str] = {}
    for index, continent in enumerate(inputs):
        sub = catalog.loc[catalog["continent"] == continent].copy()
        if sub["station_uid"].nunique() < 2:
            raise ValueError(f"At least two stations are required for {continent}.")
        station_labels = entity_holdout_labels(
            sub["station_uid"].to_numpy(dtype=object),
            test_fraction=float(test_fraction),
            seed=int(random_seed) + 1000 * index,
        )
        station_split_map.update(
            zip(sub["station_uid"].astype(str), station_labels, strict=True)
        )
        network_labels = entity_holdout_labels(
            sub["network_uid"].to_numpy(dtype=object),
            test_fraction=float(test_fraction),
            seed=int(random_seed) + 1000 * index + 1,
        )
        network_split_map.update(
            zip(sub["network_uid"].astype(str), network_labels, strict=True)
        )

    catalog["split_station"] = catalog["station_uid"].map(station_split_map)
    catalog["split_network"] = catalog["network_uid"].map(network_split_map)

    # Balance inner folds by effective target rows, not merely by entity count.
    station_train = catalog.loc[catalog["split_station"] == "train"].copy()
    station_fold_map = _weighted_folds(
        station_train["station_uid"].astype(str).tolist(),
        station_train["target_rows"].astype(float).tolist(),
        n_folds=int(n_cv_folds),
        seed=int(random_seed) + 20001,
    )

    network_weights = (
        catalog.loc[catalog["split_network"] == "train"]
        .groupby("network_uid", observed=True)["target_rows"]
        .sum()
        .reset_index()
    )
    network_fold_map = _weighted_folds(
        network_weights["network_uid"].astype(str).tolist(),
        network_weights["target_rows"].astype(float).tolist(),
        n_folds=int(n_cv_folds),
        seed=int(random_seed) + 20002,
    )

    station_lookup = catalog.set_index("station_uid")
    total_rows = 0
    target_rows_total = 0
    train_rows_total = 0
    test_metric_rows_total = 0
    per_continent: dict[str, dict[str, int]] = {}

    for continent, raw_path in inputs.items():
        path = Path(raw_path)
        frame = pd.read_parquet(path)
        station_uid = _entity_key(frame["continent"], frame["station_id"])
        network_uid = _entity_key(frame["continent"], frame["network_id"])

        frame["split_station"] = station_uid.map(station_split_map).to_numpy(dtype=object)
        frame["split_network"] = network_uid.map(network_split_map).to_numpy(dtype=object)
        frame["cv_fold_station"] = np.asarray(
            [station_fold_map.get(str(value), -1) for value in station_uid], dtype=np.int16
        )
        frame["cv_fold_network"] = np.asarray(
            [network_fold_map.get(str(value), -1) for value in network_uid], dtype=np.int16
        )

        suffix = default_split_scheme.replace("_holdout", "")
        frame["split"] = frame[f"split_{suffix}"]
        frame["cv_fold"] = frame[f"cv_fold_{suffix}"].astype(np.int16)
        frame["train_eligible"] = (
            (frame["split"] == "train") & frame["target_available"].astype(bool)
        )
        frame["test_metric_eligible"] = (
            (frame["split"] == "test") & frame["metric_eligible"].astype(bool)
        )

        out = parts_dir / f"ml_ensemble_mean_{continent}.parquet"
        frame.to_parquet(out, index=False, compression=parquet_compression)

        station_features = source_dirs[continent] / f"station_features_{continent}.parquet"
        if not station_features.exists():
            raise FileNotFoundError(station_features)
        shutil.copy2(station_features, output_dir / station_features.name)

        n_target = int(frame["target_available"].sum())
        n_train = int(frame["train_eligible"].sum())
        n_test_metric = int(frame["test_metric_eligible"].sum())
        total_rows += len(frame)
        target_rows_total += n_target
        train_rows_total += n_train
        test_metric_rows_total += n_test_metric
        continent_catalog = catalog.loc[catalog["continent"] == continent]
        per_continent[continent] = {
            "stations": int(continent_catalog["station_uid"].nunique()),
            "networks": int(continent_catalog["network_uid"].nunique()),
            "rows": int(len(frame)),
            "target_rows": n_target,
            "train_eligible_rows": n_train,
            "test_metric_eligible_rows": n_test_metric,
            "station_test": int((continent_catalog["split_station"] == "test").sum()),
            "network_test": int(
                continent_catalog.loc[
                    continent_catalog["split_network"] == "test", "network_uid"
                ].nunique()
            ),
        }

    global_manifest = dict(manifests[first_continent])
    global_manifest["scope"] = "global_pooled"
    global_manifest["continents"] = list(inputs)
    (output_dir / "feature_manifest_global.json").write_text(
        json.dumps(global_manifest, indent=2), encoding="utf-8"
    )

    station_train_count = int((catalog["split_station"] == "train").sum())
    station_test_count = int((catalog["split_station"] == "test").sum())
    network_split_table = catalog[["network_uid", "split_network"]].drop_duplicates()
    network_train_count = int((network_split_table["split_network"] == "train").sum())
    network_test_count = int((network_split_table["split_network"] == "test").sum())
    train_networks = set(
        network_split_table.loc[network_split_table["split_network"] == "train", "network_uid"]
    )
    test_networks = set(
        network_split_table.loc[network_split_table["split_network"] == "test", "network_uid"]
    )

    diagnostics = GlobalDatasetDiagnostics(
        continents=tuple(inputs),
        default_split_scheme=default_split_scheme,
        test_fraction=float(test_fraction),
        n_cv_folds=int(n_cv_folds),
        n_stations=int(catalog["station_uid"].nunique()),
        n_networks=int(catalog["network_uid"].nunique()),
        n_rows=int(total_rows),
        n_rows_with_target=int(target_rows_total),
        n_train_eligible_rows=int(train_rows_total),
        n_test_metric_eligible_rows=int(test_metric_rows_total),
        station_train_count=station_train_count,
        station_test_count=station_test_count,
        network_train_count=network_train_count,
        network_test_count=network_test_count,
        network_overlap=len(train_networks & test_networks),
        per_continent=per_continent,
    )
    if qc_path is None:
        qc_path = output_dir / "global_dataset_qc.json"
    qc_path = Path(qc_path)
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    qc_path.write_text(json.dumps(asdict(diagnostics), indent=2), encoding="utf-8")
    return diagnostics
