#!/usr/bin/env python3
"""Build a hydrologically stratified station holdout for the global experiment."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


HOME = Path(__import__("os").environ["HYDROBC_HOME"])

SOURCE = (
    HOME
    / "hydrobc_runs"
    / "global_1990_2016_station"
    / "dataset"
)

RUN_ROOT = (
    HOME
    / "hydrobc_runs"
    / "global_1990_2016_hydrocluster_ph"
)

OUT = RUN_ROOT / "dataset"
OUT_MEAN = OUT / "global_mean_parts"

BASE_CONFIG = (
    HOME
    / "hydrobc_wwhype_v0_16"
    / "configs"
    / "global_training"
    / "station_lrmae.yaml"
)

OUT_CONFIG = (
    HOME
    / "hydrobc_wwhype_v0_16"
    / "configs"
    / "global_training"
    / "hydrocluster_ph.yaml"
)

CONTINENTS = [
    "africa",
    "asia",
    "europe",
    "ice-greenland",
    "n-america",
    "oceania",
    "s-america",
]

SIGNATURES = [
    "Qm",
    "q05",
    "q95",
    "q70",
    "mFDC",
    "DPar",
    "CV",
    "Flash",
    "PD",
    "RLD",
    "DLD",
    "BFI",
    "RC",
    "EQP",
    "HPC",
]

K_CANDIDATES = list(range(15, 26))
TEST_FRACTION = 0.20
N_FOLDS = 5
SEED = 42
BATCH_SIZE = 500_000


def uid(continent: pd.Series, station: pd.Series) -> pd.Series:
    return (
        continent.astype(str)
        + "::"
        + station.astype(str)
    )


RUN_ROOT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
OUT_MEAN.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Load one row per station
# =============================================================================

frames = []

for continent in CONTINENTS:
    path = SOURCE / f"station_features_{continent}.parquet"

    frame = pd.read_parquet(path)

    required = [
        "station_id",
        "subid",
        *SIGNATURES,
    ]

    missing = [
        col
        for col in required
        if col not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{continent}: missing required columns: {missing}"
        )

    frame = frame.copy()
    frame["continent"] = continent
    frame["station_uid"] = uid(
        frame["continent"],
        frame["station_id"],
    )

    frames.append(frame)


stations = pd.concat(
    frames,
    ignore_index=True,
)

if stations["station_uid"].duplicated().any():
    raise RuntimeError(
        "station_uid is not unique."
    )


# =============================================================================
# Prepare hydrological-signature feature space
# =============================================================================

Xraw = stations[SIGNATURES].copy()

Xraw = Xraw.replace(
    [np.inf, -np.inf],
    np.nan,
)

missing_fraction = (
    Xraw.isna()
    .mean()
    .rename("missing_fraction")
)

medians = Xraw.median(
    axis=0,
    skipna=True,
)

if medians.isna().any():
    bad = medians.index[
        medians.isna()
    ].tolist()

    raise RuntimeError(
        f"Completely missing signatures: {bad}"
    )

Xfilled = Xraw.fillna(
    medians
)

scaler = StandardScaler()

X = scaler.fit_transform(
    Xfilled.to_numpy(dtype=np.float64)
)


# =============================================================================
# Select number of clusters using silhouette score
# =============================================================================

selection_rows = []

best_score = -np.inf
best_k = None
best_labels = None

for k in K_CANDIDATES:

    model = KMeans(
        n_clusters=k,
        random_state=SEED,
        n_init=20,
        max_iter=500,
    )

    labels = model.fit_predict(X)

    counts = np.bincount(
        labels,
        minlength=k,
    )

    score = silhouette_score(
        X,
        labels,
        sample_size=min(
            5000,
            len(X),
        ),
        random_state=SEED,
    )

    selection_rows.append(
        {
            "k": k,
            "silhouette": float(score),
            "minimum_cluster_size": int(counts.min()),
            "maximum_cluster_size": int(counts.max()),
        }
    )

    if score > best_score:
        best_score = score
        best_k = k
        best_labels = labels.copy()


stations["hydro_cluster"] = (
    best_labels.astype(np.int16)
    + 1
)


# =============================================================================
# Outer split and cluster-stratified CV folds
# =============================================================================

stations["split"] = "train"
stations["cv_fold"] = np.int16(-1)

for cluster in sorted(
    stations["hydro_cluster"].unique()
):

    idx = stations.index[
        stations["hydro_cluster"].eq(cluster)
    ].to_numpy()

    rng = np.random.default_rng(
        SEED + int(cluster)
    )

    perm = rng.permutation(idx)

    n_test = int(
        round(
            TEST_FRACTION
            * len(perm)
        )
    )

    n_test = max(
        1,
        min(
            n_test,
            len(perm) - 1,
        ),
    )

    test_idx = perm[:n_test]
    train_idx = perm[n_test:]

    stations.loc[
        test_idx,
        "split",
    ] = "test"

    train_perm = rng.permutation(
        train_idx
    )

    fold_ids = (
        np.arange(
            len(train_perm)
        )
        % N_FOLDS
    ).astype(np.int16)

    stations.loc[
        train_perm,
        "cv_fold",
    ] = fold_ids


# =============================================================================
# Diagnostics
# =============================================================================

cluster_summary = (
    stations.groupby(
        "hydro_cluster",
        observed=True,
    )
    .agg(
        stations=("station_uid", "size"),
        train=("split", lambda x: int((x == "train").sum())),
        test=("split", lambda x: int((x == "test").sum())),
    )
    .reset_index()
)

cluster_summary["test_fraction"] = (
    cluster_summary["test"]
    / cluster_summary["stations"]
)

continent_summary = (
    stations.groupby(
        ["continent", "split"],
        observed=True,
    )
    .size()
    .unstack(
        fill_value=0
    )
)

continent_summary["test_fraction"] = (
    continent_summary.get("test", 0)
    / continent_summary.sum(axis=1)
)


selection = pd.DataFrame(
    selection_rows
)

selection.to_csv(
    RUN_ROOT
    / "cluster_number_selection.csv",
    index=False,
)

cluster_summary.to_csv(
    RUN_ROOT
    / "cluster_split_summary.csv",
    index=False,
)

continent_summary.to_csv(
    RUN_ROOT
    / "continent_split_summary.csv"
)

stations[
    [
        "continent",
        "station_id",
        "subid",
        "station_uid",
        "hydro_cluster",
        "split",
        "cv_fold",
        *SIGNATURES,
    ]
].to_parquet(
    RUN_ROOT
    / "hydrocluster_station_assignments.parquet",
    index=False,
)

stations[
    [
        "continent",
        "station_id",
        "subid",
        "hydro_cluster",
        "split",
        "cv_fold",
    ]
].to_csv(
    RUN_ROOT
    / "hydrocluster_station_assignments.csv",
    index=False,
)

missing_fraction.to_csv(
    RUN_ROOT
    / "signature_missing_fraction.csv"
)


# =============================================================================
# Rewrite station-feature tables
# =============================================================================

lookup = stations.set_index(
    "station_uid"
)

split_map = lookup["split"].to_dict()
fold_map = lookup["cv_fold"].to_dict()
cluster_map = lookup[
    "hydro_cluster"
].to_dict()


for continent in CONTINENTS:

    source = (
        SOURCE
        / f"station_features_{continent}.parquet"
    )

    target = (
        OUT
        / f"station_features_{continent}.parquet"
    )

    frame = pd.read_parquet(
        source
    )

    frame["continent"] = continent

    keys = uid(
        frame["continent"],
        frame["station_id"],
    )

    frame["hydro_cluster"] = keys.map(
        cluster_map
    ).astype(np.int16)

    frame["split_hydrocluster"] = keys.map(
        split_map
    )

    frame["cv_fold_hydrocluster"] = keys.map(
        fold_map
    ).astype(np.int16)

    frame.to_parquet(
        target,
        index=False,
        compression="zstd",
    )


# =============================================================================
# Rewrite ensemble-mean Phase-5 tables in streaming mode
# =============================================================================

for continent in CONTINENTS:

    source = (
        SOURCE
        / "global_mean_parts"
        / f"ml_ensemble_mean_{continent}.parquet"
    )

    target = (
        OUT_MEAN
        / f"ml_ensemble_mean_{continent}.parquet"
    )

    print(
        f"Rewriting {continent}: {source}",
        flush=True,
    )

    parquet = pq.ParquetFile(
        source
    )

    writer = None

    try:
        for ibatch, batch in enumerate(
            parquet.iter_batches(
                batch_size=BATCH_SIZE
            ),
            start=1,
        ):

            frame = batch.to_pandas()

            if "continent" not in frame.columns:
                frame["continent"] = continent

            keys = uid(
                frame["continent"],
                frame["station_id"],
            )

            split = keys.map(
                split_map
            )

            fold = keys.map(
                fold_map
            )

            cluster = keys.map(
                cluster_map
            )

            if split.isna().any():
                raise RuntimeError(
                    f"{continent}: unmatched stations while rewriting dataset."
                )

            frame["hydro_cluster"] = (
                cluster.astype(np.int16)
            )

            frame["split_hydrocluster"] = split
            frame["cv_fold_hydrocluster"] = (
                fold.astype(np.int16)
            )

            frame["split"] = split

            frame["cv_fold"] = (
                fold.astype(np.int16)
            )

            if "split_station" in frame.columns:
                frame["split_station"] = split

            if "cv_fold_station" in frame.columns:
                frame["cv_fold_station"] = (
                    fold.astype(np.int16)
                )

            frame["train_eligible"] = (
                frame["split"].eq("train")
                & frame["target_available"].astype(bool)
            )

            frame["test_metric_eligible"] = (
                frame["split"].eq("test")
                & frame["metric_eligible"].astype(bool)
            )

            table = pa.Table.from_pandas(
                frame,
                preserve_index=False,
            )

            if writer is None:
                writer = pq.ParquetWriter(
                    target,
                    table.schema,
                    compression="zstd",
                )

            writer.write_table(
                table
            )

            print(
                f"  batch {ibatch}",
                flush=True,
            )

    finally:
        if writer is not None:
            writer.close()


# =============================================================================
# Copy global feature manifest
# =============================================================================

source_manifest = (
    SOURCE
    / "feature_manifest_global.json"
)

target_manifest = (
    OUT
    / "feature_manifest_global.json"
)

shutil.copy2(
    source_manifest,
    target_manifest,
)


# =============================================================================
# Create experiment config
# =============================================================================

config = yaml.safe_load(
    BASE_CONFIG.read_text()
)

config["project"]["name"] = (
    "Global hydrologically stratified station holdout - Optimized PH"
)

outputs = config["paths"]["outputs"]

outputs["dataset"] = str(
    OUT
)

outputs["models"] = str(
    RUN_ROOT / "models"
)

outputs["predictions"] = str(
    RUN_ROOT / "predictions"
)

outputs["evaluation"] = str(
    RUN_ROOT / "evaluation"
)

outputs["qc"] = str(
    RUN_ROOT / "qc"
)

config["training"]["target"]["mode"] = (
    "log_residual"
)

config["training"]["ensemble_strategy"]["default"] = (
    "mean"
)

config["training"]["member_correction_strategy"]["default"] = (
    "ensemble_mean_shift"
)

config["training"]["xgboost"]["objective"] = (
    "reg:pseudohubererror"
)

OUT_CONFIG.write_text(
    yaml.safe_dump(
        config,
        sort_keys=False,
    )
)


# =============================================================================
# Run metadata
# =============================================================================

metadata = {
    "signature_columns": SIGNATURES,
    "scaling": "StandardScaler after global-median imputation",
    "cluster_algorithm": "KMeans",
    "candidate_k": K_CANDIDATES,
    "selection_metric": "silhouette_score",
    "selected_k": int(best_k),
    "selected_silhouette": float(best_score),
    "test_fraction_target": TEST_FRACTION,
    "cv_folds": N_FOLDS,
    "random_seed": SEED,
    "n_stations": int(len(stations)),
    "global_test_fraction": float(
        stations["split"].eq("test").mean()
    ),
}

(
    RUN_ROOT
    / "hydrocluster_split_metadata.json"
).write_text(
    json.dumps(
        metadata,
        indent=2,
    )
)


print()
print("=" * 100)
print("HYDROLOGICALLY STRATIFIED SPLIT")
print("=" * 100)
print(f"Stations             : {len(stations):,}")
print(f"Selected k           : {best_k}")
print(f"Silhouette           : {best_score:.4f}")
print(
    "Global test fraction:",
    f"{stations['split'].eq('test').mean():.4f}",
)

print()
print("Cluster split:")
print(
    cluster_summary.to_string(
        index=False
    )
)

print()
print("Continent split:")
print(
    continent_summary.to_string()
)

print()
print("Config:")
print(OUT_CONFIG)
