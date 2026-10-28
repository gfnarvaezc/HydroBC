#!/usr/bin/env python3

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

import hydrobc.training as ht


parser = argparse.ArgumentParser()

parser.add_argument(
    "--month",
    type=int,
    required=True,
)

args = parser.parse_args()

month = args.month

if month < 1 or month > 12:
    raise ValueError(month)


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

B1 = (
    ROOT
    / "B1_final_monthly_strict_1990_2005_to_2006_2016"
)

MPEM = (
    ROOT
    / "MPEM_temporal_validation_1990_2005_to_2006_2016"
)


dataset = (
    B1
    / "datasets"
    / f"month_{month:02d}"
)


model_dir = (
    B1
    / "optuna"
    / f"month_{month:02d}"
    / "full"
    / "models"
    / "global"
    / "global_mean_log_residual"
    / "global"
)


metadata_file = (
    model_dir
    / "metadata.json"
)


config_file = (
    B1
    / "optuna"
    / f"month_{month:02d}"
    / "full_training_config.yaml"
)


output_file = (
    MPEM
    / "oof"
    / f"month_{month:02d}.parquet"
)


metadata = json.loads(
    metadata_file.read_text()
)


config = yaml.safe_load(
    config_file.read_text()
)


features = list(
    metadata["features"]
)

target = str(
    metadata["target"]
)

target_mode = str(
    metadata["target_mode"]
)

params = dict(
    metadata["params"]
)


# Production tree count must be fixed.
if "n_estimators" not in params:
    raise RuntimeError(
        f"Month {month:02d}: n_estimators absent from metadata."
    )


params.pop(
    "early_stopping_rounds",
    None,
)

params["n_jobs"] = int(
    os.environ.get(
        "SLURM_CPUS_PER_TASK",
        16,
    )
)


prediction_floor = (
    config
    .get("training", {})
    .get("xgboost", {})
    .get(
        "prediction_floor",
        {"strategy": "zero"},
    )
)


print("=" * 140)
print(f"MPEM TEMPORAL OOF — MONTH {month:02d}")
print("=" * 140)

print("Dataset        :", dataset)
print("Features       :", len(features))
print("Target mode    :", target_mode)
print("Objective      :", params.get("objective"))
print("n_estimators   :", params.get("n_estimators"))
print()


frame = pd.read_parquet(
    dataset
)


required = {
    *features,
    target,
    "Streamflow",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "lead",
    "initial_month",
    "cv_fold",
    "continent",
}

missing = required.difference(
    frame.columns
)

if missing:
    raise RuntimeError(
        f"Missing columns: {sorted(missing)}"
    )


frame["valid_time"] = pd.to_datetime(
    frame["valid_time"]
)


# ---------------------------------------------------------------------------
# Temporal leakage guard.
# ---------------------------------------------------------------------------

cutoff = pd.Timestamp(
    "2006-01-01"
)

if (
    frame["valid_time"]
    >= cutoff
).any():

    raise RuntimeError(
        f"Month {month:02d}: POST-2005 ROWS FOUND."
    )


if "train_eligible" in frame.columns:

    if not frame[
        "train_eligible"
    ].astype(bool).all():

        raise RuntimeError(
            f"Month {month:02d}: outer-test rows found."
        )


if not (
    frame["initial_month"]
    .astype(int)
    .eq(month)
    .all()
):

    raise RuntimeError(
        "Mixed initialization months."
    )


# ---------------------------------------------------------------------------
# Valid training targets.
# ---------------------------------------------------------------------------

obs = frame[
    target
].to_numpy(dtype=float)

raw = frame[
    "Streamflow"
].to_numpy(dtype=float)


valid = (
    np.isfinite(obs)
    & np.isfinite(raw)
    & (obs >= 0.0)
    & (raw >= 0.0)
    & (
        frame[
            "cv_fold"
        ].to_numpy(dtype=int)
        >= 0
    )
)


frame = (
    frame.loc[
        valid
    ]
    .reset_index(
        drop=True
    )
)


# ---------------------------------------------------------------------------
# Confirm station-disjoint fold assignment.
# ---------------------------------------------------------------------------

station_fold_counts = (
    frame[
        [
            "station_id",
            "cv_fold",
        ]
    ]
    .drop_duplicates()
    .groupby(
        "station_id",
        observed=True,
    )[
        "cv_fold"
    ]
    .nunique()
)


if (
    station_fold_counts
    > 1
).any():

    raise RuntimeError(
        "Station occurs in more than one cv_fold."
    )


folds = sorted(
    frame[
        "cv_fold"
    ]
    .astype(int)
    .unique()
    .tolist()
)


print(
    "Original CV folds:",
    folds
)


if len(folds) < 3:
    raise RuntimeError(
        "Too few station folds for OOF."
    )


parts = []


# ---------------------------------------------------------------------------
# One completely held-out station fold at a time.
# ---------------------------------------------------------------------------

for fold in folds:

    is_valid = (
        frame[
            "cv_fold"
        ]
        .astype(int)
        .eq(fold)
    )


    train = (
        frame.loc[
            ~is_valid
        ]
        .copy()
    )


    valid_frame = (
        frame.loc[
            is_valid
        ]
        .copy()
    )


    train_stations = set(
        train[
            "station_id"
        ]
        .astype(str)
    )

    valid_stations = set(
        valid_frame[
            "station_id"
        ]
        .astype(str)
    )


    overlap = (
        train_stations
        & valid_stations
    )


    if overlap:
        raise RuntimeError(
            f"Station leakage in fold {fold}: {len(overlap)}"
        )


    print(
        f"Fold {fold}: "
        f"train rows={len(train):,}; "
        f"validation rows={len(valid_frame):,}; "
        f"validation stations={len(valid_stations):,}",
        flush=True,
    )


    y_train = ht._training_label(
        train,
        target,
        target_mode,
    )


    model = xgb.XGBRegressor(
        **params
    )


    model.fit(
        train[
            features
        ],
        y_train,
        verbose=False,
    )


    # Use HydroBC's own prediction reconstruction.
    with tempfile.TemporaryDirectory(
        prefix=(
            f"mpem_m{month:02d}_"
            f"fold{fold}_"
        ),
        dir=str(MPEM),
    ) as tmp_dir:

        tmp_dir = Path(
            tmp_dir
        )


        model_root = (
            tmp_dir
            / "model"
        )

        bundle = (
            model_root
            / "global"
        )

        bundle.mkdir(
            parents=True,
            exist_ok=True,
        )


        model.save_model(
            bundle
            / "model.json"
        )


        tmp_metadata = dict(
            metadata
        )

        tmp_metadata[
            "params"
        ] = params


        (
            bundle
            / "metadata.json"
        ).write_text(
            json.dumps(
                tmp_metadata,
                indent=2,
            )
        )


        input_file = (
            tmp_dir
            / "validation.parquet"
        )

        prediction_file = (
            tmp_dir
            / "prediction.parquet"
        )


        valid_frame.to_parquet(
            input_file,
            index=False,
            compression="zstd",
        )


        ht.predict_parquet(
            input_path=input_file,
            output_path=prediction_file,
            model_dir=model_root,
            model_mode="global",
            target_mode=target_mode,
            prediction_floor=prediction_floor,
            compression="zstd",
        )


        pred = pd.read_parquet(
            prediction_file
        )


    keep = [
        "continent",
        "station_id",
        "subid",
        "init_time",
        "valid_time",
        "lead",
        "initial_month",
        "cv_fold",
        target,
        "Streamflow",
        "qbc_unfloored_specific_mmday",
        "prediction_floor_mmday",
        "prediction_floor_applied",
        "qbc_specific_mmday",
    ]


    if "metric_eligible" in pred.columns:
        keep.append(
            "metric_eligible"
        )


    pred = pred[
        keep
    ].copy()


    pred[
        "oof_fold"
    ] = int(
        fold
    )


    parts.append(
        pred
    )


oof = pd.concat(
    parts,
    ignore_index=True,
)


if len(oof) != len(frame):

    raise RuntimeError(
        f"OOF rows={len(oof):,}, "
        f"expected={len(frame):,}"
    )


identity = [
    "continent",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "lead",
]


if oof.duplicated(
    identity
).any():

    raise RuntimeError(
        "Duplicate OOF identities."
    )


if (
    pd.to_datetime(
        oof[
            "valid_time"
        ]
    )
    >= cutoff
).any():

    raise RuntimeError(
        "Temporal leakage after OOF generation."
    )


output_file.parent.mkdir(
    parents=True,
    exist_ok=True,
)


oof.to_parquet(
    output_file,
    index=False,
    compression="zstd",
)


print()
print(
    "OOF rows:",
    f"{len(oof):,}"
)

print(
    "OOF stations:",
    oof[
        "station_id"
    ].astype(str).nunique(),
)

print(
    "Latest valid_time:",
    oof[
        "valid_time"
    ].max(),
)

print(
    "Output:",
    output_file
)

print()
print(
    "MPEM TEMPORAL OOF COMPLETE"
)
