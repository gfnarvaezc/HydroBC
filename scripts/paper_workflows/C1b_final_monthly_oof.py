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


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--month", type=int, required=True)
    return p.parse_args()


A = args()
month = A.month

if not 1 <= month <= 12:
    raise ValueError(month)


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

FREEZE = (
    Path(__import__("os").environ["HYDROBC_HOME"])
    / "hydrobc_runs"
    / "global_1990_2016_hydrocluster_ph"
    / "final_monthly_freeze_20261013"
)

C1B = ROOT / "C1b_final_monthly_spread_calibration"

dataset = ROOT / "datasets" / f"month_{month:02d}"

metadata_file = (
    FREEZE
    / "models"
    / f"month_{month:02d}"
    / "metadata.json"
)

config_file = (
    FREEZE
    / "configs"
    / f"month_{month:02d}"
    / "full_training_config.yaml"
)

out = C1B / "oof" / f"month_{month:02d}.parquet"


metadata = json.loads(
    metadata_file.read_text()
)

cfg = yaml.safe_load(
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

params["n_jobs"] = int(
    os.environ.get(
        "SLURM_CPUS_PER_TASK",
        16,
    )
)


prediction_floor = (
    cfg
    .get("training", {})
    .get("xgboost", {})
    .get(
        "prediction_floor",
        {"strategy": "zero"},
    )
)


print("=" * 140)
print(f"C1b FINAL OOF — MONTH {month:02d}")
print("=" * 140)
print("Dataset:", dataset)
print("Features:", len(features))
print("Frozen n_estimators:", params.get("n_estimators"))
print("Objective:", params.get("objective"))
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


if "train_eligible" in frame.columns:

    if not frame[
        "train_eligible"
    ].astype(bool).all():

        raise RuntimeError(
            "Outer-test rows found in monthly training dataset."
        )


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
        frame["cv_fold"]
        .to_numpy(dtype=int)
        >= 0
    )
)


frame = (
    frame.loc[valid]
    .reset_index(drop=True)
)


folds = sorted(
    frame["cv_fold"]
    .astype(int)
    .unique()
)


if folds != [0, 1, 2, 3, 4]:
    raise RuntimeError(
        f"Expected folds [0,1,2,3,4], found {folds}"
    )


parts = []


for fold in folds:

    is_valid = (
        frame["cv_fold"]
        .astype(int)
        .eq(fold)
    )

    train = frame.loc[
        ~is_valid
    ].copy()

    valid_frame = frame.loc[
        is_valid
    ].copy()


    print(
        f"Fold {fold}: "
        f"train={len(train):,}; "
        f"valid={len(valid_frame):,}",
        flush=True,
    )


    model = xgb.XGBRegressor(
        **params
    )

    y_train = ht._training_label(
        train,
        target,
        target_mode,
    )


    model.fit(
        train[features],
        y_train,
        verbose=False,
    )


    with tempfile.TemporaryDirectory(
        prefix=f"c1b_m{month:02d}_f{fold}_",
        dir=str(C1B),
    ) as tmp:

        tmp = Path(tmp)

        model_root = (
            tmp
            / "model"
        )

        bundle = (
            model_root
            / "global"
        )

        bundle.mkdir(
            parents=True
        )


        model.save_model(
            bundle
            / "model.json"
        )


        # Prediction uses HydroBC's own reconstruction/floor code.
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
            tmp
            / "validation.parquet"
        )

        pred_file = (
            tmp
            / "prediction.parquet"
        )


        valid_frame.to_parquet(
            input_file,
            index=False,
            compression="zstd",
        )


        ht.predict_parquet(
            input_path=input_file,
            output_path=pred_file,
            model_dir=model_root,
            model_mode="global",
            target_mode=target_mode,
            prediction_floor=prediction_floor,
            compression="zstd",
        )


        pred = pd.read_parquet(
            pred_file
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
    ] = fold


    parts.append(
        pred
    )


oof = pd.concat(
    parts,
    ignore_index=True,
)


if len(oof) != len(frame):
    raise RuntimeError(
        f"OOF rows {len(oof):,} != training rows {len(frame):,}"
    )


keys = [
    "continent",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "lead",
]


if oof.duplicated(
    keys
).any():

    raise RuntimeError(
        "Duplicate OOF forecast identities."
    )


oof.to_parquet(
    out,
    index=False,
    compression="zstd",
)


print()
print("OOF rows:", f"{len(oof):,}")
print("Output:", out)
print()
print("C1b MONTH OOF COMPLETE")
