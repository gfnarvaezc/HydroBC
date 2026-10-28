#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


parser = argparse.ArgumentParser()

parser.add_argument(
    "--month",
    required=True,
    type=int,
)

A = parser.parse_args()

month = A.month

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

TAIL = (
    ROOT
    / "HGTE_temporal_validation_1990_2005_to_2006_2016"
)


dataset_path = (
    B1
    / "datasets"
    / f"month_{month:02d}"
)

oof_path = (
    MPEM
    / "oof"
    / f"month_{month:02d}.parquet"
)

gate_path = (
    TAIL
    / "gate"
    / "HGTE_pre2006_raw_climatology.parquet"
)

base_metadata_path = (
    B1
    / "optuna"
    / f"month_{month:02d}"
    / "full"
    / "models"
    / "global"
    / "global_mean_log_residual"
    / "global"
    / "metadata.json"
)

output_dir = (
    TAIL
    / "models"
    / f"month_{month:02d}"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)


EPS = 1.0e-6


def add_gate(
    frame,
    gate,
):

    result = frame.merge(
        gate,
        on=[
            "continent",
            "station_id",
            "subid",
            "valid_month",
        ],
        how="left",
        validate="many_to_one",
    )


    raw = result[
        "Streamflow"
    ].to_numpy(dtype=float)

    q80 = result[
        "raw_month_q80"
    ].to_numpy(dtype=float)

    q95 = result[
        "raw_month_q95"
    ].to_numpy(dtype=float)

    season = result[
        "season_score"
    ].to_numpy(dtype=float)


    denominator = (
        q95
        - q80
    )


    state = np.zeros(
        len(result),
        dtype=float,
    )


    regular = (
        np.isfinite(denominator)
        & (denominator > 1.0e-8)
        & np.isfinite(raw)
        & np.isfinite(q80)
        & np.isfinite(q95)
    )


    state[regular] = np.clip(
        (
            raw[regular]
            - q80[regular]
        )
        / denominator[regular],
        0.0,
        1.0,
    )


    degenerate = (
        ~regular
        & np.isfinite(raw)
        & np.isfinite(q80)
    )


    state[degenerate] = (
        raw[degenerate]
        > q80[degenerate]
    ).astype(float)


    season = np.where(
        np.isfinite(season),
        season,
        0.0,
    )


    result[
        "tail_season_score"
    ] = season


    result[
        "tail_state_score"
    ] = state


    result[
        "tail_gate"
    ] = np.sqrt(
        np.clip(
            season
            * state,
            0.0,
            1.0,
        )
    )


    return result


print("=" * 145)
print(
    f"HGTE TRAIN — INITIALIZATION MONTH {month:02d}"
)
print("=" * 145)

print(
    "Temporal period : valid_time < 2006"
)

print(
    "Base prediction : station-OOF Monthly-PH"
)

print(
    "Tail cases      : observed station×valid-month Q90 AND gate>0"
)

print(
    "Hyperparameters : inherited from frozen B1 Monthly-PH"
)

print()


metadata = json.loads(
    base_metadata_path.read_text()
)

base_features = list(
    metadata[
        "features"
    ]
)

params = dict(
    metadata[
        "params"
    ]
)


if "n_estimators" not in params:

    raise RuntimeError(
        "Frozen production n_estimators missing."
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


# ---------------------------------------------------------------------------
# Full pre-2006 training feature table.
# ---------------------------------------------------------------------------

frame = pd.read_parquet(
    dataset_path
)


frame[
    "valid_time"
] = pd.to_datetime(
    frame[
        "valid_time"
    ]
)


if (
    frame[
        "valid_time"
    ]
    >= pd.Timestamp(
        "2006-01-01"
    )
).any():

    raise RuntimeError(
        "Temporal leakage in HGTE training data."
    )


if "train_eligible" in frame.columns:

    if not frame[
        "train_eligible"
    ].astype(bool).all():

        raise RuntimeError(
            "Spatial outer-test row in HGTE training."
        )


if "valid_month" not in frame.columns:

    frame[
        "valid_month"
    ] = frame[
        "valid_time"
    ].dt.month.astype(int)


# ---------------------------------------------------------------------------
# Station-OOF Monthly-PH base predictions.
# ---------------------------------------------------------------------------

oof = pd.read_parquet(
    oof_path
)


keys = [
    "continent",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "lead",
]


oof[
    "valid_time"
] = pd.to_datetime(
    oof[
        "valid_time"
    ]
)


oof = oof[
    keys
    + [
        "qbc_specific_mmday",
    ]
].rename(
    columns={
        "qbc_specific_mmday":
        "base_oof_qbc"
    }
)


frame = frame.merge(
    oof,
    on=keys,
    how="inner",
    validate="one_to_one",
)


print(
    "Rows after OOF merge:",
    f"{len(frame):,}"
)


# ---------------------------------------------------------------------------
# Add observation-free gate.
# ---------------------------------------------------------------------------

gate = pd.read_parquet(
    gate_path
)


frame = add_gate(
    frame,
    gate,
)


# ---------------------------------------------------------------------------
# Training-only observed Q90 threshold.
#
# Threshold definition follows station x valid-month.
# Duplicate verifying observations are removed before quantile estimation.
# ---------------------------------------------------------------------------

target = (
    "target_qobs_specific_mmday"
)


obs_unique = (
    frame[
        [
            "continent",
            "station_id",
            "subid",
            "valid_time",
            "valid_month",
            target,
        ]
    ]
    .drop_duplicates(
        [
            "continent",
            "station_id",
            "subid",
            "valid_time",
        ]
    )
)


obs_unique = obs_unique.loc[
    np.isfinite(
        obs_unique[
            target
        ].to_numpy(
            dtype=float
        )
    )
].copy()


thresholds = (
    obs_unique
    .groupby(
        [
            "continent",
            "station_id",
            "subid",
            "valid_month",
        ],
        observed=True,
    )
    .agg(
        n_obs_q90=(
            target,
            "size",
        ),

        observed_q90=(
            target,
            lambda x: float(
                x.quantile(
                    0.90
                )
            ),
        ),
    )
    .reset_index()
)


frame = frame.merge(
    thresholds,
    on=[
        "continent",
        "station_id",
        "subid",
        "valid_month",
    ],
    how="left",
    validate="many_to_one",
)


obs = frame[
    target
].to_numpy(
    dtype=float
)

base = frame[
    "base_oof_qbc"
].to_numpy(
    dtype=float
)


high_event = (
    np.isfinite(obs)
    & np.isfinite(base)
    & np.isfinite(
        frame[
            "observed_q90"
        ].to_numpy(
            dtype=float
        )
    )
    & (
        frame[
            "n_obs_q90"
        ].fillna(0)
        .to_numpy(dtype=float)
        >= 5
    )
    & (
        obs
        >= frame[
            "observed_q90"
        ].to_numpy(
            dtype=float
        )
    )
)


active_gate = (
    frame[
        "tail_gate"
    ].to_numpy(dtype=float)
    > 0.0
)


train_mask = (
    high_event
    & active_gate
)


training = (
    frame.loc[
        train_mask
    ]
    .copy()
)


if len(training) < 1000:

    raise RuntimeError(
        f"Only {len(training):,} HGTE training rows "
        f"for month {month:02d}."
    )


training[
    "tail_log_residual"
] = (
    np.log(
        training[
            target
        ].to_numpy(dtype=float)
        + EPS
    )
    -
    np.log(
        np.maximum(
            training[
                "base_oof_qbc"
            ].to_numpy(dtype=float),
            0.0,
        )
        + EPS
    )
)


tail_features = (
    base_features
    + [
        "tail_season_score",
        "tail_state_score",
        "tail_gate",
    ]
)


missing = [
    c
    for c in tail_features
    if c not in training.columns
]


if missing:

    raise RuntimeError(
        f"Missing HGTE features: {missing}"
    )


print(
    "All pre-2006 OOF rows:",
    f"{len(frame):,}"
)

print(
    "Observed high-flow rows:",
    f"{int(high_event.sum()):,}"
)

print(
    "High-flow + active gate:",
    f"{len(training):,}"
)

print(
    "Tail training stations:",
    training[
        "station_id"
    ].astype(str).nunique(),
)

print(
    "Median gate in tail training:",
    float(
        training[
            "tail_gate"
        ].median()
    ),
)

print(
    "n_estimators:",
    params[
        "n_estimators"
    ],
)


# ---------------------------------------------------------------------------
# Frozen architecture: no Optuna, no weighting, no early stopping.
# ---------------------------------------------------------------------------

model = xgb.XGBRegressor(
    **params
)


model.fit(
    training[
        tail_features
    ],
    training[
        "tail_log_residual"
    ].to_numpy(
        dtype=float
    ),
    verbose=False,
)


model.save_model(
    output_dir
    / "model.json"
)


tail_metadata = {
    "method":
        "Hydrologically Gated Tail Expert",

    "abbreviation":
        "HGTE",

    "initial_month":
        month,

    "temporal_training":
        "valid_time < 2006-01-01",

    "base_prediction":
        "station-held-out OOF Monthly-PH",

    "high_flow_definition":
        "training-observed station x valid-month Q90",

    "gate_definition": {
        "season_score":
            "clip((rank12(raw lead-0 monthly climatological mean)-0.5)/0.5,0,1)",

        "state_score":
            "0 below pre-2006 raw Q80, 1 at/above raw Q95, linear between",

        "gate":
            "sqrt(season_score * state_score)",
    },

    "tail_target":
        "log(Qobs+1e-6)-log(Q_MonthlyPH_OOF+1e-6)",

    "inference_combination":
        "tail_log_correction = gate * tail_expert_prediction",

    "tail_features":
        tail_features,

    "base_features":
        base_features,

    "params":
        params,

    "epsilon":
        EPS,

    "n_training_rows":
        int(
            len(training)
        ),

    "n_training_stations":
        int(
            training[
                "station_id"
            ].astype(str).nunique()
        ),

    "n_high_event_rows_before_gate":
        int(
            high_event.sum()
        ),

    "median_training_gate":
        float(
            training[
                "tail_gate"
            ].median()
        ),
}


(
    output_dir
    / "metadata.json"
).write_text(
    json.dumps(
        tail_metadata,
        indent=2,
    )
)


training[
    [
        "tail_gate",
        "tail_log_residual",
    ]
].describe().to_csv(
    output_dir
    / "training_distribution.csv"
)


print()
print(
    "Model:",
    output_dir
    / "model.json"
)

print()
print(
    "HGTE TRAIN COMPLETE"
)
