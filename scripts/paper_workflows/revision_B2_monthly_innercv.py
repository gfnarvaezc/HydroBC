#!/usr/bin/env python3

"""
B2 — Clean architecture diagnostic.

Compare:
    1. one global Hydrocluster-PH model;
    2. twelve initialization-month-specific Hydrocluster-PH models.

IMPORTANT
---------
- TRAINING STATIONS ONLY.
- No outer-test station is used.
- Existing frozen hydrocluster station folds are preserved.
- Same frozen XGBoost hyperparameters and tree count for both architectures.
- Only model specialization by initialization month changes.
- Three grouped spatial OOF folds are used:
      optuna_fold = cv_fold % 3

Scientific unit:
    station × initialization month × lead, across years.
"""

from pathlib import Path
import json
import time
import yaml

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import xgboost as xgb

import hydrobc.training as ht

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


HOME = Path(__import__("os").environ["HYDROBC_HOME"])

RUN = (
    HOME
    / "hydrobc_runs"
    / "global_1990_2016_hydrocluster_ph"
)

DATASET = (
    RUN
    / "dataset"
    / "global_mean_parts"
)

MANIFEST_PATH = (
    RUN
    / "dataset"
    / "feature_manifest_global.json"
)

CONFIG_PATH = (
    RUN
    / "final_paper_freeze"
    / "configs"
    / "full_training_config.yaml"
)

TRIAL_PATH = (
    RUN
    / "final_paper_freeze"
    / "optuna"
    / "selected_trial.json"
)

OUT = (
    RUN
    / "final_paper_diagnostics"
    / "revision_20261009"
    / "B2_monthly_innercv"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

MIN_CASES = 5

N_FOLDS = 3

TARGET_MODE = "log_residual"


# =============================================================================
# Frozen feature manifest + final Optuna configuration
# =============================================================================

for required_path in [
    MANIFEST_PATH,
    CONFIG_PATH,
    TRIAL_PATH,
]:
    if not required_path.exists():
        raise FileNotFoundError(required_path)


manifest = json.loads(
    MANIFEST_PATH.read_text(
        encoding="utf-8"
    )
)

config = yaml.safe_load(
    CONFIG_PATH.read_text(
        encoding="utf-8"
    )
)

selected_trial = json.loads(
    TRIAL_PATH.read_text(
        encoding="utf-8"
    )
)


features = list(
    ht.feature_names_for_mode(
        manifest,
        "global",
    )
)

TARGET = str(
    manifest["target"]
)


xgb_cfg = config[
    "training"
][
    "xgboost"
]


params = dict(
    xgb_cfg[
        "xgboost_params"
    ]
)

params[
    "objective"
] = str(
    xgb_cfg[
        "objective"
    ]
)

params[
    "eval_metric"
] = str(
    xgb_cfg.get(
        "eval_metric",
        "rmse",
    )
)

params[
    "random_state"
] = int(
    xgb_cfg.get(
        "random_seed",
        42,
    )
)

params[
    "n_jobs"
] = 16

params[
    "device"
] = "cpu"


# Controlled architecture experiment:
# same complexity for global and month-specific models.
n_trees = int(
    params.get(
        "n_estimators",
        2000,
    )
)

params[
    "n_estimators"
] = n_trees


print(
    "Frozen Optuna trial:",
    selected_trial.get(
        "trial"
    ),
)

print(
    "Frozen parameters:",
    selected_trial.get(
        "params"
    ),
)

print(
    "=" * 120
)

print(
    "B2 — GLOBAL VS INITIALIZATION-MONTH MODELS"
)

print(
    "=" * 120
)

print(
    "Outer test used: NO"
)

print(
    "Spatial folds:",
    N_FOLDS
)

print(
    "Features:",
    len(
        features
    )
)

print(
    "Frozen trees:",
    n_trees
)

print(
    "Objective:",
    params.get(
        "objective"
    )
)

print()


# =============================================================================
# Read spatial-training rows only
# =============================================================================

required = list(
    dict.fromkeys(
        [
            *features,
            TARGET,
            "Streamflow",
            "station_id",
            "initial_month",
            "lead",
            "train_eligible",
            "cv_fold",
        ]
    )
)


dataset = ds.dataset(
    DATASET,
    format="parquet",
)


missing = [
    column
    for column in required
    if column not in dataset.schema.names
]

if missing:

    raise RuntimeError(
        f"Dataset missing columns: {missing}"
    )


print(
    "Reading frozen spatial-training rows...",
    flush=True,
)


table = dataset.to_table(
    columns=required,
    filter=(
        ds.field(
            "train_eligible"
        )
        == True
    ),
)


frame = table.to_pandas()

del table


# =============================================================================
# QC
# =============================================================================

frame[
    TARGET
] = pd.to_numeric(
    frame[
        TARGET
    ],
    errors="coerce",
)

frame[
    "Streamflow"
] = pd.to_numeric(
    frame[
        "Streamflow"
    ],
    errors="coerce",
)

frame[
    "initial_month"
] = pd.to_numeric(
    frame[
        "initial_month"
    ],
    errors="coerce",
)

frame[
    "lead"
] = pd.to_numeric(
    frame[
        "lead"
    ],
    errors="coerce",
)

frame[
    "cv_fold"
] = pd.to_numeric(
    frame[
        "cv_fold"
    ],
    errors="coerce",
)


valid = (
    np.isfinite(
        frame[
            TARGET
        ]
    )
    & np.isfinite(
        frame[
            "Streamflow"
        ]
    )
    & np.isfinite(
        frame[
            "initial_month"
        ]
    )
    & np.isfinite(
        frame[
            "lead"
        ]
    )
    & np.isfinite(
        frame[
            "cv_fold"
        ]
    )
    & (
        frame[
            "cv_fold"
        ]
        >= 0
    )
)


frame = frame.loc[
    valid
].copy()


features_used, excluded = (
    ht._remove_all_missing_features(
        frame,
        features,
    )
)


print(
    "Training rows:",
    f"{len(frame):,}"
)

print(
    "Training stations:",
    f"{frame['station_id'].nunique():,}"
)

print(
    "Features used:",
    len(
        features_used
    )
)

print(
    "Excluded all-missing:",
    excluded
)


frame[
    "_fold"
] = (
    frame[
        "cv_fold"
    ]
    .astype(
        int
    )
    % N_FOLDS
)


print()
print(
    "Rows by inner fold:"
)

print(
    frame[
        "_fold"
    ]
    .value_counts()
    .sort_index()
    .to_string()
)


X = frame[
    features_used
]

raw = frame[
    "Streamflow"
].to_numpy(
    dtype=float
)

obs = frame[
    TARGET
].to_numpy(
    dtype=float
)


oof_global = np.full(
    len(
        frame
    ),
    np.nan,
    dtype=np.float32,
)

oof_monthly = np.full(
    len(
        frame
    ),
    np.nan,
    dtype=np.float32,
)


# =============================================================================
# GLOBAL ARCHITECTURE OOF
# =============================================================================

print()
print(
    "=" * 120
)

print(
    "GLOBAL ARCHITECTURE — OOF"
)

print(
    "=" * 120
)


t0 = time.time()


for fold in range(
    N_FOLDS
):

    is_valid = (
        frame[
            "_fold"
        ].to_numpy()
        == fold
    )

    is_train = (
        ~is_valid
    )


    y_train = ht._training_label(
        frame.loc[
            is_train
        ],
        TARGET,
        TARGET_MODE,
    )


    model = xgb.XGBRegressor(
        **params
    )


    model.fit(
        X.loc[
            is_train
        ],
        y_train,
        verbose=False,
    )


    oof_global[
        is_valid
    ] = model.predict(
        X.loc[
            is_valid
        ]
    ).astype(
        np.float32
    )


    print(
        f"Global fold {fold}: "
        f"train={is_train.sum():,}; "
        f"valid={is_valid.sum():,}",
        flush=True,
    )


print(
    "Global OOF seconds:",
    round(
        time.time()
        - t0,
        1,
    )
)


# =============================================================================
# MONTH-SPECIFIC ARCHITECTURE OOF
# =============================================================================

print()
print(
    "=" * 120
)

print(
    "MONTH-SPECIFIC ARCHITECTURE — OOF"
)

print(
    "=" * 120
)


t0 = time.time()

months_array = (
    frame[
        "initial_month"
    ]
    .astype(
        int
    )
    .to_numpy()
)

fold_array = (
    frame[
        "_fold"
    ]
    .astype(
        int
    )
    .to_numpy()
)


fit_audit = []


for fold in range(
    N_FOLDS
):

    for month in range(
        1,
        13,
    ):

        is_valid = (
            (
                fold_array
                == fold
            )
            & (
                months_array
                == month
            )
        )

        is_train = (
            (
                fold_array
                != fold
            )
            & (
                months_array
                == month
            )
        )


        n_train = int(
            is_train.sum()
        )

        n_valid = int(
            is_valid.sum()
        )


        if (
            n_train
            == 0
            or n_valid
            == 0
        ):

            raise RuntimeError(
                f"Empty subset: "
                f"fold={fold}, month={month}, "
                f"train={n_train}, valid={n_valid}"
            )


        y_train = ht._training_label(
            frame.loc[
                is_train
            ],
            TARGET,
            TARGET_MODE,
        )


        model = xgb.XGBRegressor(
            **params
        )


        start = time.time()


        model.fit(
            X.loc[
                is_train
            ],
            y_train,
            verbose=False,
        )


        oof_monthly[
            is_valid
        ] = model.predict(
            X.loc[
                is_valid
            ]
        ).astype(
            np.float32
        )


        seconds = (
            time.time()
            - start
        )


        fit_audit.append(
            {
                "fold": fold,
                "initial_month": month,
                "n_train": n_train,
                "n_valid": n_valid,
                "seconds": seconds,
            }
        )


        print(
            f"Month model: fold={fold}; "
            f"month={month:02d}; "
            f"train={n_train:,}; "
            f"valid={n_valid:,}; "
            f"{seconds:.1f}s",
            flush=True,
        )


print(
    "Monthly OOF seconds:",
    round(
        time.time()
        - t0,
        1,
    )
)


pd.DataFrame(
    fit_audit
).to_csv(
    OUT
    / "B2_fit_audit.csv",
    index=False,
)


# =============================================================================
# Ensure every training row has both OOF predictions
# =============================================================================

if not np.isfinite(
    oof_global
).all():

    raise RuntimeError(
        "Global OOF contains missing predictions."
    )


if not np.isfinite(
    oof_monthly
).all():

    raise RuntimeError(
        "Monthly OOF contains missing predictions."
    )


# =============================================================================
# Convert model output back to corrected discharge
# =============================================================================

corrected_global = (
    ht._prediction_from_model_output(
        raw,
        oof_global,
        TARGET_MODE,
    )
)

corrected_monthly = (
    ht._prediction_from_model_output(
        raw,
        oof_monthly,
        TARGET_MODE,
    )
)


# Match operational zero floor.
corrected_global = np.maximum(
    corrected_global,
    0.0,
)

corrected_monthly = np.maximum(
    corrected_monthly,
    0.0,
)


# =============================================================================
# Group metrics
# =============================================================================

def deterministic_metrics(
    y,
    f,
):

    y = np.asarray(
        y,
        dtype=float,
    )

    f = np.asarray(
        f,
        dtype=float,
    )

    mask = (
        np.isfinite(
            y
        )
        & np.isfinite(
            f
        )
    )

    y = y[
        mask
    ]

    f = f[
        mask
    ]


    if len(
        y
    ) < MIN_CASES:

        return None


    mean_y = np.mean(
        y
    )

    mean_f = np.mean(
        f
    )

    sd_y = np.std(
        y,
        ddof=1,
    )

    sd_f = np.std(
        f,
        ddof=1,
    )


    if (
        sd_y
        > 0
        and sd_f
        > 0
    ):

        r = float(
            np.corrcoef(
                y,
                f,
            )[0, 1]
        )

    else:

        r = np.nan


    alpha = (
        float(
            sd_f
            / sd_y
        )
        if sd_y
        > 0
        else np.nan
    )


    beta = (
        float(
            mean_f
            / mean_y
        )
        if abs(
            mean_y
        )
        > 1.0e-12
        else np.nan
    )


    if np.all(
        np.isfinite(
            [
                r,
                alpha,
                beta,
            ]
        )
    ):

        kge = float(
            1.0
            - np.sqrt(
                (r - 1.0) ** 2
                + (alpha - 1.0) ** 2
                + (beta - 1.0) ** 2
            )
        )

    else:

        kge = np.nan


    rmse = float(
        np.sqrt(
            np.mean(
                (
                    f
                    - y
                ) ** 2
            )
        )
    )


    mae = float(
        np.mean(
            np.abs(
                f
                - y
            )
        )
    )


    return {
        "KGE": kge,
        "r": r,
        "alpha": alpha,
        "beta": beta,
        "RMSE": rmse,
        "MAE": mae,
    }


metric_frame = frame[
    [
        "station_id",
        "initial_month",
        "lead",
    ]
].copy()


metric_frame[
    "obs"
] = obs

metric_frame[
    "raw"
] = raw

metric_frame[
    "global"
] = corrected_global

metric_frame[
    "monthly"
] = corrected_monthly


rows = []


for keys, group in metric_frame.groupby(
    [
        "station_id",
        "initial_month",
        "lead",
    ],
    observed=True,
    sort=False,
):

    if len(
        group
    ) < MIN_CASES:

        continue


    station_id, initial_month, lead = keys


    results = {}


    for source in [
        "raw",
        "global",
        "monthly",
    ]:

        result = deterministic_metrics(
            group[
                "obs"
            ],
            group[
                source
            ],
        )


        if result is None:

            break


        results[
            source
        ] = result


    if len(
        results
    ) != 3:

        continue


    row = {
        "station_id": station_id,
        "initial_month": int(
            initial_month
        ),
        "lead": int(
            lead
        ),
        "n_cases": int(
            len(
                group
            )
        ),
    }


    for source, result in results.items():

        for metric, value in result.items():

            row[
                f"{metric}_{source}"
            ] = value


    row[
        "delta_KGE_monthly_vs_global"
    ] = (
        row[
            "KGE_monthly"
        ]
        - row[
            "KGE_global"
        ]
    )


    row[
        "delta_r_monthly_vs_global"
    ] = (
        row[
            "r_monthly"
        ]
        - row[
            "r_global"
        ]
    )


    row[
        "delta_RMSE_monthly_vs_global"
    ] = (
        row[
            "RMSE_monthly"
        ]
        - row[
            "RMSE_global"
        ]
    )


    row[
        "delta_MAE_monthly_vs_global"
    ] = (
        row[
            "MAE_monthly"
        ]
        - row[
            "MAE_global"
        ]
    )


    row[
        "delta_alpha_closeness"
    ] = (
        abs(
            row[
                "alpha_global"
            ]
            - 1.0
        )
        - abs(
            row[
                "alpha_monthly"
            ]
            - 1.0
        )
    )


    row[
        "delta_beta_closeness"
    ] = (
        abs(
            row[
                "beta_global"
            ]
            - 1.0
        )
        - abs(
            row[
                "beta_monthly"
            ]
            - 1.0
        )
    )


    rows.append(
        row
    )


groups = pd.DataFrame(
    rows
)


if groups.empty:

    raise RuntimeError(
        "No eligible B2 groups."
    )


groups.to_parquet(
    OUT
    / "B2_innercv_station_init_lead.parquet",
    index=False,
)

groups.to_csv(
    OUT
    / "B2_innercv_station_init_lead.csv",
    index=False,
)


# =============================================================================
# Summaries
# =============================================================================

summary_lead = (
    groups.groupby(
        "lead",
        observed=True,
    )
    .agg(
        n_groups=(
            "station_id",
            "size",
        ),

        median_KGE_global=(
            "KGE_global",
            "median",
        ),
        median_KGE_monthly=(
            "KGE_monthly",
            "median",
        ),

        median_r_global=(
            "r_global",
            "median",
        ),
        median_r_monthly=(
            "r_monthly",
            "median",
        ),

        median_alpha_global=(
            "alpha_global",
            "median",
        ),
        median_alpha_monthly=(
            "alpha_monthly",
            "median",
        ),

        median_beta_global=(
            "beta_global",
            "median",
        ),
        median_beta_monthly=(
            "beta_monthly",
            "median",
        ),

        median_RMSE_global=(
            "RMSE_global",
            "median",
        ),
        median_RMSE_monthly=(
            "RMSE_monthly",
            "median",
        ),

        median_delta_KGE=(
            "delta_KGE_monthly_vs_global",
            "median",
        ),
        median_delta_r=(
            "delta_r_monthly_vs_global",
            "median",
        ),
        median_delta_RMSE=(
            "delta_RMSE_monthly_vs_global",
            "median",
        ),

        median_delta_alpha_closeness=(
            "delta_alpha_closeness",
            "median",
        ),

        fraction_monthly_better_KGE=(
            "delta_KGE_monthly_vs_global",
            lambda x: float(
                np.mean(
                    x
                    > 0
                )
            ),
        ),

        fraction_monthly_better_r=(
            "delta_r_monthly_vs_global",
            lambda x: float(
                np.mean(
                    x
                    > 0
                )
            ),
        ),

        fraction_monthly_better_RMSE=(
            "delta_RMSE_monthly_vs_global",
            lambda x: float(
                np.mean(
                    x
                    < 0
                )
            ),
        ),
    )
    .reset_index()
)


summary_month_lead = (
    groups.groupby(
        [
            "initial_month",
            "lead",
        ],
        observed=True,
    )
    .agg(
        n_groups=(
            "station_id",
            "size",
        ),

        median_delta_KGE=(
            "delta_KGE_monthly_vs_global",
            "median",
        ),

        median_delta_r=(
            "delta_r_monthly_vs_global",
            "median",
        ),

        median_delta_RMSE=(
            "delta_RMSE_monthly_vs_global",
            "median",
        ),

        median_delta_alpha_closeness=(
            "delta_alpha_closeness",
            "median",
        ),
    )
    .reset_index()
)


summary_lead.to_csv(
    OUT
    / "B2_summary_by_lead.csv",
    index=False,
)

summary_month_lead.to_csv(
    OUT
    / "B2_summary_by_initial_month_lead.csv",
    index=False,
)


print()
print(
    "=" * 135
)

print(
    "B2 RESULT BY LEAD"
)

print(
    "=" * 135
)

print(
    summary_lead.round(
        5
    ).to_string(
        index=False
    )
)


# =============================================================================
# Heatmaps
# =============================================================================

metrics = [
    (
        "median_delta_r",
        r"$\Delta r$ (monthly - global)",
    ),
    (
        "median_delta_KGE",
        r"$\Delta$KGE (monthly - global)",
    ),
    (
        "median_delta_RMSE",
        r"$\Delta$RMSE (monthly - global)",
    ),
    (
        "median_delta_alpha_closeness",
        r"Gain in $|\alpha-1|$ closeness",
    ),
]


fig, axes = plt.subplots(
    2,
    2,
    figsize=(
        12.0,
        9.0,
    ),
)


month_labels = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]


for ax, (
    metric,
    title,
) in zip(
    axes.flat,
    metrics,
):

    matrix = (
        summary_month_lead
        .pivot(
            index="initial_month",
            columns="lead",
            values=metric,
        )
        .reindex(
            index=range(
                1,
                13
            ),
            columns=range(
                7
            ),
        )
    )


    arr = matrix.to_numpy()

    vmax = float(
        np.nanmax(
            np.abs(
                arr
            )
        )
    )

    vmax = max(
        vmax,
        1.0e-8,
    )


    norm = TwoSlopeNorm(
        vmin=-vmax,
        vcenter=0.0,
        vmax=vmax,
    )


    image = ax.imshow(
        arr,
        aspect="auto",
        cmap="RdBu_r",
        norm=norm,
    )


    ax.set_title(
        title
    )

    ax.set_xlabel(
        "Lead month"
    )

    ax.set_ylabel(
        "Initialization month"
    )

    ax.set_xticks(
        np.arange(
            7
        )
    )

    ax.set_xticklabels(
        range(
            7
        )
    )

    ax.set_yticks(
        np.arange(
            12
        )
    )

    ax.set_yticklabels(
        month_labels
    )


    fig.colorbar(
        image,
        ax=ax,
        fraction=0.045,
        pad=0.03,
    )


fig.tight_layout()


fig.savefig(
    OUT
    / "B2_monthly_vs_global_innercv_heatmaps.png",
    dpi=500,
    bbox_inches="tight",
)

fig.savefig(
    OUT
    / "B2_monthly_vs_global_innercv_heatmaps.pdf",
    bbox_inches="tight",
)

plt.close(
    fig
)


print()
print(
    "B2 COMPLETE"
)

print(
    "Output:",
    OUT
)
