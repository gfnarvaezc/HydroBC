#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


HOME = Path(__import__("os").environ["HYDROBC_HOME"])

ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

RUN = (
    HOME
    / "hydrobc_runs"
    / "global_1990_2016_hydrocluster_ph"
)

MONTHLY_DIR = (
    ROOT
    / "final_outer_test"
    / "evaluation"
)

GLOBAL_DIR = (
    RUN
    / "optuna"
    / "full"
    / "evaluation"
)

OUT = (
    ROOT
    / "final_outer_test"
    / "summary"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


def read_metrics(
    directory,
    pattern,
    system,
):

    files = sorted(
        directory.glob(
            pattern
        )
    )


    if len(
        files
    ) != 7:

        print(
            "Files found:",
            *files,
            sep="\n"
        )

        raise RuntimeError(
            f"{system}: expected 7 metric files, "
            f"found {len(files)}"
        )


    frames = []


    for path in files:

        df = pd.read_parquet(
            path
        )

        df[
            "source_file"
        ] = str(
            path
        )

        frames.append(
            df
        )


    out = pd.concat(
        frames,
        ignore_index=True,
    )

    out[
        "system"
    ] = system

    return out


monthly = read_metrics(
    MONTHLY_DIR,
    "forecast_metrics_*by_initial_month_mean_log_residual_ensemble_mean_shift.parquet",
    "Monthly-PH",
)


global_ph = read_metrics(
    GLOBAL_DIR,
    "forecast_metrics_*global_mean_log_residual_ensemble_mean_shift.parquet",
    "Global-PH",
)


print("=" * 150)
print("FINAL OUTER-TEST COMPARISON")
print("=" * 150)

print(
    "Monthly metric rows:",
    f"{len(monthly):,}"
)

print(
    "Global metric rows :",
    f"{len(global_ph):,}"
)


# ============================================================================
# Exact raw-product invariance check
# ============================================================================

key_candidates = [
    "continent",
    "station_id",
    "subid",
    "initial_month",
    "lead",
    "family",
    "product",
    "resolution",
    "metric",
]


keys = [
    c
    for c in key_candidates
    if (
        c in monthly.columns
        and c in global_ph.columns
    )
]


raw_m = monthly.loc[
    monthly[
        "product"
    ]
    == "raw",
    keys
    + [
        "value"
    ],
].copy()


raw_g = global_ph.loc[
    global_ph[
        "product"
    ]
    == "raw",
    keys
    + [
        "value"
    ],
].copy()


raw_check = raw_m.merge(
    raw_g,
    on=keys,
    how="outer",
    suffixes=(
        "_monthlyrun",
        "_globalrun",
    ),
    indicator=True,
)


raw_check[
    "abs_difference"
] = np.abs(
    raw_check[
        "value_monthlyrun"
    ]
    - raw_check[
        "value_globalrun"
    ]
)


max_raw_diff = float(
    raw_check[
        "abs_difference"
    ].max(
        skipna=True
    )
)


print()
print(
    "Raw metric rows merge status:"
)

print(
    raw_check[
        "_merge"
    ]
    .value_counts()
    .to_string()
)

print(
    "Maximum finite raw metric difference:",
    max_raw_diff
)


raw_check.to_csv(
    OUT
    / "outer_test_raw_invariance_check.csv",
    index=False,
)


# ============================================================================
# Compare corrected Global-PH vs corrected Monthly-PH group by group.
# ============================================================================

corr_keys = [
    c
    for c in [
        "continent",
        "station_id",
        "subid",
        "initial_month",
        "lead",
        "family",
        "resolution",
        "metric",
    ]
    if (
        c in monthly.columns
        and c in global_ph.columns
    )
]


m = monthly.loc[
    monthly[
        "product"
    ]
    == "corrected",
    corr_keys
    + [
        "value"
    ],
].copy()


g = global_ph.loc[
    global_ph[
        "product"
    ]
    == "corrected",
    corr_keys
    + [
        "value"
    ],
].copy()


compare = m.merge(
    g,
    on=corr_keys,
    how="inner",
    suffixes=(
        "_monthly",
        "_global",
    ),
)


compare[
    "delta_monthly_minus_global"
] = (
    compare[
        "value_monthly"
    ]
    - compare[
        "value_global"
    ]
)


compare.to_parquet(
    OUT
    / "outer_test_monthly_vs_global_all_metrics.parquet",
    index=False,
)


# ============================================================================
# Metric-specific direction-of-improvement score.
#
# Positive gain always means MONTHLY is better.
# ============================================================================

HIGHER_IS_BETTER = {
    "KGE",
    "KGE2012",
    "NSE",
    "correlation",
    "CRPSS_raw",
    "CRPSS_climatology",
    "BSS_raw_low",
    "BSS_raw_high",
    "BSS_climatology_low",
    "BSS_climatology_high",
}

LOWER_IS_BETTER = {
    "RMSE",
    "MAE",
    "NRMSE_std",
    "CRPS",
    "fair_CRPS",
    "Brier_low",
    "Brier_high",
}

CLOSENESS_TARGET = {
    "variability_ratio": 1.0,
    "bias_ratio": 1.0,
    "spread_skill_ratio": 1.0,
    "coverage_50": 0.50,
    "coverage_80": 0.80,
    "coverage_90": 0.90,
}


def improvement_gain(
    row,
):

    metric = row[
        "metric"
    ]

    monthly_value = row[
        "value_monthly"
    ]

    global_value = row[
        "value_global"
    ]


    if (
        not np.isfinite(
            monthly_value
        )
        or not np.isfinite(
            global_value
        )
    ):

        return np.nan


    if metric in HIGHER_IS_BETTER:

        return (
            monthly_value
            - global_value
        )


    if metric in LOWER_IS_BETTER:

        return (
            global_value
            - monthly_value
        )


    if metric in CLOSENESS_TARGET:

        target = CLOSENESS_TARGET[
            metric
        ]

        return (
            abs(
                global_value
                - target
            )
            - abs(
                monthly_value
                - target
            )
        )


    return np.nan


compare[
    "monthly_improvement_gain"
] = compare.apply(
    improvement_gain,
    axis=1,
)


gain_summary = (
    compare.loc[
        np.isfinite(
            compare[
                "monthly_improvement_gain"
            ]
        )
    ]
    .groupby(
        [
            "metric",
            "lead",
        ],
        observed=True,
    )
    .agg(
        n_groups=(
            "monthly_improvement_gain",
            "size",
        ),

        median_global=(
            "value_global",
            "median",
        ),

        median_monthly=(
            "value_monthly",
            "median",
        ),

        median_gain=(
            "monthly_improvement_gain",
            "median",
        ),

        fraction_monthly_better=(
            "monthly_improvement_gain",
            lambda x: float(
                np.mean(
                    x > 0
                )
            ),
        ),
    )
    .reset_index()
)


gain_summary.to_csv(
    OUT
    / "outer_test_monthly_vs_global_by_metric_lead.csv",
    index=False,
)


# ============================================================================
# Primary compact table:
# Raw / Global-PH / Monthly-PH medians by lead.
# ============================================================================

PRIMARY_METRICS = [
    "KGE",
    "correlation",
    "variability_ratio",
    "bias_ratio",
    "RMSE",
    "MAE",
    "CRPS",
    "CRPSS_raw",
    "Brier_low",
    "Brier_high",
    "spread_skill_ratio",
    "coverage_80",
]


rows = []


for metric_name in PRIMARY_METRICS:

    for lead in range(
        7
    ):

        base = {
            "metric": metric_name,
            "lead": lead,
        }


        # raw
        raw_values = global_ph.loc[
            (
                global_ph[
                    "metric"
                ]
                == metric_name
            )
            & (
                global_ph[
                    "lead"
                ]
                == lead
            )
            & (
                global_ph[
                    "product"
                ]
                == "raw"
            ),
            "value",
        ]


        # global corrected
        global_values = global_ph.loc[
            (
                global_ph[
                    "metric"
                ]
                == metric_name
            )
            & (
                global_ph[
                    "lead"
                ]
                == lead
            )
            & (
                global_ph[
                    "product"
                ]
                == "corrected"
            ),
            "value",
        ]


        # monthly corrected
        monthly_values = monthly.loc[
            (
                monthly[
                    "metric"
                ]
                == metric_name
            )
            & (
                monthly[
                    "lead"
                ]
                == lead
            )
            & (
                monthly[
                    "product"
                ]
                == "corrected"
            ),
            "value",
        ]


        if (
            len(
                raw_values
            )
            + len(
                global_values
            )
            + len(
                monthly_values
            )
            == 0
        ):

            continue


        base[
            "n_raw"
        ] = int(
            raw_values.notna().sum()
        )

        base[
            "n_global"
        ] = int(
            global_values.notna().sum()
        )

        base[
            "n_monthly"
        ] = int(
            monthly_values.notna().sum()
        )

        base[
            "median_raw"
        ] = float(
            raw_values.median()
        ) if len(
            raw_values
        ) else np.nan

        base[
            "median_global_PH"
        ] = float(
            global_values.median()
        ) if len(
            global_values
        ) else np.nan

        base[
            "median_monthly_PH"
        ] = float(
            monthly_values.median()
        ) if len(
            monthly_values
        ) else np.nan


        rows.append(
            base
        )


primary = pd.DataFrame(
    rows
)


primary.to_csv(
    OUT
    / "outer_test_primary_raw_global_monthly_by_lead.csv",
    index=False,
)


print()
print("=" * 160)
print("PRIMARY OUTER-TEST RESULT")
print("=" * 160)

print(
    primary.round(
        5
    ).to_string(
        index=False
    )
)


print()
print("=" * 160)
print("MONTHLY-PH VS GLOBAL-PH — GROUPWISE GAINS")
print("Positive median_gain = Monthly-PH better")
print("=" * 160)


show_metrics = [
    "KGE",
    "correlation",
    "variability_ratio",
    "bias_ratio",
    "RMSE",
    "CRPS",
    "Brier_low",
    "Brier_high",
    "spread_skill_ratio",
    "coverage_80",
]


show = gain_summary.loc[
    gain_summary[
        "metric"
    ].isin(
        show_metrics
    )
]


print(
    show.round(
        5
    ).to_string(
        index=False
    )
)


print()
print("=" * 160)
print("OUTPUT")
print("=" * 160)

print(
    OUT
)

print()
print(
    "FINAL OUTER-TEST SUMMARY COMPLETE"
)
