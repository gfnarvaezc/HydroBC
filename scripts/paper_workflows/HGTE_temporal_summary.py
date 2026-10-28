#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd

from hydrobc.evaluation import forecast_metric_table


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

B1 = (
    ROOT
    / "B1_final_monthly_strict_1990_2005_to_2006_2016"
)

TAIL = (
    ROOT
    / "HGTE_temporal_validation_1990_2005_to_2006_2016"
)

CURRENT_DIR = (
    B1
    / "evaluation"
)

TAIL_DIR = (
    TAIL
    / "evaluation"
)

OUT = (
    TAIL
    / "summary"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


CUTOFF = pd.Timestamp(
    "2006-01-01"
)


continents = [
    "africa",
    "asia",
    "europe",
    "ice-greenland",
    "n-america",
    "oceania",
    "s-america",
]


keys = [
    "continent",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "initial_month",
    "valid_month",
    "lead",
]


current_parts = []
tail_parts = []
support_rows = []


for continent in continents:

    filename = (
        f"forecast_verification_cases_{continent}_"
        "by_initial_month_mean_log_residual_"
        "ensemble_mean_shift.parquet"
    )


    current_file = (
        CURRENT_DIR
        / filename
    )

    tail_file = (
        TAIL_DIR
        / filename
    )


    if not current_file.exists():
        raise FileNotFoundError(current_file)

    if not tail_file.exists():
        raise FileNotFoundError(tail_file)


    current = pd.read_parquet(
        current_file
    )

    tail = pd.read_parquet(
        tail_file
    )


    current[
        "valid_time"
    ] = pd.to_datetime(
        current[
            "valid_time"
        ]
    )

    tail[
        "valid_time"
    ] = pd.to_datetime(
        tail[
            "valid_time"
        ]
    )


    current = current.loc[
        current[
            "valid_time"
        ]
        >= CUTOFF
    ].copy()


    tail = tail.loc[
        tail[
            "valid_time"
        ]
        >= CUTOFF
    ].copy()


    common = (
        current[
            keys
        ]
        .drop_duplicates()
        .merge(
            tail[
                keys
            ].drop_duplicates(),
            on=keys,
            how="inner",
        )
    )


    current = (
        current
        .merge(
            common,
            on=keys,
            how="inner",
        )
        .sort_values(
            keys
        )
        .reset_index(
            drop=True
        )
    )


    tail = (
        tail
        .merge(
            common,
            on=keys,
            how="inner",
        )
        .sort_values(
            keys
        )
        .reset_index(
            drop=True
        )
    )


    if len(current) != len(tail):

        raise RuntimeError(
            f"{continent}: mismatched case support."
        )


    raw_diff = float(
        np.nanmax(
            np.abs(
                current[
                    "raw_mean"
                ].to_numpy(dtype=float)
                -
                tail[
                    "raw_mean"
                ].to_numpy(dtype=float)
            )
        )
    )


    support_rows.append(
        {
            "continent":
                continent,

            "common_cases_2006plus":
                len(common),

            "stations":
                common[
                    "station_id"
                ].astype(str).nunique(),

            "max_raw_difference":
                raw_diff,
        }
    )


    current_parts.append(
        current
    )

    tail_parts.append(
        tail
    )


current_cases = pd.concat(
    current_parts,
    ignore_index=True,
)

tail_cases = pd.concat(
    tail_parts,
    ignore_index=True,
)


support = pd.DataFrame(
    support_rows
)


# ---------------------------------------------------------------------------
# Standard grouped verification.
# ---------------------------------------------------------------------------

current_metrics = forecast_metric_table(
    current_cases,
    minimum_cases=5,
)

tail_metrics = forecast_metric_table(
    tail_cases,
    minimum_cases=5,
)


# ---------------------------------------------------------------------------
# HIGH-FLOW RMSE
#
# Uses evaluator's independently constructed obs_high_event flag.
#
# Unit:
# station x initialization month x lead across years.
#
# Require >=2 high-flow verifying cases.
# ---------------------------------------------------------------------------

pair = (
    current_cases[
        keys
        + [
            "qobs_specific_mmday",
            "corrected_mean",
            "obs_high_event",
        ]
    ]
    .merge(
        tail_cases[
            keys
            + [
                "corrected_mean",
            ]
        ],
        on=keys,
        how="inner",
        suffixes=(
            "_current",
            "_tail",
        ),
        validate="one_to_one",
    )
)


high = pair.loc[
    pair[
        "obs_high_event"
    ].astype(bool)
].copy()


high[
    "sqerr_current"
] = (
    high[
        "corrected_mean_current"
    ]
    - high[
        "qobs_specific_mmday"
    ]
) ** 2


high[
    "sqerr_tail"
] = (
    high[
        "corrected_mean_tail"
    ]
    - high[
        "qobs_specific_mmday"
    ]
) ** 2


group_keys = [
    "continent",
    "station_id",
    "initial_month",
    "lead",
]


high_group = (
    high
    .groupby(
        group_keys,
        observed=True,
    )
    .agg(
        n_high=(
            "sqerr_current",
            "size",
        ),

        mse_current=(
            "sqerr_current",
            "mean",
        ),

        mse_tail=(
            "sqerr_tail",
            "mean",
        ),
    )
    .reset_index()
)


high_group = high_group.loc[
    high_group[
        "n_high"
    ] >= 2
].copy()


high_group[
    "high_RMSE_current"
] = np.sqrt(
    high_group[
        "mse_current"
    ]
)


high_group[
    "high_RMSE_tail"
] = np.sqrt(
    high_group[
        "mse_tail"
    ]
)


high_group[
    "tail_improves_high_RMSE"
] = (
    high_group[
        "high_RMSE_tail"
    ]
    <
    high_group[
        "high_RMSE_current"
    ]
)


high_summary = (
    high_group
    .groupby(
        "lead",
        observed=True,
    )
    .agg(
        n_groups=(
            "high_RMSE_current",
            "size",
        ),

        median_high_RMSE_current=(
            "high_RMSE_current",
            "median",
        ),

        median_high_RMSE_tail=(
            "high_RMSE_tail",
            "median",
        ),

        fraction_groups_high_RMSE_improved=(
            "tail_improves_high_RMSE",
            "mean",
        ),
    )
    .reset_index()
)


high_summary[
    "relative_high_RMSE_change"
] = (
    high_summary[
        "median_high_RMSE_tail"
    ]
    /
    high_summary[
        "median_high_RMSE_current"
    ]
    - 1.0
)


# ---------------------------------------------------------------------------
# Standard metric comparison.
# ---------------------------------------------------------------------------

metrics = [
    "KGE",
    "RMSE",
    "MAE",
    "CRPS",
    "CRPSS_raw",
    "Brier_low",
    "Brier_high",
    "spread_skill_ratio",
    "coverage_80",
    "coverage_90",
]


rows = []


for metric in metrics:

    for lead in range(7):

        def values(
            table,
        ):

            mask = (
                table[
                    "metric"
                ].eq(metric)
                &
                table[
                    "lead"
                ].eq(lead)
                &
                table[
                    "product"
                ].eq(
                    "corrected"
                )
            )

            return table.loc[
                mask,
                "value",
            ].dropna()


        a = values(
            current_metrics
        )

        b = values(
            tail_metrics
        )


        if not len(a) and not len(b):
            continue


        current_median = (
            a.median()
            if len(a)
            else np.nan
        )

        tail_median = (
            b.median()
            if len(b)
            else np.nan
        )


        rows.append(
            {
                "metric":
                    metric,

                "lead":
                    lead,

                "n_current":
                    len(a),

                "n_tail":
                    len(b),

                "median_current":
                    current_median,

                "median_tail":
                    tail_median,

                "difference":
                    tail_median
                    - current_median,

                "relative_change":
                    (
                        tail_median
                        / current_median
                        - 1.0
                    )
                    if np.isfinite(
                        current_median
                    )
                    and current_median != 0
                    else np.nan,
            }
        )


comparison = pd.DataFrame(
    rows
)


def get_metric(
    name,
):

    return (
        comparison.loc[
            comparison[
                "metric"
            ].eq(name)
        ]
        .set_index(
            "lead"
        )
        .sort_index()
    )


rmse = get_metric(
    "RMSE"
)

crps = get_metric(
    "CRPS"
)

brier_low = get_metric(
    "Brier_low"
)

brier_high = get_metric(
    "Brier_high"
)

crpss = get_metric(
    "CRPSS_raw"
)


# ---------------------------------------------------------------------------
# PRE-DECLARED ACCEPTANCE RULE
# ---------------------------------------------------------------------------

high_rmse_improved = (
    high_summary[
        "median_high_RMSE_tail"
    ]
    <
    high_summary[
        "median_high_RMSE_current"
    ]
)


rule_high_rmse = bool(
    high_rmse_improved.sum()
    >= 5
)


high_brier_improved_or_equal = (
    brier_high[
        "median_tail"
    ]
    <= (
        brier_high[
            "median_current"
        ]
        + 1.0e-12
    )
)


rule_high_brier = bool(
    high_brier_improved_or_equal.sum()
    >= 5
)


rule_overall_rmse = bool(
    (
        rmse[
            "relative_change"
        ]
        <= 0.01
    ).all()
)


rule_crps = bool(
    (
        crps[
            "relative_change"
        ]
        <= 0.01
    ).all()
)


rule_low_brier = bool(
    (
        brier_low[
            "relative_change"
        ]
        <= 0.02
    ).all()
)


rule_crpss = bool(
    (
        crpss[
            "median_tail"
        ]
        > 0
    ).all()
)


accepted = all(
    [
        rule_high_rmse,
        rule_high_brier,
        rule_overall_rmse,
        rule_crps,
        rule_low_brier,
        rule_crpss,
    ]
)


decision = (
    "HGTE ACCEPTED AS HIGH-FLOW CORRECTION MODULE"
    if accepted
    else
    "HGTE REJECTED — RETAIN MONTHLY-PH WITHOUT TAIL EXPERT"
)


decision_table = pd.DataFrame(
    [
        {
            "high_RMSE_improves_at_least_5of7":
                rule_high_rmse,

            "Brier_high_improves_or_ties_at_least_5of7":
                rule_high_brier,

            "overall_RMSE_degradation_le_1pct_all_leads":
                rule_overall_rmse,

            "CRPS_degradation_le_1pct_all_leads":
                rule_crps,

            "Brier_low_degradation_le_2pct_all_leads":
                rule_low_brier,

            "CRPSS_vs_raw_positive_all_leads":
                rule_crpss,

            "accepted":
                accepted,

            "decision":
                decision,
        }
    ]
)


# ---------------------------------------------------------------------------
# Gate activation summary from mean lookup.
# ---------------------------------------------------------------------------

gate_rows = []


for continent in continents:

    file = (
        TAIL
        / "predictions"
        / f"HGTE_mean_lookup_{continent}.parquet"
    )


    if not file.exists():
        continue


    g = pd.read_parquet(
        file,
        columns=[
            "valid_time",
            "tail_gate",
            "tail_delta_mmday",
        ],
    )


    g[
        "valid_time"
    ] = pd.to_datetime(
        g[
            "valid_time"
        ]
    )


    g = g.loc[
        g[
            "valid_time"
        ]
        >= CUTOFF
    ]


    gate_rows.append(
        {
            "continent":
                continent,

            "n_cases":
                len(g),

            "fraction_gate_positive":
                float(
                    np.mean(
                        g[
                            "tail_gate"
                        ].to_numpy(dtype=float)
                        > 0
                    )
                ),

            "fraction_gate_ge_0p5":
                float(
                    np.mean(
                        g[
                            "tail_gate"
                        ].to_numpy(dtype=float)
                        >= 0.5
                    )
                ),

            "mean_gate":
                float(
                    g[
                        "tail_gate"
                    ].mean()
                ),

            "median_abs_tail_delta":
                float(
                    np.median(
                        np.abs(
                            g[
                                "tail_delta_mmday"
                            ].to_numpy(dtype=float)
                        )
                    )
                ),
        }
    )


gate_summary = pd.DataFrame(
    gate_rows
)


# ---------------------------------------------------------------------------
# Save.
# ---------------------------------------------------------------------------

support.to_csv(
    OUT
    / "HGTE_temporal_case_support.csv",
    index=False,
)


current_metrics.to_parquet(
    OUT
    / "HGTE_current_metrics_2006plus.parquet",
    index=False,
)


tail_metrics.to_parquet(
    OUT
    / "HGTE_tail_metrics_2006plus.parquet",
    index=False,
)


high_group.to_parquet(
    OUT
    / "HGTE_highflow_group_metrics.parquet",
    index=False,
)


high_summary.to_csv(
    OUT
    / "HGTE_highflow_by_lead.csv",
    index=False,
)


comparison.to_csv(
    OUT
    / "HGTE_metric_comparison.csv",
    index=False,
)


gate_summary.to_csv(
    OUT
    / "HGTE_gate_activation_2006plus.csv",
    index=False,
)


decision_table.to_csv(
    OUT
    / "HGTE_DECISION.csv",
    index=False,
)


# ---------------------------------------------------------------------------
# Print.
# ---------------------------------------------------------------------------

print("=" * 165)
print("HGTE — STRICT SPATIOTEMPORAL CONFIRMATORY VALIDATION")
print("=" * 165)

print()
print(
    "Base Monthly-PH tuning/training : valid_time < 2006"
)

print(
    "Tail expert training             : pre-2006 training stations + Monthly-PH OOF"
)

print(
    "Tail activation                  : WW-HYPE-only hydrological gate"
)

print(
    "Assessment                       : unseen stations + valid_time >= 2006"
)


print()
print("=" * 165)
print("SUPPORT")
print("=" * 165)

print(
    support.to_string(
        index=False
    )
)

print(
    "\nTotal common cases:",
    f"{support['common_cases_2006plus'].sum():,}"
)

print(
    "Maximum raw difference:",
    support[
        "max_raw_difference"
    ].max(),
)


print()
print("=" * 165)
print("HYDROLOGICAL GATE ACTIVATION — 2006+")
print("=" * 165)

print(
    gate_summary.round(
        5
    ).to_string(
        index=False
    )
)


print()
print("=" * 165)
print("HIGH-FLOW RMSE")
print("=" * 165)

print(
    high_summary.round(
        5
    ).to_string(
        index=False
    )
)


print()
print("=" * 165)
print("ALL METRICS")
print("=" * 165)

print(
    comparison.round(
        5
    ).to_string(
        index=False
    )
)


print()
print("=" * 165)
print("PRE-DECLARED DECISION")
print("=" * 165)

print(
    decision_table.to_string(
        index=False
    )
)

print()
print(
    "FINAL HGTE DECISION:",
    decision
)

print()
print(
    "HGTE TEMPORAL VALIDATION COMPLETE"
)
