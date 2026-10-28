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

MPEM = (
    ROOT
    / "MPEM_temporal_validation_1990_2005_to_2006_2016"
)


CURRENT_DIR = (
    B1
    / "evaluation"
)

MPEM_DIR = (
    MPEM
    / "evaluation"
)

OUT = (
    MPEM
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


current_cases_parts = []
mpem_cases_parts = []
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

    mpem_file = (
        MPEM_DIR
        / filename
    )


    if not current_file.exists():
        raise FileNotFoundError(
            current_file
        )

    if not mpem_file.exists():
        raise FileNotFoundError(
            mpem_file
        )


    current = pd.read_parquet(
        current_file
    )

    calibrated = pd.read_parquet(
        mpem_file
    )


    current[
        "valid_time"
    ] = pd.to_datetime(
        current[
            "valid_time"
        ]
    )

    calibrated[
        "valid_time"
    ] = pd.to_datetime(
        calibrated[
            "valid_time"
        ]
    )


    current = current.loc[
        current[
            "valid_time"
        ]
        >= CUTOFF
    ].copy()


    calibrated = calibrated.loc[
        calibrated[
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
            calibrated[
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


    calibrated = (
        calibrated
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


    if len(current) != len(calibrated):

        raise RuntimeError(
            f"{continent}: unequal case counts"
        )


    max_raw_diff = float(
        np.nanmax(
            np.abs(
                current[
                    "raw_mean"
                ].to_numpy(
                    dtype=float
                )
                - calibrated[
                    "raw_mean"
                ].to_numpy(
                    dtype=float
                )
            )
        )
    )


    max_center_diff = float(
        np.nanmax(
            np.abs(
                current[
                    "corrected_mean"
                ].to_numpy(
                    dtype=float
                )
                - calibrated[
                    "corrected_mean"
                ].to_numpy(
                    dtype=float
                )
            )
        )
    )


    support_rows.append(
        {
            "continent": continent,

            "common_cases_2006plus": len(
                common
            ),

            "stations": common[
                "station_id"
            ].astype(str).nunique(),

            "first_valid_time": common[
                "valid_time"
            ].min(),

            "last_valid_time": common[
                "valid_time"
            ].max(),

            "max_raw_difference": max_raw_diff,

            "max_corrected_center_difference": max_center_diff,
        }
    )


    current_cases_parts.append(
        current
    )

    mpem_cases_parts.append(
        calibrated
    )


current_cases = pd.concat(
    current_cases_parts,
    ignore_index=True,
)

mpem_cases = pd.concat(
    mpem_cases_parts,
    ignore_index=True,
)

support = pd.DataFrame(
    support_rows
)


# ---------------------------------------------------------------------------
# Exact grouped metrics for 2006+ common cases.
# ---------------------------------------------------------------------------

current_metrics = forecast_metric_table(
    current_cases,
    minimum_cases=5,
)

mpem_metrics = forecast_metric_table(
    mpem_cases,
    minimum_cases=5,
)


current_metrics.to_parquet(
    OUT
    / "MPEM_temporal_current_metrics_2006plus.parquet",
    index=False,
)

mpem_metrics.to_parquet(
    OUT
    / "MPEM_temporal_calibrated_metrics_2006plus.parquet",
    index=False,
)

support.to_csv(
    OUT
    / "MPEM_temporal_case_support.csv",
    index=False,
)


# ---------------------------------------------------------------------------
# Paired case-level CRPS -> groupwise comparison.
# ---------------------------------------------------------------------------

paired_cases = (
    current_cases[
        keys
        + [
            "corrected_crps",
        ]
    ]
    .merge(
        mpem_cases[
            keys
            + [
                "corrected_crps",
            ]
        ],
        on=keys,
        how="inner",
        suffixes=(
            "_current",
            "_mpem",
        ),
        validate="one_to_one",
    )
)


group_keys = [
    "continent",
    "station_id",
    "initial_month",
    "lead",
]


paired_group = (
    paired_cases
    .groupby(
        group_keys,
        observed=True,
    )
    .agg(
        n_cases=(
            "corrected_crps_current",
            "size",
        ),

        current_crps=(
            "corrected_crps_current",
            "mean",
        ),

        mpem_crps=(
            "corrected_crps_mpem",
            "mean",
        ),
    )
    .reset_index()
)


paired_group = paired_group.loc[
    paired_group[
        "n_cases"
    ] >= 5
].copy()


paired_group[
    "CRPSS_MPEM_vs_current"
] = (
    1.0
    - paired_group[
        "mpem_crps"
    ]
    / paired_group[
        "current_crps"
    ]
)


paired_summary = (
    paired_group
    .groupby(
        "lead",
        observed=True,
    )
    .agg(
        n_groups=(
            "CRPSS_MPEM_vs_current",
            "size",
        ),

        median_CRPSS_MPEM_vs_current=(
            "CRPSS_MPEM_vs_current",
            "median",
        ),

        fraction_MPEM_better_CRPS=(
            "CRPSS_MPEM_vs_current",
            lambda x: float(
                np.mean(
                    x > 0
                )
            ),
        ),
    )
    .reset_index()
)


# ---------------------------------------------------------------------------
# Standard metrics.
# ---------------------------------------------------------------------------

metrics = [
    "KGE",
    "RMSE",
    "CRPS",
    "CRPSS_raw",
    "spread_skill_ratio",
    "coverage_80",
    "coverage_90",
    "Brier_low",
    "Brier_high",
]


rows = []


for metric in metrics:

    for lead in range(7):

        def get_values(
            table,
        ):

            mask = (
                table[
                    "metric"
                ].eq(
                    metric
                )
                & table[
                    "lead"
                ].eq(
                    lead
                )
                & table[
                    "product"
                ].eq(
                    "corrected"
                )
            )

            return table.loc[
                mask,
                "value",
            ].dropna()


        current = get_values(
            current_metrics
        )

        mpem = get_values(
            mpem_metrics
        )


        if not len(current) and not len(mpem):
            continue


        current_median = (
            current.median()
            if len(current)
            else np.nan
        )

        mpem_median = (
            mpem.median()
            if len(mpem)
            else np.nan
        )


        rows.append(
            {
                "metric": metric,
                "lead": lead,

                "n_current": len(
                    current
                ),

                "n_mpem": len(
                    mpem
                ),

                "median_current": current_median,

                "median_mpem": mpem_median,

                "difference": (
                    mpem_median
                    - current_median
                ),

                "relative_change": (
                    (
                        mpem_median
                        / current_median
                    )
                    - 1.0
                    if np.isfinite(
                        current_median
                    )
                    and current_median != 0
                    else np.nan
                ),
            }
        )


comparison = pd.DataFrame(
    rows
)


# ---------------------------------------------------------------------------
# PRE-DECLARED CONFIRMATORY RULES
# ---------------------------------------------------------------------------

def metric_frame(
    metric,
):

    return (
        comparison.loc[
            comparison[
                "metric"
            ].eq(
                metric
            )
        ]
        .set_index(
            "lead"
        )
        .sort_index()
    )


rmse = metric_frame(
    "RMSE"
)

kge = metric_frame(
    "KGE"
)

crps = metric_frame(
    "CRPS"
)

crpss_raw = metric_frame(
    "CRPSS_raw"
)

ssr = metric_frame(
    "spread_skill_ratio"
)

cov80 = metric_frame(
    "coverage_80"
)

cov90 = metric_frame(
    "coverage_90"
)

brier_high = metric_frame(
    "Brier_high"
)


# A. deterministic invariance.
deterministic_invariance = bool(
    (
        np.abs(
            rmse[
                "difference"
            ]
        )
        <= 1e-6
    ).all()
    and
    (
        np.abs(
            kge[
                "difference"
            ]
        )
        <= 1e-6
    ).all()
)


# B. SSR closer to one at every lead.
ssr_improved = (
    np.abs(
        ssr[
            "median_mpem"
        ]
        - 1.0
    )
    <
    np.abs(
        ssr[
            "median_current"
        ]
        - 1.0
    )
)

rule_ssr = bool(
    ssr_improved.all()
)


# C. interval coverage closer to nominal.
cov80_improved = (
    np.abs(
        cov80[
            "median_mpem"
        ]
        - 0.80
    )
    <
    np.abs(
        cov80[
            "median_current"
        ]
        - 0.80
    )
)


cov90_improved = (
    np.abs(
        cov90[
            "median_mpem"
        ]
        - 0.90
    )
    <
    np.abs(
        cov90[
            "median_current"
        ]
        - 0.90
    )
)


rule_cov80 = bool(
    cov80_improved.sum()
    >= 6
)

rule_cov90 = bool(
    cov90_improved.sum()
    >= 6
)


# D. Overall CRPS cost limited to <= 1% at each lead.
rule_crps_cost = bool(
    (
        crps[
            "relative_change"
        ]
        <= 0.01
    ).all()
)


# And calibrated ensemble must still beat Raw everywhere.
rule_crpss_raw = bool(
    (
        crpss_raw[
            "median_mpem"
        ]
        > 0
    ).all()
)


# E. confirmatory high-flow endpoint.
# Lower Brier score is better.
highflow_improved_or_equal = (
    brier_high[
        "median_mpem"
    ]
    <= (
        brier_high[
            "median_current"
        ]
        + 1e-12
    )
)


highflow_confirmed = bool(
    highflow_improved_or_equal.sum()
    >= 5
)


core_validated = all(
    [
        deterministic_invariance,
        rule_ssr,
        rule_cov80,
        rule_cov90,
        rule_crps_cost,
        rule_crpss_raw,
    ]
)


decision = (
    "MPEM VALIDATED AS CORE PROBABILISTIC CALIBRATION MODULE"
    if core_validated
    else
    "MPEM NOT CONFIRMED AS CORE MODULE"
)


highflow_decision = (
    "HIGH-FLOW PROBABILITY IMPROVEMENT CONFIRMED"
    if highflow_confirmed
    else
    "HIGH-FLOW PROBABILITY IMPROVEMENT NOT CONFIRMED"
)


decision_table = pd.DataFrame(
    [
        {
            "deterministic_invariance": deterministic_invariance,

            "SSR_closer_to_1_all_leads": rule_ssr,

            "coverage80_closer_to_nominal_at_least_6of7": rule_cov80,

            "coverage90_closer_to_nominal_at_least_6of7": rule_cov90,

            "CRPS_degradation_le_1pct_every_lead": rule_crps_cost,

            "CRPSS_vs_raw_positive_all_leads": rule_crpss_raw,

            "core_validated": core_validated,

            "highflow_Brier_improves_or_ties_at_least_5of7": highflow_confirmed,

            "decision": decision,

            "highflow_decision": highflow_decision,
        }
    ]
)


comparison.to_csv(
    OUT
    / "MPEM_temporal_metric_comparison.csv",
    index=False,
)


paired_group.to_parquet(
    OUT
    / "MPEM_temporal_groupwise_CRPS.parquet",
    index=False,
)


paired_summary.to_csv(
    OUT
    / "MPEM_temporal_CRPS_paired_by_lead.csv",
    index=False,
)


decision_table.to_csv(
    OUT
    / "MPEM_TEMPORAL_DECISION.csv",
    index=False,
)


print("=" * 165)
print("MPEM — STRICT INDEPENDENT TEMPORAL VALIDATION")
print("=" * 165)

print()
print(
    "Monthly-PH tuning/training : valid_time < 2006-01-01"
)

print(
    "MPEM calibration           : pre-2006 station-OOF only"
)

print(
    "Assessment                 : unseen stations + valid_time >= 2006-01-01"
)


print()
print("=" * 165)
print("CASE SUPPORT")
print("=" * 165)

print(
    support.to_string(
        index=False
    )
)

print()
print(
    "Total common 2006+ cases:",
    f"{support['common_cases_2006plus'].sum():,}"
)

print(
    "Maximum raw difference:",
    support[
        "max_raw_difference"
    ].max(),
)

print(
    "Maximum corrected-center difference:",
    support[
        "max_corrected_center_difference"
    ].max(),
)


print()
print("=" * 165)
print("PAIRED CRPS — MPEM vs UNCALIBRATED MONTHLY-PH")
print("=" * 165)

print(
    paired_summary.round(
        5
    ).to_string(
        index=False
    )
)


print()
print("=" * 165)
print("METRIC COMPARISON")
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
print("PRE-DECLARED CONFIRMATORY DECISION")
print("=" * 165)

print(
    decision_table.to_string(
        index=False
    )
)


print()
print(
    "CORE DECISION:",
    decision
)

print(
    "HIGH-FLOW ENDPOINT:",
    highflow_decision
)

print()
print(
    "MPEM TEMPORAL VALIDATION COMPLETE"
)
