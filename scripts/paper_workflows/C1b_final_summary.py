#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

C1B = ROOT / "C1b_final_monthly_spread_calibration"

CURRENT = (
    ROOT
    / "final_outer_test"
    / "evaluation"
)

SCALED = (
    C1B
    / "evaluation"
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


metric_current = []
metric_scaled = []

cases_current = []
cases_scaled = []


for c in continents:

    name = (
        f"{c}_by_initial_month_mean_"
        "log_residual_ensemble_mean_shift.parquet"
    )


    mf_cur = (
        CURRENT
        / f"forecast_metrics_{name}"
    )

    mf_sca = (
        SCALED
        / f"forecast_metrics_{name}"
    )

    cf_cur = (
        CURRENT
        / f"forecast_verification_cases_{name}"
    )

    cf_sca = (
        SCALED
        / f"forecast_verification_cases_{name}"
    )


    for f in [
        mf_cur,
        mf_sca,
        cf_cur,
        cf_sca,
    ]:
        if not f.exists():
            raise FileNotFoundError(
                f
            )


    metric_current.append(
        pd.read_parquet(
            mf_cur
        )
    )

    metric_scaled.append(
        pd.read_parquet(
            mf_sca
        )
    )

    cases_current.append(
        pd.read_parquet(
            cf_cur
        )
    )

    cases_scaled.append(
        pd.read_parquet(
            cf_sca
        )
    )


mc = pd.concat(
    metric_current,
    ignore_index=True,
)

ms = pd.concat(
    metric_scaled,
    ignore_index=True,
)

cc = pd.concat(
    cases_current,
    ignore_index=True,
)

cs = pd.concat(
    cases_scaled,
    ignore_index=True,
)


# ---------------------------------------------------------------------------
# Exact common-case check
# ---------------------------------------------------------------------------

case_keys = [
    "continent",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "initial_month",
    "valid_month",
    "lead",
]


joined_cases = (
    cc[
        case_keys
        + [
            "raw_mean",
            "corrected_mean",
            "corrected_crps",
        ]
    ]
    .merge(
        cs[
            case_keys
            + [
                "raw_mean",
                "corrected_mean",
                "corrected_crps",
            ]
        ],
        on=case_keys,
        how="inner",
        suffixes=(
            "_current",
            "_scaled",
        ),
        validate="one_to_one",
    )
)


max_raw_difference = float(
    np.nanmax(
        np.abs(
            joined_cases[
                "raw_mean_current"
            ]
            - joined_cases[
                "raw_mean_scaled"
            ]
        )
    )
)


joined_cases[
    "abs_corrected_mean_change"
] = np.abs(
    joined_cases[
        "corrected_mean_scaled"
    ]
    - joined_cases[
        "corrected_mean_current"
    ]
)


# ---------------------------------------------------------------------------
# Groupwise CRPS skill: scaled relative to current Monthly-PH
# ---------------------------------------------------------------------------

group_keys = [
    "continent",
    "station_id",
    "subid",
    "initial_month",
    "lead",
    "valid_month",
]


group_crps = (
    joined_cases
    .groupby(
        group_keys,
        observed=True,
    )
    .agg(
        n=(
            "corrected_crps_current",
            "size",
        ),

        current_crps=(
            "corrected_crps_current",
            "mean",
        ),

        scaled_crps=(
            "corrected_crps_scaled",
            "mean",
        ),

        median_abs_mean_change=(
            "abs_corrected_mean_change",
            "median",
        ),
    )
    .reset_index()
)


group_crps = group_crps.loc[
    group_crps["n"] >= 5
].copy()


group_crps[
    "CRPSS_scaled_vs_current"
] = (
    1.0
    - group_crps[
        "scaled_crps"
    ]
    / group_crps[
        "current_crps"
    ]
)


crps_by_lead = (
    group_crps
    .groupby(
        "lead",
        observed=True,
    )
    .agg(
        n_groups=(
            "CRPSS_scaled_vs_current",
            "size",
        ),

        median_CRPSS_scaled_vs_current=(
            "CRPSS_scaled_vs_current",
            "median",
        ),

        fraction_scaled_better_CRPS=(
            "CRPSS_scaled_vs_current",
            lambda x: float(
                np.mean(
                    x > 0
                )
            ),
        ),

        median_current_CRPS=(
            "current_crps",
            "median",
        ),

        median_scaled_CRPS=(
            "scaled_crps",
            "median",
        ),

        median_abs_mean_change=(
            "median_abs_mean_change",
            "median",
        ),
    )
    .reset_index()
)


# ---------------------------------------------------------------------------
# Standard metric comparison
# ---------------------------------------------------------------------------

metrics = [
    "RMSE",
    "KGE",
    "CRPS",
    "spread_skill_ratio",
    "coverage_80",
    "coverage_90",
    "Brier_low",
    "Brier_high",
]


rows = []


for metric in metrics:

    for lead in range(7):

        def values(
            df,
        ):

            mask = (
                df["metric"].eq(
                    metric
                )
                & df["lead"].eq(
                    lead
                )
                & df["product"].eq(
                    "corrected"
                )
            )

            return df.loc[
                mask,
                "value",
            ].dropna()


        a = values(
            mc
        )

        b = values(
            ms
        )


        if not len(a) and not len(b):
            continue


        rows.append(
            {
                "metric": metric,
                "lead": lead,
                "n_current": len(a),
                "n_scaled": len(b),
                "median_current": a.median(),
                "median_scaled": b.median(),
            }
        )


comparison = pd.DataFrame(
    rows
)


# ---------------------------------------------------------------------------
# Pre-declared decision rule
# ---------------------------------------------------------------------------

def metric_table(name):
    return (
        comparison.loc[
            comparison["metric"].eq(name)
        ]
        .set_index("lead")
        .sort_index()
    )


ssr = metric_table(
    "spread_skill_ratio"
)

cov80 = metric_table(
    "coverage_80"
)

cov90 = metric_table(
    "coverage_90"
)

rmse = metric_table(
    "RMSE"
)


ssr_improved = (
    np.abs(
        ssr["median_scaled"]
        - 1.0
    )
    <
    np.abs(
        ssr["median_current"]
        - 1.0
    )
)


cov80_improved = (
    np.abs(
        cov80["median_scaled"]
        - 0.80
    )
    <
    np.abs(
        cov80["median_current"]
        - 0.80
    )
)


cov90_improved = (
    np.abs(
        cov90["median_scaled"]
        - 0.90
    )
    <
    np.abs(
        cov90["median_current"]
        - 0.90
    )
)


rmse_ratio = (
    rmse[
        "median_scaled"
    ]
    / rmse[
        "median_current"
    ]
)


rule_crps_each_lead = bool(
    (
        crps_by_lead[
            "median_CRPSS_scaled_vs_current"
        ]
        >= -0.01
    ).all()
)


rule_crps_overall = bool(
    group_crps[
        "CRPSS_scaled_vs_current"
    ].median()
    >= 0.0
)


rule_ssr = bool(
    ssr_improved.all()
)


rule_cov80 = bool(
    cov80_improved.sum()
    >= 5
)


rule_cov90 = bool(
    cov90_improved.sum()
    >= 5
)


rule_rmse = bool(
    (
        rmse_ratio
        <= 1.005
    ).all()
)


accepted = all(
    [
        rule_crps_each_lead,
        rule_crps_overall,
        rule_ssr,
        rule_cov80,
        rule_cov90,
        rule_rmse,
    ]
)


decision = (
    "SUPPORTED AS SECONDARY PROBABILISTIC CALIBRATION"
    if accepted
    else
    "KEEP AS SENSITIVITY ONLY"
)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

group_crps.to_parquet(
    C1B
    / "summary"
    / "C1b_groupwise_scaled_vs_current.parquet",
    index=False,
)

crps_by_lead.to_csv(
    C1B
    / "summary"
    / "C1b_CRPS_skill_by_lead.csv",
    index=False,
)

comparison.to_csv(
    C1B
    / "summary"
    / "C1b_metric_comparison.csv",
    index=False,
)


decision_table = pd.DataFrame(
    [
        {
            "rule_CRPS_each_lead_ge_minus_0p01": rule_crps_each_lead,
            "rule_overall_median_CRPS_skill_ge_0": rule_crps_overall,
            "rule_SSR_closer_to_1_all_leads": rule_ssr,
            "rule_coverage80_improves_5of7": rule_cov80,
            "rule_coverage90_improves_5of7": rule_cov90,
            "rule_RMSE_degradation_le_0p5pct": rule_rmse,
            "accepted": accepted,
            "decision": decision,
        }
    ]
)


decision_table.to_csv(
    C1B
    / "summary"
    / "C1b_DECISION.csv",
    index=False,
)


print("=" * 150)
print("C1b FINAL — OUTER-TEST RESULT")
print("=" * 150)

print()
print(
    "Common cases:",
    f"{len(joined_cases):,}"
)

print(
    "Maximum raw difference:",
    max_raw_difference
)

print(
    "Median |corrected mean change|:",
    joined_cases[
        "abs_corrected_mean_change"
    ].median()
)


print()
print("=" * 150)
print("CRPS — SCALED VS CURRENT MONTHLY-PH")
print("=" * 150)

print(
    crps_by_lead.round(5)
    .to_string(
        index=False
    )
)


print()
print("=" * 150)
print("PROBABILISTIC + DETERMINISTIC METRICS")
print("=" * 150)

print(
    comparison.round(5)
    .to_string(
        index=False
    )
)


print()
print("=" * 150)
print("PRE-DECLARED DECISION RULE")
print("=" * 150)

print(
    decision_table.to_string(
        index=False
    )
)

print()
print(
    "DECISION:",
    decision
)

print()
print(
    "C1b FINAL SUMMARY COMPLETE"
)
