#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd

from hydrobc.evaluation import forecast_metric_table


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

B1 = ROOT / "B1_final_monthly_strict_1990_2005_to_2006_2016"

TEMP_DIR = B1 / "evaluation"

FULL_DIR = (
    ROOT
    / "final_outer_test"
    / "evaluation"
)

OUT = B1 / "summary"
OUT.mkdir(parents=True, exist_ok=True)

CUTOFF = pd.Timestamp("2006-01-01")


continents = [
    "africa",
    "asia",
    "europe",
    "ice-greenland",
    "n-america",
    "oceania",
    "s-america",
]


KEYS = [
    "continent",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "initial_month",
    "valid_month",
    "lead",
]


temporal_metric_parts = []
full_metric_parts = []
support_rows = []


for continent in continents:

    temporal_file = (
        TEMP_DIR
        / (
            f"forecast_verification_cases_{continent}_"
            "by_initial_month_mean_log_residual_"
            "ensemble_mean_shift.parquet"
        )
    )

    full_file = (
        FULL_DIR
        / (
            f"forecast_verification_cases_{continent}_"
            "by_initial_month_mean_log_residual_"
            "ensemble_mean_shift.parquet"
        )
    )


    if not temporal_file.exists():
        raise FileNotFoundError(temporal_file)

    if not full_file.exists():
        raise FileNotFoundError(full_file)


    temporal = pd.read_parquet(
        temporal_file
    )

    full = pd.read_parquet(
        full_file
    )


    temporal["valid_time"] = pd.to_datetime(
        temporal["valid_time"]
    )

    full["valid_time"] = pd.to_datetime(
        full["valid_time"]
    )


    temporal = temporal.loc[
        temporal["valid_time"] >= CUTOFF
    ].copy()

    full = full.loc[
        full["valid_time"] >= CUTOFF
    ].copy()


    common = (
        temporal[KEYS]
        .drop_duplicates()
        .merge(
            full[KEYS].drop_duplicates(),
            on=KEYS,
            how="inner",
        )
    )


    temporal = temporal.merge(
        common,
        on=KEYS,
        how="inner",
    )

    full = full.merge(
        common,
        on=KEYS,
        how="inner",
    )


    temporal = temporal.sort_values(
        KEYS
    ).reset_index(
        drop=True
    )

    full = full.sort_values(
        KEYS
    ).reset_index(
        drop=True
    )


    if len(temporal) != len(full):
        raise RuntimeError(
            f"{continent}: differing common-case counts"
        )


    if len(temporal):

        raw_difference = np.abs(
            temporal["raw_mean"].to_numpy(dtype=float)
            - full["raw_mean"].to_numpy(dtype=float)
        )

        max_raw_diff = float(
            np.nanmax(raw_difference)
        )

    else:
        max_raw_diff = np.nan


    support_rows.append(
        {
            "continent": continent,
            "common_cases_2006plus": len(common),
            "common_stations": common[
                "station_id"
            ].astype(str).nunique(),
            "first_valid_time": common[
                "valid_time"
            ].min(),
            "last_valid_time": common[
                "valid_time"
            ].max(),
            "max_raw_mean_difference": max_raw_diff,
        }
    )


    temporal_metric_parts.append(
        forecast_metric_table(
            temporal,
            minimum_cases=5,
        )
    )

    full_metric_parts.append(
        forecast_metric_table(
            full,
            minimum_cases=5,
        )
    )


temporal_metrics = pd.concat(
    temporal_metric_parts,
    ignore_index=True,
)

full_metrics = pd.concat(
    full_metric_parts,
    ignore_index=True,
)


support = pd.DataFrame(
    support_rows
)


support.to_csv(
    OUT / "B1_final_case_support.csv",
    index=False,
)

temporal_metrics.to_parquet(
    OUT / "B1_final_temporal_metrics_2006plus.parquet",
    index=False,
)

full_metrics.to_parquet(
    OUT / "B1_final_fullperiod_metrics_2006plus.parquet",
    index=False,
)


PRIMARY = [
    "KGE",
    "correlation",
    "variability_ratio",
    "bias_ratio",
    "RMSE",
    "MAE",
    "CRPS",
    "CRPSS_raw",
    "spread_skill_ratio",
    "coverage_80",
    "coverage_90",
    "Brier_low",
    "Brier_high",
]


rows = []


for metric in PRIMARY:

    for lead in range(7):

        def get_values(
            table,
            product,
        ):

            mask = (
                table["metric"].eq(metric)
                & table["lead"].eq(lead)
                & table["product"].eq(product)
            )

            return table.loc[
                mask,
                "value",
            ].dropna()


        raw = get_values(
            temporal_metrics,
            "raw",
        )

        temporal = get_values(
            temporal_metrics,
            "corrected",
        )

        fullperiod = get_values(
            full_metrics,
            "corrected",
        )


        if (
            len(raw)
            + len(temporal)
            + len(fullperiod)
            == 0
        ):
            continue


        rows.append(
            {
                "metric": metric,
                "lead": lead,

                "n_raw": len(raw),
                "n_temporal": len(temporal),
                "n_fullperiod": len(fullperiod),

                "median_raw": (
                    raw.median()
                    if len(raw)
                    else np.nan
                ),

                "median_temporal_pre2006": (
                    temporal.median()
                    if len(temporal)
                    else np.nan
                ),

                "median_fullperiod_monthly": (
                    fullperiod.median()
                    if len(fullperiod)
                    else np.nan
                ),
            }
        )


summary = pd.DataFrame(
    rows
)


summary.to_csv(
    OUT / "B1_final_primary_by_lead.csv",
    index=False,
)


print("=" * 165)
print("B1 FINAL — STRICT SPATIOTEMPORAL MONTHLY-PH VALIDATION")
print("=" * 165)

print()
print("HYPERPARAMETER TUNING : valid_time < 2006-01-01")
print("MODEL TRAINING        : valid_time < 2006-01-01")
print("ASSESSMENT            : spatial outer-test AND valid_time >= 2006-01-01")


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
    "Total common cases:",
    f"{support['common_cases_2006plus'].sum():,}"
)

print(
    "Maximum raw difference:",
    support["max_raw_mean_difference"].max()
)


print()
print("=" * 165)
print("PRIMARY RESULTS")
print("=" * 165)

print(
    summary.round(5).to_string(
        index=False
    )
)


print()
print("Outputs:", OUT)
print()
print("B1 FINAL SUMMARY COMPLETE")
