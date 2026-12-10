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

V1 = (
    C1B
    / "evaluation"
)

V2 = (
    C1B
    / "mean_preserving_v2"
    / "evaluation"
)

OUT = (
    C1B
    / "mean_preserving_v2"
    / "summary"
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


def load(directory):

    frames = []

    for c in continents:

        f = (
            directory
            / (
                f"forecast_metrics_{c}_"
                "by_initial_month_mean_log_residual_"
                "ensemble_mean_shift.parquet"
            )
        )

        if not f.exists():
            raise FileNotFoundError(f)

        frames.append(
            pd.read_parquet(f)
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )


current = load(CURRENT)
v1 = load(V1)
v2 = load(V2)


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

        row = {
            "metric": metric,
            "lead": lead,
        }

        for label, df in [
            ("current", current),
            ("v1", v1),
            ("v2", v2),
        ]:

            x = df.loc[
                df["metric"].eq(metric)
                & df["lead"].eq(lead)
                & df["product"].eq("corrected"),
                "value",
            ].dropna()

            row[
                f"n_{label}"
            ] = len(x)

            row[
                f"median_{label}"
            ] = (
                x.median()
                if len(x)
                else np.nan
            )

        rows.append(row)


result = pd.DataFrame(rows)


result[
    "v2_minus_current"
] = (
    result[
        "median_v2"
    ]
    - result[
        "median_current"
    ]
)


result.to_csv(
    OUT
    / "C1b_v2_metric_comparison.csv",
    index=False,
)


print("=" * 150)
print("C1b-v2 — CURRENT vs V1 vs MEAN-PRESERVING V2")
print("=" * 150)

print(
    result.round(5)
    .to_string(
        index=False
    )
)


print()
print("=" * 150)
print("DETERMINISTIC INVARIANCE")
print("=" * 150)


for metric in [
    "RMSE",
    "KGE",
]:

    x = result.loc[
        result["metric"].eq(metric)
    ].copy()

    print()
    print(metric)

    print(
        x[
            [
                "lead",
                "median_current",
                "median_v2",
                "v2_minus_current",
            ]
        ]
        .round(8)
        .to_string(
            index=False
        )
    )


print()
print("C1b-v2 SUMMARY COMPLETE")
