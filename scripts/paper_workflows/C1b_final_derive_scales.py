#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

C1B = ROOT / "C1b_final_monthly_spread_calibration"

CURRENT_PRED = (
    ROOT
    / "final_outer_test"
    / "predictions"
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


print("=" * 150)
print("C1b FINAL — DERIVE SPREAD SCALE FROM MONTHLY-PH OOF")
print("=" * 150)
print("Outer-test targets used: NO")
print()


# ---------------------------------------------------------------------------
# OOF mean predictions — training rows only
# ---------------------------------------------------------------------------

oof_files = sorted(
    (C1B / "oof").glob(
        "month_*.parquet"
    )
)


if len(oof_files) != 12:
    raise RuntimeError(
        f"Expected 12 OOF files, found {len(oof_files)}"
    )


oof = pd.concat(
    [
        pd.read_parquet(f)
        for f in oof_files
    ],
    ignore_index=True,
)


if "metric_eligible" in oof.columns:

    oof = oof.loc[
        oof["metric_eligible"]
        .astype(bool)
    ].copy()


target = (
    "target_qobs_specific_mmday"
)


oof = oof.loc[
    np.isfinite(
        oof[target]
        .to_numpy(dtype=float)
    )
].copy()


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
        "OOF table has duplicate forecast identities."
    )


lookup_cols = (
    keys
    + [
        "initial_month",
        target,
        "Streamflow",
        "qbc_unfloored_specific_mmday",
        "prediction_floor_mmday",
    ]
)


oof = oof[
    lookup_cols
].copy()


print(
    "Eligible OOF mean rows:",
    f"{len(oof):,}"
)


# ---------------------------------------------------------------------------
# Build OOF corrected ensemble spread.
#
# IMPORTANT:
# We read only raw member Streamflow from the already existing member
# prediction files. No outer-test observation is used because the OOF lookup
# contains training forecast identities only.
# ---------------------------------------------------------------------------

partial_group_stats = []


for continent in continents:

    print()
    print(
        f"Processing raw members: {continent}",
        flush=True,
    )


    oof_c = oof.loc[
        oof["continent"].astype(str)
        == continent
    ].copy()


    if oof_c.empty:
        print("  no OOF rows")
        continue


    member_dir = (
        CURRENT_PRED
        / (
            f"predictions_members_{continent}_"
            "by_initial_month_mean_log_residual_"
            "ensemble_mean_shift"
        )
    )


    if not member_dir.exists():
        raise FileNotFoundError(
            member_dir
        )


    files = sorted(
        member_dir.rglob(
            "*.parquet"
        )
    )


    print(
        f"  OOF cases: {len(oof_c):,}"
    )

    print(
        f"  member parts: {len(files)}"
    )


    for i, file in enumerate(
        files,
        start=1,
    ):

        members = pd.read_parquet(
            file,
            columns=[
                "continent",
                "station_id",
                "subid",
                "init_time",
                "valid_time",
                "lead",
                "Streamflow",
            ],
        )


        merged = members.merge(
            oof_c,
            on=keys,
            how="inner",
            validate="many_to_one",
        )


        if merged.empty:
            continue


        raw_member = merged[
            "Streamflow_x"
        ].to_numpy(dtype=float)

        raw_mean = merged[
            "Streamflow_y"
        ].to_numpy(dtype=float)

        qbc_mean_unfloored = merged[
            "qbc_unfloored_specific_mmday"
        ].to_numpy(dtype=float)

        floor = merged[
            "prediction_floor_mmday"
        ].to_numpy(dtype=float)


        shift = (
            qbc_mean_unfloored
            - raw_mean
        )


        corrected_unfloored = (
            raw_member
            + shift
        )


        corrected = np.maximum(
            floor,
            corrected_unfloored,
        )


        merged[
            "__oof_member"
        ] = corrected


        case_keys = keys


        cases = (
            merged
            .groupby(
                case_keys,
                observed=True,
                sort=False,
            )
            .agg(
                n_members=(
                    "__oof_member",
                    "size",
                ),

                corrected_mean=(
                    "__oof_member",
                    "mean",
                ),

                corrected_spread=(
                    "__oof_member",
                    lambda x: float(
                        np.std(
                            x.to_numpy(dtype=float),
                            ddof=0,
                        )
                    ),
                ),

                observation=(
                    target,
                    "first",
                ),

                initial_month=(
                    "initial_month",
                    "first",
                ),
            )
            .reset_index()
        )


        cases = cases.loc[
            cases[
                "n_members"
            ] >= 20
        ].copy()


        cases[
            "sq_error"
        ] = (
            cases[
                "corrected_mean"
            ]
            - cases[
                "observation"
            ]
        ) ** 2


        cases[
            "spread2"
        ] = (
            cases[
                "corrected_spread"
            ] ** 2
        )


        group_part = (
            cases
            .groupby(
                [
                    "continent",
                    "station_id",
                    "initial_month",
                    "lead",
                ],
                observed=True,
            )
            .agg(
                n_cases=(
                    "sq_error",
                    "size",
                ),

                sum_sq_error=(
                    "sq_error",
                    "sum",
                ),

                sum_spread2=(
                    "spread2",
                    "sum",
                ),
            )
            .reset_index()
        )


        partial_group_stats.append(
            group_part
        )


        if i % 12 == 0:
            print(
                f"  processed {i}/{len(files)}",
                flush=True,
            )


if not partial_group_stats:
    raise RuntimeError(
        "No OOF member cases matched."
    )


groups = pd.concat(
    partial_group_stats,
    ignore_index=True,
)


groups = (
    groups
    .groupby(
        [
            "continent",
            "station_id",
            "initial_month",
            "lead",
        ],
        observed=True,
    )[
        [
            "n_cases",
            "sum_sq_error",
            "sum_spread2",
        ]
    ]
    .sum()
    .reset_index()
)


groups = groups.loc[
    groups[
        "n_cases"
    ] >= 5
].copy()


groups[
    "rmse_oof"
] = np.sqrt(
    groups[
        "sum_sq_error"
    ]
    / groups[
        "n_cases"
    ]
)


groups[
    "spread_rms_oof"
] = np.sqrt(
    groups[
        "sum_spread2"
    ]
    / groups[
        "n_cases"
    ]
)


groups[
    "ssr_oof"
] = (
    groups[
        "spread_rms_oof"
    ]
    / groups[
        "rmse_oof"
    ]
)


groups = groups.loc[
    np.isfinite(
        groups[
            "ssr_oof"
        ]
    )
    & (
        groups[
            "ssr_oof"
        ] > 0
    )
].copy()


summary = (
    groups
    .groupby(
        "lead",
        observed=True,
    )
    .agg(
        n_groups=(
            "ssr_oof",
            "size",
        ),

        median_ssr_oof=(
            "ssr_oof",
            "median",
        ),

        p25_ssr_oof=(
            "ssr_oof",
            lambda x: x.quantile(0.25),
        ),

        p75_ssr_oof=(
            "ssr_oof",
            lambda x: x.quantile(0.75),
        ),
    )
    .reset_index()
)


summary[
    "spread_scale"
] = (
    1.0
    / summary[
        "median_ssr_oof"
    ]
)


if set(
    summary[
        "lead"
    ].astype(int)
) != set(range(7)):

    raise RuntimeError(
        "Did not derive all seven lead factors."
    )


groups.to_parquet(
    C1B
    / "summary"
    / "C1b_OOF_group_SSR.parquet",
    index=False,
)


summary.to_csv(
    C1B
    / "summary"
    / "C1b_lead_spread_scales.csv",
    index=False,
)


print()
print("=" * 120)
print("OOF-DERIVED SPREAD FACTORS")
print("=" * 120)

print(
    summary.round(5)
    .to_string(
        index=False
    )
)

print()
print(
    "C1b SCALE DERIVATION COMPLETE"
)
