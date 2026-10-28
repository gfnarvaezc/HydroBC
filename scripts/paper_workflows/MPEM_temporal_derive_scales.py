#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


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
print("MPEM TEMPORAL — OOF SPREAD CALIBRATION")
print("=" * 150)

print(
    "Calibration target period: valid_time < 2006-01-01"
)

print(
    "Outer-test observations used: NO"
)

print()


# ---------------------------------------------------------------------------
# Load all twelve OOF mean predictions.
# ---------------------------------------------------------------------------

oof_files = sorted(
    (
        MPEM
        / "oof"
    ).glob(
        "month_*.parquet"
    )
)


if len(oof_files) != 12:

    raise RuntimeError(
        f"Expected 12 OOF files; found {len(oof_files)}"
    )


oof = pd.concat(
    [
        pd.read_parquet(
            file
        )
        for file in oof_files
    ],
    ignore_index=True,
)


oof[
    "valid_time"
] = pd.to_datetime(
    oof[
        "valid_time"
    ]
)


cutoff = pd.Timestamp(
    "2006-01-01"
)


if (
    oof[
        "valid_time"
    ]
    >= cutoff
).any():

    raise RuntimeError(
        "Temporal leakage in OOF calibration table."
    )


if "metric_eligible" in oof.columns:

    oof = oof.loc[
        oof[
            "metric_eligible"
        ].astype(bool)
    ].copy()


target = (
    "target_qobs_specific_mmday"
)


oof = oof.loc[
    np.isfinite(
        oof[
            target
        ].to_numpy(
            dtype=float
        )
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
        "Duplicate OOF forecast identities."
    )


oof = oof[
    keys
    + [
        "initial_month",
        target,
        "Streamflow",
        "qbc_unfloored_specific_mmday",
        "prediction_floor_mmday",
    ]
].copy()


print(
    "Eligible OOF mean rows:",
    f"{len(oof):,}"
)


# ---------------------------------------------------------------------------
# Build the member-level OOF corrected ensemble using the RAW member
# Streamflow contained in the existing B1 prediction products.
#
# We NEVER use the full-model corrected member values for calibration.
# ---------------------------------------------------------------------------

partial_stats = []


for continent in continents:

    oof_c = oof.loc[
        oof[
            "continent"
        ].astype(str)
        == continent
    ].copy()


    if oof_c.empty:

        print(
            f"{continent}: no eligible OOF cases"
        )

        continue


    member_dir = (
        B1
        / "predictions"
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


    print()
    print(
        f"{continent}: "
        f"{len(oof_c):,} OOF cases; "
        f"{len(files)} member parts"
    )


    for file_index, file in enumerate(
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


        members[
            "valid_time"
        ] = pd.to_datetime(
            members[
                "valid_time"
            ]
        )


        merged = members.merge(
            oof_c,
            on=keys,
            how="inner",
            validate="many_to_one",
            suffixes=(
                "_member",
                "_mean",
            ),
        )


        if merged.empty:
            continue


        raw_member = merged[
            "Streamflow_member"
        ].to_numpy(
            dtype=float
        )

        raw_mean = merged[
            "Streamflow_mean"
        ].to_numpy(
            dtype=float
        )

        qbc_mean_unfloored = merged[
            "qbc_unfloored_specific_mmday"
        ].to_numpy(
            dtype=float
        )

        floor = merged[
            "prediction_floor_mmday"
        ].to_numpy(
            dtype=float
        )


        # Same common additive shift used by Monthly-PH.
        shift = (
            qbc_mean_unfloored
            - raw_mean
        )


        corrected_unfloored = (
            raw_member
            + shift
        )


        corrected_member = np.maximum(
            floor,
            corrected_unfloored,
        )


        merged[
            "__oof_member"
        ] = corrected_member


        cases = (
            merged
            .groupby(
                keys,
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
                            x.to_numpy(
                                dtype=float
                            ),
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


        part = (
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


        partial_stats.append(
            part
        )


        if file_index % 12 == 0:

            print(
                f"  {file_index}/{len(files)} parts",
                flush=True,
            )


if not partial_stats:

    raise RuntimeError(
        "No training OOF member forecasts matched."
    )


groups = pd.concat(
    partial_stats,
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
        ]
        > 0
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
            lambda x: x.quantile(
                0.25
            ),
        ),

        p75_ssr_oof=(
            "ssr_oof",
            lambda x: x.quantile(
                0.75
            ),
        ),
    )
    .reset_index()
)


summary[
    "target_spread_scale"
] = (
    1.0
    / summary[
        "median_ssr_oof"
    ]
)


# Do not allow contraction.
summary[
    "target_spread_scale"
] = np.maximum(
    1.0,
    summary[
        "target_spread_scale"
    ],
)


if set(
    summary[
        "lead"
    ].astype(int)
) != set(
    range(7)
):

    raise RuntimeError(
        "Seven lead scales were not derived."
    )


groups.to_parquet(
    MPEM
    / "summary"
    / "MPEM_training_OOF_group_SSR.parquet",
    index=False,
)


summary.to_csv(
    MPEM
    / "summary"
    / "MPEM_training_OOF_scales.csv",
    index=False,
)


print()
print("=" * 130)
print("MPEM PRE-2006 OOF FACTORS")
print("=" * 130)

print(
    summary.round(
        5
    ).to_string(
        index=False
    )
)

print()
print(
    "MPEM SCALE DERIVATION COMPLETE"
)
