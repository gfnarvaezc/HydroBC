#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


parser = argparse.ArgumentParser()

parser.add_argument(
    "--continent",
    required=True,
)

args = parser.parse_args()

continent = args.continent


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


scales = pd.read_csv(
    MPEM
    / "summary"
    / "MPEM_training_OOF_scales.csv"
)


scale_map = dict(
    zip(
        scales[
            "lead"
        ].astype(int),

        scales[
            "target_spread_scale"
        ].astype(float),
    )
)


source = (
    B1
    / "predictions"
    / (
        f"predictions_members_{continent}_"
        "by_initial_month_mean_log_residual_"
        "ensemble_mean_shift"
    )
)


target = (
    MPEM
    / "predictions"
    / (
        f"predictions_members_{continent}_"
        "by_initial_month_mean_log_residual_"
        "ensemble_mean_shift"
    )
)


if not source.exists():

    raise FileNotFoundError(
        source
    )


files = sorted(
    source.rglob(
        "*.parquet"
    )
)


keys = [
    "continent",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "lead",
]


audit = []


print("=" * 140)
print("MPEM TEMPORAL — APPLY FROZEN MEAN-PRESERVING MODULATION")
print("=" * 140)

print("Continent    :", continent)
print("Member parts :", len(files))
print("Target scales:", scale_map)

print()


for i, file in enumerate(
    files,
    start=1,
):

    frame = pd.read_parquet(
        file
    )


    required = {
        "qbc_specific_mmday",
        "prediction_floor_mmday",
        "lead",
    }


    missing = required.difference(
        frame.columns
    )


    if missing:

        raise RuntimeError(
            f"{file}: missing {sorted(missing)}"
        )


    grouped = frame.groupby(
        keys,
        observed=True,
    )


    # Existing Monthly-PH corrected ensemble.
    current = frame[
        "qbc_specific_mmday"
    ].to_numpy(
        dtype=float
    )


    center = (
        grouped[
            "qbc_specific_mmday"
        ]
        .transform(
            "mean"
        )
        .to_numpy(
            dtype=float
        )
    )


    minimum = (
        grouped[
            "qbc_specific_mmday"
        ]
        .transform(
            "min"
        )
        .to_numpy(
            dtype=float
        )
    )


    # One physically conservative floor per forecast ensemble.
    case_floor = (
        grouped[
            "prediction_floor_mmday"
        ]
        .transform(
            "max"
        )
        .to_numpy(
            dtype=float
        )
    )


    target_scale = (
        frame[
            "lead"
        ]
        .astype(int)
        .map(
            scale_map
        )
        .to_numpy(
            dtype=float
        )
    )


    if not np.isfinite(
        target_scale
    ).all():

        raise RuntimeError(
            "Missing MPEM scale factor."
        )


    if (
        target_scale
        < 1.0
    ).any():

        raise RuntimeError(
            "MPEM target factor would contract ensemble."
        )


    denominator = (
        center
        - minimum
    )


    maximum_floor_safe_scale = np.full(
        len(frame),
        np.inf,
        dtype=float,
    )


    variable = (
        denominator
        > 1e-12
    )


    maximum_floor_safe_scale[
        variable
    ] = (
        center[
            variable
        ]
        - case_floor[
            variable
        ]
    ) / denominator[
        variable
    ]


    # Current ensemble is already physically valid.
    maximum_floor_safe_scale = np.maximum(
        maximum_floor_safe_scale,
        1.0,
    )


    effective_scale = np.minimum(
        target_scale,
        maximum_floor_safe_scale,
    )


    effective_scale = np.maximum(
        effective_scale,
        1.0,
    )


    calibrated = (
        center
        + effective_scale
        * (
            current
            - center
        )
    )


    margin = (
        calibrated
        - case_floor
    )


    if np.nanmin(
        margin
    ) < -1e-6:

        raise RuntimeError(
            "MPEM generated member below physical floor."
        )


    # Numerical cleanup only at floating-point precision.
    calibrated = np.maximum(
        calibrated,
        case_floor,
    )


    # --------------------------------------------------------------
    # Audit center preservation per ensemble.
    # --------------------------------------------------------------

    check = frame[
        keys
    ].copy()


    check[
        "__before"
    ] = current

    check[
        "__after"
    ] = calibrated

    check[
        "__target_scale"
    ] = target_scale

    check[
        "__effective_scale"
    ] = effective_scale


    case_check = (
        check
        .groupby(
            keys,
            observed=True,
        )
        .agg(
            mean_before=(
                "__before",
                "mean",
            ),

            mean_after=(
                "__after",
                "mean",
            ),

            target_scale=(
                "__target_scale",
                "first",
            ),

            effective_scale=(
                "__effective_scale",
                "first",
            ),
        )
        .reset_index()
    )


    case_check[
        "abs_mean_change"
    ] = np.abs(
        case_check[
            "mean_after"
        ]
        - case_check[
            "mean_before"
        ]
    )


    case_check[
        "scale_capped"
    ] = (
        case_check[
            "effective_scale"
        ]
        <
        (
            case_check[
                "target_scale"
            ]
            - 1e-8
        )
    )


    audit.append(
        {
            "file": str(file),

            "n_rows": len(
                frame
            ),

            "n_cases": len(
                case_check
            ),

            "max_abs_mean_change": float(
                case_check[
                    "abs_mean_change"
                ].max()
            ),

            "median_abs_mean_change": float(
                case_check[
                    "abs_mean_change"
                ].median()
            ),

            "fraction_cases_floor_capped": float(
                case_check[
                    "scale_capped"
                ].mean()
            ),

            "median_effective_scale": float(
                case_check[
                    "effective_scale"
                ].median()
            ),
        }
    )


    # --------------------------------------------------------------
    # Replace only predictive member distribution.
    # --------------------------------------------------------------

    frame[
        "qbc_unfloored_specific_mmday"
    ] = calibrated.astype(
        np.float32
    )


    frame[
        "qbc_specific_mmday"
    ] = calibrated.astype(
        np.float32
    )


    frame[
        "prediction_floor_applied"
    ] = np.isclose(
        calibrated,
        case_floor,
        atol=1e-7,
        rtol=0.0,
    )


    frame[
        "spread_calibration_factor_target"
    ] = target_scale.astype(
        np.float32
    )


    frame[
        "spread_calibration_factor_effective"
    ] = effective_scale.astype(
        np.float32
    )


    frame[
        "spread_calibration_strategy"
    ] = (
        "MPEM_OOF_lead_scale_floor_safe_mean_preserving"
    )


    relative = file.relative_to(
        source
    )


    output_file = (
        target
        / relative
    )


    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    frame.to_parquet(
        output_file,
        index=False,
        compression="zstd",
    )


    if i % 12 == 0:

        print(
            f"{continent}: "
            f"{i}/{len(files)} parts",
            flush=True,
        )


audit = pd.DataFrame(
    audit
)


audit.to_csv(
    MPEM
    / "summary"
    / f"MPEM_apply_audit_{continent}.csv",
    index=False,
)


print()
print(
    "Total member rows:",
    f"{audit['n_rows'].sum():,}"
)

print(
    "Maximum ensemble-center change:",
    audit[
        "max_abs_mean_change"
    ].max(),
)

print(
    "Median fraction floor-capped cases:",
    audit[
        "fraction_cases_floor_capped"
    ].median(),
)

print(
    "Median effective scale:",
    audit[
        "median_effective_scale"
    ].median(),
)

print()
print(
    "MPEM TEMPORAL APPLY COMPLETE"
)
