#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


p = argparse.ArgumentParser()
p.add_argument("--continent", required=True)
A = p.parse_args()

continent = A.continent


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

C1B = ROOT / "C1b_final_monthly_spread_calibration"
V2 = C1B / "mean_preserving_v2"


scales = pd.read_csv(
    C1B
    / "summary"
    / "C1b_lead_spread_scales.csv"
)

scale_map = dict(
    zip(
        scales["lead"].astype(int),
        scales["spread_scale"].astype(float),
    )
)


source = (
    ROOT
    / "final_outer_test"
    / "predictions"
    / (
        f"predictions_members_{continent}_"
        "by_initial_month_mean_log_residual_"
        "ensemble_mean_shift"
    )
)

target = (
    V2
    / "predictions"
    / (
        f"predictions_members_{continent}_"
        "by_initial_month_mean_log_residual_"
        "ensemble_mean_shift"
    )
)


if not source.exists():
    raise FileNotFoundError(source)


files = sorted(
    source.rglob("*.parquet")
)


keys = [
    "continent",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "lead",
]


audit_rows = []


print("=" * 120)
print("C1b-v2 — MEAN-PRESERVING FLOOR-SAFE SPREAD CALIBRATION")
print("=" * 120)
print("Continent:", continent)
print("Files:", len(files))
print("Target scales:", scale_map)
print()


for i, file in enumerate(files, start=1):

    frame = pd.read_parquet(file)

    required = {
        "qbc_specific_mmday",
        "prediction_floor_mmday",
        "lead",
    }

    missing = required.difference(frame.columns)

    if missing:
        raise RuntimeError(
            f"{file}: missing {sorted(missing)}"
        )


    # --------------------------------------------------------------
    # Current PH ensemble center and minimum member by forecast case.
    # --------------------------------------------------------------

    grouped = frame.groupby(
        keys,
        observed=True,
    )["qbc_specific_mmday"]


    center = grouped.transform(
        "mean"
    ).to_numpy(dtype=float)


    minimum = grouped.transform(
        "min"
    ).to_numpy(dtype=float)


    current = frame[
        "qbc_specific_mmday"
    ].to_numpy(dtype=float)


    floor = frame[
        "prediction_floor_mmday"
    ].to_numpy(dtype=float)


    target_scale = (
        frame["lead"]
        .astype(int)
        .map(scale_map)
        .to_numpy(dtype=float)
    )


    if not np.isfinite(target_scale).all():
        raise RuntimeError(
            "Missing target scale."
        )


    # --------------------------------------------------------------
    # Maximum admissible inflation before the lowest member would
    # cross the physical floor.
    #
    # center + s*(minimum-center) >= floor
    #
    # s <= (center-floor)/(center-minimum)
    # --------------------------------------------------------------

    denominator = (
        center
        - minimum
    )


    max_scale = np.full(
        len(frame),
        np.inf,
        dtype=float,
    )


    mask = (
        denominator > 1e-12
    )


    max_scale[mask] = (
        center[mask]
        - floor[mask]
    ) / denominator[mask]


    # Numerical protection. We never contract the existing ensemble.
    max_scale = np.maximum(
        max_scale,
        1.0,
    )


    effective_scale = np.minimum(
        target_scale,
        max_scale,
    )


    calibrated = (
        center
        + effective_scale
        * (
            current
            - center
        )
    )


    # Only tiny floating-point excursions are tolerated.
    min_margin = calibrated - floor

    if np.nanmin(min_margin) < -1e-6:
        raise RuntimeError(
            "Floor-safe transformation produced values below floor."
        )


    calibrated = np.maximum(
        calibrated,
        floor,
    )


    # --------------------------------------------------------------
    # Audit exact preservation of ensemble center.
    # --------------------------------------------------------------

    audit_frame = frame[
        keys
    ].copy()

    audit_frame[
        "__before"
    ] = current

    audit_frame[
        "__after"
    ] = calibrated

    audit_frame[
        "__target_scale"
    ] = target_scale

    audit_frame[
        "__effective_scale"
    ] = effective_scale


    case_audit = (
        audit_frame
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


    case_audit[
        "abs_mean_change"
    ] = np.abs(
        case_audit[
            "mean_after"
        ]
        - case_audit[
            "mean_before"
        ]
    )


    case_audit[
        "scale_capped"
    ] = (
        case_audit[
            "effective_scale"
        ]
        <
        (
            case_audit[
                "target_scale"
            ]
            - 1e-8
        )
    )


    audit_rows.append(
        {
            "file": str(file),

            "n_rows": len(frame),

            "n_cases": len(
                case_audit
            ),

            "max_abs_mean_change": float(
                case_audit[
                    "abs_mean_change"
                ].max()
            ),

            "median_abs_mean_change": float(
                case_audit[
                    "abs_mean_change"
                ].median()
            ),

            "fraction_cases_scale_capped": float(
                case_audit[
                    "scale_capped"
                ].mean()
            ),

            "median_effective_scale": float(
                case_audit[
                    "effective_scale"
                ].median()
            ),
        }
    )


    # --------------------------------------------------------------
    # Write same HydroBC structure.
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
    ] = False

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
        "OOF_lead_scale_floor_safe_mean_preserving"
    )


    rel = file.relative_to(
        source
    )

    outfile = target / rel

    outfile.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    frame.to_parquet(
        outfile,
        index=False,
        compression="zstd",
    )


    if i % 12 == 0:
        print(
            f"{continent}: {i}/{len(files)}",
            flush=True,
        )


audit = pd.DataFrame(
    audit_rows
)


audit.to_csv(
    V2
    / "summary"
    / f"C1b_v2_apply_audit_{continent}.csv",
    index=False,
)


print()
print(
    "Max |ensemble mean change|:",
    audit[
        "max_abs_mean_change"
    ].max(),
)

print(
    "Median fraction cases capped:",
    audit[
        "fraction_cases_scale_capped"
    ].median(),
)

print(
    "Median effective scale:",
    audit[
        "median_effective_scale"
    ].median(),
)

print()
print("C1b-v2 APPLY COMPLETE")
