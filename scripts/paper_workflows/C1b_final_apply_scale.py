#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


p = argparse.ArgumentParser()
p.add_argument(
    "--continent",
    required=True,
)
A = p.parse_args()

continent = A.continent


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

C1B = ROOT / "C1b_final_monthly_spread_calibration"


scales = pd.read_csv(
    C1B
    / "summary"
    / "C1b_lead_spread_scales.csv"
)


scale_map = dict(
    zip(
        scales[
            "lead"
        ].astype(int),
        scales[
            "spread_scale"
        ].astype(float),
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
    C1B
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


print("=" * 120)
print("C1b APPLY SPREAD CALIBRATION")
print("=" * 120)
print("Continent:", continent)
print("Parts:", len(files))
print("Scales:", scale_map)
print()


keys = [
    "continent",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "lead",
]


audit = []


for i, file in enumerate(
    files,
    start=1,
):

    frame = pd.read_parquet(
        file
    )


    missing = {
        "qbc_specific_mmday",
        "prediction_floor_mmday",
        "lead",
    }.difference(
        frame.columns
    )

    if missing:
        raise RuntimeError(
            f"{file}: missing {sorted(missing)}"
        )


    # Center on the CURRENT post-processed ensemble mean.
    # Therefore deterministic forecast location is unchanged before re-flooring.
    center = (
        frame
        .groupby(
            keys,
            observed=True,
        )[
            "qbc_specific_mmday"
        ]
        .transform(
            "mean"
        )
        .to_numpy(dtype=float)
    )


    current = frame[
        "qbc_specific_mmday"
    ].to_numpy(dtype=float)


    factors = (
        frame[
            "lead"
        ]
        .astype(int)
        .map(
            scale_map
        )
        .to_numpy(dtype=float)
    )


    if not np.isfinite(
        factors
    ).all():

        raise RuntimeError(
            "Missing scale factors."
        )


    scaled_unfloored = (
        center
        + factors
        * (
            current
            - center
        )
    )


    floor = frame[
        "prediction_floor_mmday"
    ].to_numpy(dtype=float)


    scaled = np.maximum(
        floor,
        scaled_unfloored,
    )


    before_center = center


    tmp = frame[
        keys
    ].copy()

    tmp[
        "__scaled"
    ] = scaled


    after_center = (
        tmp
        .groupby(
            keys,
            observed=True,
        )[
            "__scaled"
        ]
        .transform(
            "mean"
        )
        .to_numpy(dtype=float)
    )


    audit.append(
        {
            "file": str(file),
            "n_rows": len(frame),
            "median_abs_center_change": float(
                np.nanmedian(
                    np.abs(
                        after_center
                        - before_center
                    )
                )
            ),
            "floor_fraction_scaled": float(
                np.mean(
                    scaled_unfloored
                    < floor
                )
            ),
        }
    )


    frame[
        "qbc_unfloored_specific_mmday"
    ] = scaled_unfloored.astype(
        np.float32
    )

    frame[
        "qbc_specific_mmday"
    ] = scaled.astype(
        np.float32
    )

    frame[
        "prediction_floor_applied"
    ] = (
        scaled_unfloored
        < floor
    )

    frame[
        "spread_calibration_factor"
    ] = factors.astype(
        np.float32
    )

    frame[
        "spread_calibration_strategy"
    ] = (
        "lead_scale_from_monthly_PH_training_OOF"
    )


    rel = file.relative_to(
        source
    )

    outfile = (
        target
        / rel
    )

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
    audit
)


audit.to_csv(
    C1B
    / "summary"
    / f"C1b_apply_audit_{continent}.csv",
    index=False,
)


print()
print(
    "Rows:",
    f"{audit['n_rows'].sum():,}"
)

print(
    "Median part-level |center change|:",
    audit[
        "median_abs_center_change"
    ].median(),
)

print(
    "Output:",
    target
)

print()
print(
    "C1b APPLY COMPLETE"
)
