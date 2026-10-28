#!/usr/bin/env python3

from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq


HOME = Path(__import__("os").environ["HYDROBC_HOME"])

SOURCE = (
    HOME
    / "hydrobc_runs"
    / "global_1990_2016_hydrocluster_ph"
    / "dataset"
    / "global_mean_parts"
)

ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

DATA_ROOT = (
    ROOT
    / "datasets"
)

DATA_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


print("=" * 120)
print("PREPARE FINAL MONTH-SPECIFIC OPTUNA DATASETS")
print("=" * 120)
print()
print("Source:", SOURCE)
print("Target:", DATA_ROOT)
print()


dataset = ds.dataset(
    SOURCE,
    format="parquet",
)


audit = []


for month in range(
    1,
    13,
):

    month_dir = (
        DATA_ROOT
        / f"month_{month:02d}"
    )

    month_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    print(
        f"Reading initialization month {month:02d}...",
        flush=True,
    )


    # Only training-eligible rows are materialized.
    # Outer-test stations never enter the Optuna dataset.
    table = dataset.to_table(
        filter=(
            (
                ds.field(
                    "train_eligible"
                )
                == True
            )
            &
            (
                ds.field(
                    "initial_month"
                )
                == month
            )
        )
    )


    if table.num_rows == 0:

        raise RuntimeError(
            f"Month {month}: zero rows."
        )


    target = (
        month_dir
        / f"ml_month_{month:02d}.parquet"
    )


    pq.write_table(
        table,
        target,
        compression="zstd",
        use_dictionary=True,
    )


    df = table.select(
        [
            "station_id",
            "initial_month",
            "cv_fold",
            "lead",
        ]
    ).to_pandas()


    audit.append(
        {
            "initial_month": month,
            "rows": int(
                len(
                    df
                )
            ),
            "stations": int(
                df[
                    "station_id"
                ].nunique()
            ),
            "folds": ",".join(
                map(
                    str,
                    sorted(
                        pd.to_numeric(
                            df[
                                "cv_fold"
                            ],
                            errors="coerce",
                        )
                        .dropna()
                        .astype(
                            int
                        )
                        .unique()
                    )
                )
            ),
            "min_lead": int(
                df[
                    "lead"
                ].min()
            ),
            "max_lead": int(
                df[
                    "lead"
                ].max()
            ),
            "path": str(
                target
            ),
        }
    )


    print(
        f"  rows={len(df):,}; "
        f"stations={df['station_id'].nunique():,}; "
        f"file={target}",
        flush=True,
    )


audit = pd.DataFrame(
    audit
)

audit.to_csv(
    ROOT
    / "monthly_dataset_audit.csv",
    index=False,
)


print()
print("=" * 120)
print("AUDIT")
print("=" * 120)

print(
    audit.to_string(
        index=False
    )
)

print()
print(
    "Total size:"
)

import subprocess

subprocess.run(
    [
        "du",
        "-sh",
        str(
            DATA_ROOT
        ),
    ],
    check=False,
)

print()
print(
    "PREPARATION COMPLETE"
)
