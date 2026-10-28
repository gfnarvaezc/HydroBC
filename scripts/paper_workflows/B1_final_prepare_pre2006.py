#!/usr/bin/env python3

from pathlib import Path
import pandas as pd


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

B1 = ROOT / "B1_final_monthly_strict_1990_2005_to_2006_2016"

OUT = B1 / "datasets"
OUT.mkdir(parents=True, exist_ok=True)

cutoff = pd.Timestamp("2006-01-01")

rows = []


for month in range(1, 13):

    src = ROOT / "datasets" / f"month_{month:02d}"
    dst = OUT / f"month_{month:02d}"

    dst.mkdir(parents=True, exist_ok=True)

    print(f"Reading month {month:02d}: {src}", flush=True)

    frame = pd.read_parquet(src)

    required = {
        "valid_time",
        "train_eligible",
        "initial_month",
        "station_id",
        "cv_fold",
    }

    missing = required.difference(frame.columns)

    if missing:
        raise RuntimeError(
            f"Month {month:02d}: missing columns {sorted(missing)}"
        )

    frame["valid_time"] = pd.to_datetime(frame["valid_time"])


    if not frame["train_eligible"].astype(bool).all():
        raise RuntimeError(
            f"Month {month:02d}: non-training rows present"
        )


    if not frame["initial_month"].astype(int).eq(month).all():
        raise RuntimeError(
            f"Month {month:02d}: mixed initialization months"
        )


    pre = frame.loc[
        frame["valid_time"] < cutoff
    ].copy()


    if pre.empty:
        raise RuntimeError(
            f"Month {month:02d}: no pre-2006 rows"
        )


    if (pre["valid_time"] >= cutoff).any():
        raise RuntimeError(
            f"Month {month:02d}: temporal leakage"
        )


    outfile = dst / f"ml_month_{month:02d}_pre2006.parquet"

    pre.to_parquet(
        outfile,
        index=False,
        compression="zstd",
    )


    rows.append(
        {
            "initial_month": month,
            "rows_original": len(frame),
            "rows_pre2006": len(pre),
            "stations_pre2006": pre["station_id"].astype(str).nunique(),
            "first_valid_time": pre["valid_time"].min(),
            "last_valid_time": pre["valid_time"].max(),
            "n_cv_folds": pre.loc[
                pre["cv_fold"].astype(int) >= 0,
                "cv_fold",
            ].astype(int).nunique(),
        }
    )


audit = pd.DataFrame(rows)

audit.to_csv(
    B1 / "pre2006_dataset_audit.csv",
    index=False,
)


print()
print("=" * 120)
print("STRICT PRE-2006 DATASET AUDIT")
print("=" * 120)

print(audit.to_string(index=False))

print()
print("Total pre-2006 rows:", f"{audit['rows_pre2006'].sum():,}")
print("Latest valid time:", audit["last_valid_time"].max())


if pd.Timestamp(audit["last_valid_time"].max()) >= cutoff:
    raise RuntimeError(
        "TEMPORAL LEAKAGE DETECTED"
    )


print()
print("PREPARATION SUCCESS: NO 2006+ TARGETS")
