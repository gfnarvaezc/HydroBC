#!/usr/bin/env python3

from pathlib import Path
import json
import shutil

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml


HOME = Path(__import__("os").environ["HYDROBC_HOME"])

ROOT = HOME / "hydrobc_wwhype_v0_16"

RUN = (
    HOME
    / "hydrobc_runs"
    / "global_1990_2016_hydrocluster_ph"
)

B1 = (
    RUN
    / "revision_20261009"
    / "B1_spatiotemporal_1990_2005_to_2006_2016"
)

SOURCE_DATA = (
    RUN
    / "dataset"
    / "global_mean_parts"
)

SOURCE_MANIFEST = (
    RUN
    / "dataset"
    / "feature_manifest_global.json"
)

SOURCE_CONFIG = (
    RUN
    / "final_paper_freeze"
    / "configs"
    / "full_training_config.yaml"
)

SOURCE_TRIAL = (
    RUN
    / "final_paper_freeze"
    / "optuna"
    / "selected_trial.json"
)

TRAIN_DATA = (
    B1
    / "dataset_train_pre2006"
)

CONFIG = (
    B1
    / "spatiotemporal_config.yaml"
)

CUTOFF = pd.Timestamp(
    "2006-01-01"
)


print("=" * 120)
print("B1 — PREPARE STRICT SPATIO-TEMPORAL VALIDATION")
print("=" * 120)
print()
print("Train valid time : < 2006-01-01")
print("Assessment       : >= 2006-01-01")
print("Spatial split    : original Hydrocluster train/test split")
print("Source run       :", RUN)
print("B1 run           :", B1)
print()


for path in [
    SOURCE_DATA,
    SOURCE_MANIFEST,
    SOURCE_CONFIG,
    SOURCE_TRIAL,
]:
    if not path.exists():
        raise FileNotFoundError(path)


B1.mkdir(
    parents=True,
    exist_ok=True,
)

TRAIN_DATA.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================================
# Config
# ============================================================================

cfg = yaml.safe_load(
    SOURCE_CONFIG.read_text(
        encoding="utf-8"
    )
)

cfg["project"]["name"] = (
    "Hydrocluster-PH strict spatio-temporal validation "
    "1990-2005 -> 2006-2016"
)

outputs = cfg[
    "paths"
][
    "outputs"
]

# Keep preprocessing inputs exactly as frozen, but isolate every new output.
outputs["models"] = str(
    B1 / "models"
)

outputs["predictions"] = str(
    B1 / "predictions"
)

outputs["evaluation"] = str(
    B1 / "evaluation"
)

outputs["qc"] = str(
    B1 / "qc"
)

# This is documentary; the actual temporal restriction is enforced below.
cfg.setdefault(
    "dataset",
    {},
).setdefault(
    "split",
    {},
).setdefault(
    "temporal",
    {},
)["test_start"] = "2006-01-01"

cfg["revision_validation"] = {
    "experiment": "B1_spatiotemporal",
    "spatial_split": (
        "Original frozen Hydrocluster station holdout"
    ),
    "training_valid_time": (
        "1990-01-01 <= valid_time < 2006-01-01"
    ),
    "assessment_valid_time": (
        "valid_time >= 2006-01-01"
    ),
    "hyperparameters": (
        "Frozen final Optuna hyperparameters"
    ),
    "tree_count_selection": (
        "Re-selected only from pre-2006 spatial-training rows "
        "using the frozen grouped OOF grid"
    ),
    "target_leakage_rule": (
        "No target row with valid_time >= 2006-01-01 "
        "is available during model fitting or tree-count selection"
    ),
}

CONFIG.write_text(
    yaml.safe_dump(
        cfg,
        sort_keys=False,
    ),
    encoding="utf-8",
)


shutil.copy2(
    SOURCE_MANIFEST,
    B1 / "feature_manifest_global.json",
)

shutil.copy2(
    SOURCE_TRIAL,
    B1 / "selected_trial_frozen.json",
)


# ============================================================================
# Filter training tables
#
# IMPORTANT:
#   retain only original spatial-training rows AND valid_time < cutoff.
#   Outer-test stations remain completely unseen by fitting.
# ============================================================================

audit = []

paths = sorted(
    SOURCE_DATA.glob(
        "ml_ensemble_mean_*.parquet"
    )
)

if len(paths) != 7:
    raise RuntimeError(
        f"Expected 7 continent tables, found {len(paths)}"
    )


for source in paths:

    print()
    print("-" * 120)
    print(source.name)
    print("-" * 120)

    schema = pq.read_schema(
        source
    )

    names = set(
        schema.names
    )

    required = {
        "train_eligible",
        "valid_time",
        "cv_fold",
    }

    missing = (
        required
        - names
    )

    if missing:
        raise RuntimeError(
            f"{source.name}: missing columns {sorted(missing)}"
        )


    # PyArrow predicate first: only spatially eligible training rows.
    table = pq.read_table(
        source,
        filters=[
            (
                "train_eligible",
                "=",
                True,
            )
        ],
    )


    n_spatial_train = int(
        table.num_rows
    )


    field = table.schema.field(
        "valid_time"
    )

    cutoff_scalar = pa.scalar(
        CUTOFF.to_pydatetime(),
        type=field.type,
    )

    temporal_mask = pc.less(
        table[
            "valid_time"
        ],
        cutoff_scalar,
    )

    table = table.filter(
        temporal_mask
    )


    # Explicitly preserve spatial train only if split is stored.
    if "split" in table.schema.names:

        split_mask = pc.equal(
            table[
                "split"
            ],
            "train",
        )

        table = table.filter(
            split_mask
        )


    n_final = int(
        table.num_rows
    )


    if n_final == 0:
        raise RuntimeError(
            f"{source.name}: zero pre-2006 training rows."
        )


    valid_times = table[
        "valid_time"
    ].to_pandas()

    min_time = pd.Timestamp(
        valid_times.min()
    )

    max_time = pd.Timestamp(
        valid_times.max()
    )


    if max_time >= CUTOFF:
        raise RuntimeError(
            f"{source.name}: temporal leakage detected: {max_time}"
        )


    target = (
        TRAIN_DATA
        / source.name
    )


    pq.write_table(
        table,
        target,
        compression="zstd",
        use_dictionary=True,
    )


    audit.append(
        {
            "file": source.name,
            "rows_spatial_train_before_time_filter": n_spatial_train,
            "rows_final_pre2006": n_final,
            "fraction_retained": (
                n_final
                / n_spatial_train
            ),
            "min_valid_time": str(
                min_time
            ),
            "max_valid_time": str(
                max_time
            ),
        }
    )


audit_df = pd.DataFrame(
    audit
)

audit_df.to_csv(
    B1
    / "B1_training_dataset_audit.csv",
    index=False,
)


metadata = {
    "cutoff": "2006-01-01",
    "training_rule": (
        "train_eligible == True AND valid_time < 2006-01-01"
    ),
    "assessment_rule": (
        "original outer-test stations AND valid_time >= 2006-01-01"
    ),
    "n_files": len(paths),
    "total_training_rows": int(
        audit_df[
            "rows_final_pre2006"
        ].sum()
    ),
}

(
    B1
    / "B1_validation_design.json"
).write_text(
    json.dumps(
        metadata,
        indent=2,
    ),
    encoding="utf-8",
)


print()
print("=" * 120)
print("TRAINING DATASET AUDIT")
print("=" * 120)

print(
    audit_df.to_string(
        index=False
    )
)

print()
print(
    "Total pre-2006 training rows:",
    f"{metadata['total_training_rows']:,}",
)

print()
print("Config:")
print(CONFIG)

print()
print("Filtered training dataset:")
print(TRAIN_DATA)

print()
print("B1 PREPARATION COMPLETE")
