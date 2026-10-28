#!/usr/bin/env python3

from pathlib import Path
import json
import os
import shutil
import yaml


HOME = Path(__import__("os").environ["HYDROBC_HOME"])

ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

RUN = (
    HOME
    / "hydrobc_runs"
    / "global_1990_2016_hydrocluster_ph"
)

MODEL_BUNDLE = (
    ROOT
    / "final_by_initial_month_model"
)

FINAL = (
    ROOT
    / "final_outer_test"
)

PRED = FINAL / "predictions"
EVAL = FINAL / "evaluation"
QC = FINAL / "qc"

for p in [
    MODEL_BUNDLE,
    PRED,
    EVAL,
    QC,
]:
    p.mkdir(
        parents=True,
        exist_ok=True,
    )


# ---------------------------------------------------------------------------
# Assemble native HydroBC month_01 ... month_12 model structure.
# ---------------------------------------------------------------------------

inventory = []


for month in range(
    1,
    13,
):

    source = (
        ROOT
        / "optuna"
        / f"month_{month:02d}"
        / "full"
        / "models"
        / "global"
        / "global_mean_log_residual"
        / "global"
    )

    if not (
        source
        / "model.json"
    ).exists():

        raise FileNotFoundError(
            source
            / "model.json"
        )

    if not (
        source
        / "metadata.json"
    ).exists():

        raise FileNotFoundError(
            source
            / "metadata.json"
        )


    target = (
        MODEL_BUNDLE
        / f"month_{month:02d}"
    )


    if target.is_symlink():
        target.unlink()

    elif target.exists():
        shutil.rmtree(
            target
        )


    target.symlink_to(
        source,
        target_is_directory=True,
    )


    metadata = json.loads(
        (
            source
            / "metadata.json"
        ).read_text(
            encoding="utf-8"
        )
    )


    diagnostics = metadata.get(
        "diagnostics",
        {}
    )

    params = metadata.get(
        "params",
        {}
    )


    inventory.append(
        {
            "month": month,
            "source": str(
                source
            ),
            "bundle": str(
                target
            ),
            "n_features": len(
                metadata.get(
                    "features",
                    []
                )
            ),
            "best_iteration": diagnostics.get(
                "best_iteration"
            ),
            "final_n_estimators": params.get(
                "n_estimators"
            ),
            "objective": diagnostics.get(
                "objective",
                params.get(
                    "objective"
                ),
            ),
        }
    )


# ---------------------------------------------------------------------------
# Confirm that all models use identical predictor names.
# They should: B2 changed the temporal architecture, not predictor definition.
# ---------------------------------------------------------------------------

feature_sets = []

for month in range(
    1,
    13,
):

    metadata = json.loads(
        (
            MODEL_BUNDLE
            / f"month_{month:02d}"
            / "metadata.json"
        ).read_text()
    )

    feature_sets.append(
        tuple(
            metadata[
                "features"
            ]
        )
    )


if len(
    set(
        feature_sets
    )
) != 1:

    raise RuntimeError(
        "Monthly models do not use the same feature list."
    )


# ---------------------------------------------------------------------------
# Dedicated final outer-test config.
# Start from the already validated frozen global config.
# ---------------------------------------------------------------------------

SOURCE_CONFIG = (
    RUN
    / "optuna"
    / "full_training_config.yaml"
)

if not SOURCE_CONFIG.exists():

    SOURCE_CONFIG = (
        RUN
        / "final_paper_freeze"
        / "configs"
        / "full_training_config.yaml"
    )


if not SOURCE_CONFIG.exists():

    raise FileNotFoundError(
        SOURCE_CONFIG
    )


cfg = yaml.safe_load(
    SOURCE_CONFIG.read_text(
        encoding="utf-8"
    )
)


outputs = cfg[
    "paths"
][
    "outputs"
]


outputs[
    "models"
] = str(
    MODEL_BUNDLE
)

outputs[
    "predictions"
] = str(
    PRED
)

outputs[
    "evaluation"
] = str(
    EVAL
)

outputs[
    "qc"
] = str(
    QC
)


training = cfg.setdefault(
    "training",
    {}
)

training[
    "default_model_mode"
] = "by_initial_month"


training.setdefault(
    "ensemble_strategy",
    {}
)[
    "default"
] = "mean"


training.setdefault(
    "target",
    {}
)[
    "mode"
] = "log_residual"


training.setdefault(
    "member_correction_strategy",
    {}
)[
    "default"
] = "ensemble_mean_shift"


CONFIG_OUT = (
    FINAL
    / "final_monthly_outer_config.yaml"
)


CONFIG_OUT.write_text(
    yaml.safe_dump(
        cfg,
        sort_keys=False,
    ),
    encoding="utf-8",
)


import pandas as pd

inventory = pd.DataFrame(
    inventory
)

inventory.to_csv(
    FINAL
    / "final_monthly_model_bundle_inventory.csv",
    index=False,
)


print("=" * 140)
print("FINAL MONTHLY MODEL BUNDLE")
print("=" * 140)

print(
    inventory.to_string(
        index=False
    )
)

print()
print(
    "Unique feature list:",
    len(
        feature_sets[
            0
        ]
    ),
    "features",
)

print()
print(
    "Model bundle:",
    MODEL_BUNDLE
)

print(
    "Config:",
    CONFIG_OUT
)

print(
    "Predictions:",
    PRED
)

print(
    "Evaluation:",
    EVAL
)

print()
print(
    "PREPARATION COMPLETE"
)
