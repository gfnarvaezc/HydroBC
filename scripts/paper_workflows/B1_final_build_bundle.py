#!/usr/bin/env python3

from pathlib import Path
import json
import shutil
import yaml
import pandas as pd


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

B1 = ROOT / "B1_final_monthly_strict_1990_2005_to_2006_2016"

MODEL_BUNDLE = B1 / "model_bundle"

MODEL_BUNDLE.mkdir(
    parents=True,
    exist_ok=True,
)


rows = []


for month in range(1, 13):

    source = (
        B1
        / "optuna"
        / f"month_{month:02d}"
        / "full"
        / "models"
        / "global"
        / "global_mean_log_residual"
        / "global"
    )

    model = source / "model.json"
    metadata_file = source / "metadata.json"

    if not model.exists():
        raise FileNotFoundError(model)

    if not metadata_file.exists():
        raise FileNotFoundError(metadata_file)


    target = MODEL_BUNDLE / f"month_{month:02d}"


    if target.is_symlink():
        target.unlink()

    elif target.exists():
        shutil.rmtree(target)


    target.symlink_to(
        source,
        target_is_directory=True,
    )


    metadata = json.loads(
        metadata_file.read_text()
    )


    rows.append(
        {
            "initial_month": month,
            "n_estimators": metadata.get(
                "params",
                {},
            ).get(
                "n_estimators"
            ),
            "best_iteration": metadata.get(
                "diagnostics",
                {},
            ).get(
                "best_iteration"
            ),
            "training_rows": metadata.get(
                "diagnostics",
                {},
            ).get(
                "n_final_rows"
            ),
            "model": str(model),
        }
    )


source_config = (
    ROOT
    / "final_outer_test"
    / "final_monthly_outer_config.yaml"
)

if not source_config.exists():
    raise FileNotFoundError(
        source_config
    )


cfg = yaml.safe_load(
    source_config.read_text()
)


outputs = cfg["paths"]["outputs"]

outputs["models"] = str(
    MODEL_BUNDLE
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


cfg.setdefault(
    "training",
    {},
)["default_model_mode"] = "by_initial_month"


config_out = (
    B1
    / "B1_final_temporal_config.yaml"
)

config_out.write_text(
    yaml.safe_dump(
        cfg,
        sort_keys=False,
    )
)


inventory = pd.DataFrame(
    rows
)

inventory.to_csv(
    B1 / "B1_temporal_model_inventory.csv",
    index=False,
)


print("=" * 130)
print("B1 TEMPORAL MONTHLY MODEL BUNDLE")
print("=" * 130)

print(
    inventory.to_string(
        index=False
    )
)

print()
print("Models:", len(inventory), "/ 12")
print("Config:", config_out)

if len(inventory) != 12:
    raise RuntimeError(
        "Expected 12 monthly models"
    )

print()
print("B1 BUNDLE SUCCESS")
