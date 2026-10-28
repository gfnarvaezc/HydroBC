#!/usr/bin/env python3

from pathlib import Path
import json
import yaml
import pandas as pd


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)


rows = []


for month in range(1, 13):

    month_root = (
        ROOT
        / "optuna"
        / f"month_{month:02d}"
    )


    configs = list(
        month_root.rglob(
            "full_training_config.yaml"
        )
    )

    selected_files = list(
        month_root.rglob(
            "selected_trial.json"
        )
    )

    model_files = list(
        month_root.rglob(
            "model.json"
        )
    )

    metadata_files = list(
        month_root.rglob(
            "metadata.json"
        )
    )


    if len(configs) != 1:
        raise RuntimeError(
            f"month {month:02d}: "
            f"expected 1 full config, found {len(configs)}"
        )


    if len(selected_files) != 1:
        raise RuntimeError(
            f"month {month:02d}: "
            f"expected 1 selected trial, found {len(selected_files)}"
        )


    if len(model_files) != 1:
        raise RuntimeError(
            f"month {month:02d}: "
            f"expected 1 final model.json, found {len(model_files)}"
        )


    if len(metadata_files) != 1:
        raise RuntimeError(
            f"month {month:02d}: "
            f"expected 1 metadata.json, found {len(metadata_files)}"
        )


    selected = json.loads(
        selected_files[0].read_text()
    )


    metadata = json.loads(
        metadata_files[0].read_text()
    )


    cfg = yaml.safe_load(
        configs[0].read_text()
    )


    # Try several possible metadata names without assuming
    # an exact implementation-specific key.
    tree_count = None

    for key in [
        "selected_n_estimators",
        "n_estimators",
        "tree_count",
        "best_n_estimators",
        "final_n_estimators",
    ]:

        if key in metadata:
            tree_count = metadata[key]
            break


    rows.append(
        {
            "initial_month": month,

            "selected_trial": selected.get(
                "trial"
            ),

            "optuna_median_KGE": selected.get(
                "median_KGE"
            ),

            "optuna_median_RMSE": selected.get(
                "median_RMSE"
            ),

            "learning_rate": selected.get(
                "params",
                {},
            ).get(
                "learning_rate"
            ),

            "max_depth": selected.get(
                "params",
                {},
            ).get(
                "max_depth"
            ),

            "tree_count_from_metadata": tree_count,

            "model_bytes": model_files[
                0
            ].stat().st_size,

            "config": str(
                configs[
                    0
                ]
            ),

            "model": str(
                model_files[
                    0
                ]
            ),

            "metadata": str(
                metadata_files[
                    0
                ]
            ),
        }
    )


df = pd.DataFrame(
    rows
)


output = (
    ROOT
    / "final_monthly_models_inventory.csv"
)


df.to_csv(
    output,
    index=False,
)


print("=" * 160)
print("FINAL MONTHLY MODEL AUDIT")
print("=" * 160)

print(
    df.to_string(
        index=False
    )
)


print()
print(
    "Models found:",
    len(
        df
    ),
    "/ 12"
)


if len(
    df
) != 12:

    raise RuntimeError(
        "Final monthly model count is not 12."
    )


print()
print("FINAL MONTHLY TRAINING: COMPLETE")
print("Inventory:", output)
