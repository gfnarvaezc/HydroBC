#!/usr/bin/env python3

from pathlib import Path
import json

import pandas as pd


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

rows = []


for month in range(
    1,
    13,
):

    base = (
        ROOT
        / "optuna"
        / f"month_{month:02d}"
    )


    candidates = list(
        base.rglob(
            "selected_trial.json"
        )
    )


    if len(
        candidates
    ) != 1:

        rows.append(
            {
                "initial_month": month,
                "status": (
                    f"selected_trial files={len(candidates)}"
                ),
            }
        )

        continue


    path = candidates[
        0
    ]


    data = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


    row = {
        "initial_month": month,
        "status": "OK",
        "selected_trial_path": str(
            path
        ),
    }


    for key in [
        "trial",
        "objective",
        "median_KGE",
        "median_RMSE",
        "best_RMSE_over_all_trials",
        "RMSE_selection_gate",
    ]:

        row[
            key
        ] = data.get(
            key
        )


    params = data.get(
        "params",
        {}
    )


    for key, value in params.items():

        row[
            key
        ] = value


    rows.append(
        row
    )


summary = pd.DataFrame(
    rows
)


summary.to_csv(
    ROOT
    / "monthly_selected_trials_summary.csv",
    index=False,
)


print("=" * 160)
print("FINAL MONTH-SPECIFIC OPTUNA — SELECTED TRIALS")
print("=" * 160)

print(
    summary.to_string(
        index=False
    )
)

print()
print(
    "Saved:",
    ROOT
    / "monthly_selected_trials_summary.csv",
)
