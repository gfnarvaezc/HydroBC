#!/usr/bin/env python3

from pathlib import Path
import yaml


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

C1B = ROOT / "C1b_final_monthly_spread_calibration"

source = (
    ROOT
    / "final_outer_test"
    / "final_monthly_outer_config.yaml"
)

cfg = yaml.safe_load(
    source.read_text()
)

outputs = cfg[
    "paths"
][
    "outputs"
]

outputs[
    "predictions"
] = str(
    C1B
    / "predictions"
)

outputs[
    "evaluation"
] = str(
    C1B
    / "evaluation"
)

outputs[
    "qc"
] = str(
    C1B
    / "qc"
)


out = (
    C1B
    / "C1b_evaluation_config.yaml"
)

out.write_text(
    yaml.safe_dump(
        cfg,
        sort_keys=False,
    )
)

print(out)
