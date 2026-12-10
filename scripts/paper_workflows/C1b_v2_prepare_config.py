#!/usr/bin/env python3

from pathlib import Path
import yaml

ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

C1B = ROOT / "C1b_final_monthly_spread_calibration"
V2 = C1B / "mean_preserving_v2"

source = (
    ROOT
    / "final_outer_test"
    / "final_monthly_outer_config.yaml"
)

cfg = yaml.safe_load(
    source.read_text()
)

outputs = cfg["paths"]["outputs"]

outputs["predictions"] = str(
    V2 / "predictions"
)

outputs["evaluation"] = str(
    V2 / "evaluation"
)

outputs["qc"] = str(
    V2 / "qc"
)

out = V2 / "C1b_v2_config.yaml"

out.write_text(
    yaml.safe_dump(
        cfg,
        sort_keys=False,
    )
)

print(out)
