#!/usr/bin/env python3

from pathlib import Path
import yaml


ROOT = Path(
    __import__("os").environ["HYDROBC_WORKSPACE"]
)

B1 = (
    ROOT
    / "B1_final_monthly_strict_1990_2005_to_2006_2016"
)

MPEM = (
    ROOT
    / "MPEM_temporal_validation_1990_2005_to_2006_2016"
)


source = (
    B1
    / "B1_final_temporal_config.yaml"
)


config = yaml.safe_load(
    source.read_text()
)


outputs = config[
    "paths"
][
    "outputs"
]


outputs[
    "predictions"
] = str(
    MPEM
    / "predictions"
)

outputs[
    "evaluation"
] = str(
    MPEM
    / "evaluation"
)

outputs[
    "qc"
] = str(
    MPEM
    / "qc"
)


out = (
    MPEM
    / "MPEM_temporal_config.yaml"
)


out.write_text(
    yaml.safe_dump(
        config,
        sort_keys=False,
    )
)


print(
    out
)
