"""External build-static adapter; no frozen HydroBC module is imported here."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import PathPlan, _unique_keys, resolve_config


@dataclass(frozen=True)
class StaticInvocation:
    plan: PathPlan
    effective_config: dict
    command: tuple[str, ...]


@dataclass(frozen=True)
class StaticRun:
    process: subprocess.CompletedProcess
    qc_status: str
    qc_report: dict


def classify_static_qc(report: dict, *, mapping_enabled: bool = False) -> str:
    """Mirror frozen PASS/CHECK criteria; malformed or contradictory QC is a failure."""
    try:
        topology = report["topology"]
        counts = [
            topology[key]
            for key in (
                "n_subbasins",
                "n_terminal_subbasins",
                "n_networks",
                "n_invalid_downstream",
                "n_cycle_nodes",
            )
        ]
        if any(type(value) is not int for value in counts):
            raise ValueError("Topology counts must be integers.")
        n, terminals, networks, invalid, cycles = counts
        if not (0 < networks == terminals <= n) or invalid != 0 or cycles != 0:
            raise ValueError("Topology QC is invalid or contradictory.")
        fields = ["area_within_tolerance_fraction", "slc_within_tolerance_fraction"]
        if mapping_enabled:
            fields.append("landcover_within_tolerance_fraction")
        fractions = [report["static_qc"][key] for key in fields]
        if any(
            type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
            for value in fractions
        ):
            raise ValueError("QC fractions must be finite numbers between zero and one.")
    except (KeyError, TypeError) as exc:
        raise ValueError("Structured static QC is missing or malformed.") from exc
    return "PASS" if all(value == 1 for value in fractions) else "CHECK"


def _load_science(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    json.loads(
        text, object_pairs_hook=_unique_keys
    )  # This first adapter accepts JSON templates only.
    config = yaml.safe_load(text)  # Match the frozen CLI's actual interpretation, including types.
    if not isinstance(config, dict):
        raise ValueError("Scientific configuration must be a JSON object (also valid YAML).")
    return config


def _non_path_values(config: dict, continent: str, mapping_enabled: bool) -> dict:
    result = copy.deepcopy(config)
    result["paths"]["geodata"][continent] = "<path>"
    result["paths"]["outputs"]["static"] = "<path>"
    result["paths"]["outputs"]["qc"] = "<path>"
    if mapping_enabled:
        result["static_descriptors"]["merged_landcover_mapping"] = "<path>"
    return result


def prepare_static(
    path_config: str | Path,
    *,
    continent: str = "synthetic",
    input_root: str | None = None,
    output_root: str | None = None,
) -> StaticInvocation:
    """Read-only preparation; require explicit file roles and a new run root."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", continent):
        raise ValueError("Continent must be a simple filename-safe label.")
    plan = resolve_config(path_config, input_root=input_root, output_root=output_root)
    if set(plan.outputs) != {"effective_config", "static", "qc"}:
        raise ValueError("Outputs must be exactly effective_config, static and qc.")
    if not {"geodata", "scientific_config"}.issubset(plan.inputs):
        raise ValueError("Inputs must include geodata and scientific_config.")
    if not all(path.is_file() for path in plan.inputs.values()):
        raise ValueError("build-static inputs must be files, not directories.")
    source = _load_science(plan.inputs["scientific_config"])
    try:
        enabled = bool(source["static_descriptors"].get("merged_landcover_enabled", False))
        # Require the same path slots instead of inventing a scientific configuration.
        source["paths"]["geodata"][continent]
        source["paths"]["outputs"]["static"]
        source["paths"]["outputs"]["qc"]
        if enabled:
            source["static_descriptors"]["merged_landcover_mapping"]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Scientific template is missing the build-static path slots.") from exc
    expected_inputs = {"geodata", "scientific_config"}
    if enabled:
        expected_inputs.add("landcover_mapping")
    if set(plan.inputs) != expected_inputs:
        raise ValueError(f"Input roles must be exactly: {', '.join(sorted(expected_inputs))}")
    if plan.outputs["static"].name != f"static_descriptors_{continent}.nc":
        raise ValueError("Static output filename must match the frozen CLI convention.")
    if plan.outputs["qc"].name != f"topology_static_qc_{continent}.json":
        raise ValueError("QC filename must match the frozen CLI convention.")
    if plan.output_root.exists():
        raise FileExistsError("build-static requires a new, nonexistent output root.")

    effective = copy.deepcopy(source)
    effective["paths"]["geodata"][continent] = str(plan.inputs["geodata"])
    effective["paths"]["outputs"]["static"] = str(plan.outputs["static"].parent)
    effective["paths"]["outputs"]["qc"] = str(plan.outputs["qc"].parent)
    if enabled:
        effective["static_descriptors"]["merged_landcover_mapping"] = str(
            plan.inputs["landcover_mapping"]
        )
    if _non_path_values(source, continent, enabled) != _non_path_values(
        effective, continent, enabled
    ):
        raise ValueError("Non-path scientific configuration changed.")
    if yaml.safe_load(yaml.safe_dump(effective, sort_keys=False)) != effective:
        raise ValueError("Effective configuration cannot preserve YAML value semantics.")
    command = (
        sys.executable,
        "-m",
        "hydrobc.cli",
        "build-static",
        "--config",
        str(plan.outputs["effective_config"]),
        "--continent",
        continent,
    )
    return StaticInvocation(plan, effective, command)


def _hashes(paths: dict[str, Path]) -> dict[str, str]:
    result = {}
    for name, path in paths.items():
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        result[name] = digest.hexdigest()
    return result


def run_static(path_config: str | Path, *, continent: str = "synthetic", **roots):
    """Execute the unchanged CLI in a fresh run root; retain failed runs for review."""
    invocation = prepare_static(path_config, continent=continent, **roots)
    plan = invocation.plan
    inputs = {**plan.inputs, "path_config": plan.config_path}
    before = _hashes(inputs)
    # A second preflight detects intervening config changes before claiming the root.
    refreshed = prepare_static(path_config, continent=continent, **roots)
    if refreshed != invocation:
        raise ValueError("Configuration changed during preparation.")
    plan.output_root.mkdir(parents=True, exist_ok=False)
    effective_path = plan.outputs["effective_config"]
    effective_path.parent.mkdir(parents=True, exist_ok=True)
    with effective_path.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(invocation.effective_config, handle, sort_keys=False)
    try:
        result = subprocess.run(
            invocation.command, cwd=plan.output_root, capture_output=True, text=True, check=False
        )
    finally:
        if _hashes(inputs) != before:
            raise RuntimeError("An input changed during build-static; retain the run for review.")
    if result.returncode:
        raise subprocess.CalledProcessError(
            result.returncode, invocation.command, output=result.stdout, stderr=result.stderr
        )
    if not plan.outputs["static"].is_file():
        raise ValueError("Scientific command returned zero but its NetCDF output is missing.")
    report = json.loads(plan.outputs["qc"].read_text(encoding="utf-8"))
    if not isinstance(report, dict) or any(
        (
            report.get("continent") != continent,
            report.get("geodata") != str(plan.inputs["geodata"]),
            report.get("output") != str(plan.outputs["static"]),
            report.get("thresholds") != invocation.effective_config["qc"]["topology"],
        )
    ):
        raise ValueError("Structured QC provenance or configured thresholds do not match the run.")
    status = classify_static_qc(
        report,
        mapping_enabled=bool(
            invocation.effective_config["static_descriptors"].get("merged_landcover_enabled", False)
        ),
    )
    return StaticRun(result, status, report)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Portable path-role JSON.")
    parser.add_argument("--continent", default="synthetic")
    parser.add_argument("--input-root")
    parser.add_argument("--output-root")
    args = parser.parse_args()
    try:
        result = run_static(
            args.config,
            continent=args.continent,
            input_root=args.input_root,
            output_root=args.output_root,
        )
    except subprocess.CalledProcessError as exc:
        print(exc.output, end="")
        print(exc.stderr, end="", file=sys.stderr)
        print("Adapter status: FAIL (scientific command failed)", file=sys.stderr)
        return exc.returncode
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Adapter status: FAIL: {exc}\n")
    print(result.process.stdout, end="")
    print(result.process.stderr, end="", file=sys.stderr)
    print(f"Adapter status: {result.qc_status}")
    return 0 if result.qc_status == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
