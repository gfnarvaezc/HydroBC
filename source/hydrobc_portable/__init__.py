"""Explicit path planning independent of the frozen HydroBC scientific package."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from types import MappingProxyType


@dataclass(frozen=True)
class PathPlan:
    """Validated absolute paths; constructing a plan does not create files."""

    config_path: Path
    input_root: Path
    output_root: Path
    inputs: Mapping[str, Path]
    outputs: Mapping[str, Path]

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))
        object.__setattr__(self, "outputs", MappingProxyType(dict(self.outputs)))

    def as_dict(self) -> dict:
        return {
            "schema_version": 1,
            "config_path": str(self.config_path),
            "input_root": str(self.input_root),
            "output_root": str(self.output_root),
            "inputs": {name: str(path) for name, path in self.inputs.items()},
            "outputs": {name: str(path) for name, path in self.outputs.items()},
        }


def _unique_keys(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def _path(value: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Paths must be non-empty strings.")
    windows = PureWindowsPath(value)
    if windows.drive.startswith(("\\\\?\\", "\\\\.\\")):
        raise ValueError("Windows device namespaces are not portable filesystem paths.")
    parts = windows.parts[1:] if windows.anchor else windows.parts
    for part in parts:
        if part in (".", ".."):
            continue
        stem = part.split(".")[0].rstrip(" ").upper()
        reserved = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
        reserved.update(
            f"{prefix}{number}" for prefix in ("COM", "LPT") for number in "123456789¹²³"
        )
        if (
            any(char in '<>:"|?*' or ord(char) < 32 for char in part)
            or part.endswith((" ", "."))
            or stem in reserved
        ):
            raise ValueError(
                "Path component is not portable to Windows (alias or invalid filename)."
            )
    if os.name == "nt":
        if (windows.drive or windows.root) and not windows.is_absolute():
            raise ValueError("Drive-relative and root-relative Windows paths are ambiguous.")
    elif windows.drive or "\\" in value:
        raise ValueError("Windows paths cannot be used on this host; use native paths and '/'.")
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def _inside(path: Path, root: Path) -> bool:
    return path.is_relative_to(root)


def resolve_config(
    config_path: str | Path,
    *,
    input_root: str | None = None,
    output_root: str | None = None,
) -> PathPlan:
    """Validate JSON path roles, anchoring roots to the configuration directory.

    Explicit root overrides replace only their respective JSON values. There is
    no environment-variable expansion, home expansion or HPC fallback.
    """
    config_path = Path(config_path).resolve(strict=True)
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle, object_pairs_hook=_unique_keys)
    fields = {"schema_version", "input_root", "output_root", "inputs", "outputs"}
    if not isinstance(config, dict) or set(config) != fields:
        raise ValueError(f"Configuration must contain exactly: {', '.join(sorted(fields))}")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Only integer schema_version 1 is supported.")
    for section in ("inputs", "outputs"):
        if not isinstance(config[section], dict) or not config[section]:
            raise ValueError(f"{section} must be a non-empty mapping.")
        if any(not name.strip() for name in config[section]):
            raise ValueError(f"{section} names must be non-empty.")

    source = _path(config["input_root"] if input_root is None else input_root, config_path.parent)
    destination = _path(
        config["output_root"] if output_root is None else output_root, config_path.parent
    )
    if not source.is_dir():
        raise NotADirectoryError(f"Input root must be an existing directory: {source}")
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(f"Output root is not a directory: {destination}")
    if _inside(destination, source) or _inside(source, destination):
        raise ValueError(
            "Input and output roots must be disjoint, with neither containing the other."
        )
    if _inside(config_path, destination):
        raise ValueError("The output root must not contain the configuration file.")

    inputs = {}
    for name, item in config["inputs"].items():
        if not isinstance(item, dict) or set(item) != {"path", "kind"}:
            raise ValueError(f"Input {name!r} must specify exactly path and kind.")
        path = _path(item["path"], source)
        if not _inside(path, source):
            raise ValueError(f"Input {name!r} escapes the input root.")
        if item["kind"] not in ("file", "directory"):
            raise ValueError(f"Input {name!r} kind must be file or directory.")
        if not path.exists():
            raise FileNotFoundError(f"Missing input {name!r}: {path}")
        valid_kind = path.is_file() if item["kind"] == "file" else path.is_dir()
        if not valid_kind:
            raise ValueError(f"Input {name!r} is not a {item['kind']}.")
        inputs[name] = path

    outputs = {}
    for name, value in config["outputs"].items():
        path = _path(value, destination)
        lexical = Path(value) if Path(value).is_absolute() else destination / value
        if lexical.is_symlink():
            raise FileExistsError(f"Output {name!r} is a symlink; refusing overwrite: {lexical}")
        if path == destination or not _inside(path, destination):
            raise ValueError(f"Output {name!r} must be a file below the output root.")
        if path.exists():
            raise FileExistsError(f"Output {name!r} already exists; refusing overwrite: {path}")
        if any(parent.exists() and not parent.is_dir() for parent in path.parents):
            raise NotADirectoryError(f"Output {name!r} has a non-directory parent: {path}")
        if any(_inside(path, other) or _inside(other, path) for other in outputs.values()):
            raise ValueError("Output file paths must not coincide or contain one another.")
        outputs[name] = path
    return PathPlan(config_path, source, destination, inputs, outputs)


def write_plan(plan: PathPlan, output_name: str) -> Path:
    """Write only a named output, exclusively; never execute a scientific script."""
    if output_name not in plan.outputs:
        raise ValueError(f"Unknown plan output: {output_name}")
    refreshed = resolve_config(
        plan.config_path, input_root=str(plan.input_root), output_root=str(plan.output_root)
    )
    if refreshed != plan:
        raise ValueError("Path plan changed after validation; run preflight again.")
    path = plan.outputs[output_name]
    if path.resolve() != path:
        raise ValueError("Output path changed after validation.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(plan.as_dict(), handle, indent=2)
        handle.write("\n")
    return path
