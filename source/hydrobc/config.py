"""Configuration helpers for HydroBC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {path}")
    return config


def resolve_path(value: str | Path, base_dir: str | Path) -> Path:
    """Resolve a possibly relative path against *base_dir*."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return Path(base_dir).resolve() / path
