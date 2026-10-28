"""Reader and validation utilities for WW-HYPE GeoData.txt files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_SLC_RE = re.compile(r"^SLC_(\d+)$")


@dataclass(frozen=True)
class HypeGeoData:
    """Container for a parsed HYPE GeoData table and detected SLC columns."""

    table: pd.DataFrame
    slc_columns: tuple[str, ...]

    @property
    def n_subbasins(self) -> int:
        return len(self.table)


def _sorted_slc_columns(columns: list[str]) -> tuple[str, ...]:
    found: list[tuple[int, str]] = []
    for column in columns:
        match = _SLC_RE.match(column)
        if match:
            found.append((int(match.group(1)), column))
    found.sort()
    return tuple(name for _, name in found)


def read_geodata(path: str | Path) -> HypeGeoData:
    """Read a tab-separated WW-HYPE GeoData.txt file.

    The reader deliberately preserves non-standard columns. Only the fields needed
    by the topology/static-descriptor workflow are validated here.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    table = pd.read_csv(path, sep="\t", low_memory=False)
    table.columns = [str(column).strip() for column in table.columns]

    required = {
        "SUBID",
        "MAINDOWN",
        "AREA",
        "UPAREA",
        "SUMAREA",
        "ELEV_MEAN",
        "SLOPE_MEAN",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"GeoData is missing required columns: {missing}")

    for column in ["SUBID", "MAINDOWN"]:
        table[column] = pd.to_numeric(table[column], errors="raise").astype("int64")

    numeric_columns = ["AREA", "UPAREA", "SUMAREA", "ELEV_MEAN", "SLOPE_MEAN"]
    for column in numeric_columns:
        table[column] = pd.to_numeric(table[column], errors="coerce")

    if table["SUBID"].duplicated().any():
        duplicates = table.loc[table["SUBID"].duplicated(), "SUBID"].tolist()[:10]
        raise ValueError(f"GeoData contains duplicate SUBID values, e.g. {duplicates}")

    if (table["AREA"] <= 0).any():
        bad = table.loc[table["AREA"] <= 0, "SUBID"].tolist()[:10]
        raise ValueError(f"GeoData contains non-positive local AREA for SUBID(s): {bad}")

    slc_columns = _sorted_slc_columns(list(table.columns))
    if not slc_columns:
        raise ValueError("No SLC_n columns were found in GeoData.")

    for column in slc_columns:
        table[column] = pd.to_numeric(table[column], errors="coerce")

    return HypeGeoData(table=table, slc_columns=slc_columns)
