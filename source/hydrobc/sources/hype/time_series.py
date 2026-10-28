"""Streaming reader for HYPE ``timeXXXX.txt`` files.

The HYPE time-output format is a wide tab-separated table with one row per
simulation time step and one column per SUBID. Optional metadata lines start
with ``!!``. This module keeps all HYPE-specific parsing isolated from the
model-independent parts of HydroBC.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HypeTimeMetadata:
    """Metadata parsed from the leading ``!!`` line of a HYPE time file."""

    model: str | None = None
    variable: str | None = None
    timestep: str | None = None
    unit: str | None = None
    comment: str | None = None
    raw: str | None = None


@dataclass(frozen=True)
class HypeTimeFileInfo:
    """Structural information about a HYPE time-output file."""

    path: Path
    metadata: HypeTimeMetadata
    date_column: str
    subids: np.ndarray


def _parse_metadata_line(line: str) -> HypeTimeMetadata:
    text = line.strip()
    if text.startswith("!!"):
        text = text[2:].strip()
    fields: dict[str, str] = {}
    for item in text.split(";"):
        item = item.strip()
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        fields[key.strip().lower()] = value.strip()
    return HypeTimeMetadata(
        model=fields.get("model"),
        variable=fields.get("variable"),
        timestep=fields.get("timestep"),
        unit=fields.get("unit"),
        comment=fields.get("comment"),
        raw=line.rstrip("\n"),
    )


def inspect_hype_time_file(path: str | Path) -> HypeTimeFileInfo:
    """Inspect metadata and the header without reading the numerical table."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    metadata = HypeTimeMetadata()
    header: str | None = None
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.strip():
                continue
            if line.startswith("!!"):
                if metadata.raw is None:
                    metadata = _parse_metadata_line(line)
                continue
            header = line.rstrip("\n\r")
            break

    if header is None:
        raise ValueError(f"No table header found in HYPE time file: {path}")

    columns = [token.strip() for token in header.split("\t")]
    if len(columns) < 2:
        raise ValueError(f"HYPE time file has fewer than two columns: {path}")

    date_column = columns[0]
    try:
        subids = np.asarray([int(value) for value in columns[1:]], dtype=np.int64)
    except ValueError as exc:
        raise ValueError(
            f"Non-integer SUBID found in HYPE time-file header: {path}"
        ) from exc

    if np.unique(subids).size != subids.size:
        raise ValueError(f"Duplicate SUBIDs found in HYPE time-file header: {path}")

    return HypeTimeFileInfo(
        path=path,
        metadata=metadata,
        date_column=date_column,
        subids=subids,
    )


def validate_hype_time_file(
    info: HypeTimeFileInfo,
    *,
    expected_variable: str | None = None,
    expected_timestep: str | None = "day",
    expected_subids: Sequence[int] | np.ndarray | None = None,
) -> None:
    """Validate metadata and spatial coverage expected by the adapter."""
    if expected_variable and info.metadata.variable:
        if info.metadata.variable.lower() != expected_variable.lower():
            raise ValueError(
                f"Expected HYPE variable {expected_variable!r}, found "
                f"{info.metadata.variable!r} in {info.path}."
            )
    if expected_timestep and info.metadata.timestep:
        if info.metadata.timestep.lower() != expected_timestep.lower():
            raise ValueError(
                f"Expected HYPE timestep {expected_timestep!r}, found "
                f"{info.metadata.timestep!r} in {info.path}."
            )

    if expected_subids is not None:
        expected = np.asarray(expected_subids, dtype=np.int64)
        available = set(info.subids.tolist())
        missing = [int(value) for value in expected if int(value) not in available]
        if missing:
            raise ValueError(
                f"HYPE time file {info.path} is missing {len(missing)} required "
                f"SUBIDs. Examples: {missing[:10]}"
            )


def iter_hype_time_chunks(
    path: str | Path,
    *,
    subids: Sequence[int] | np.ndarray | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    chunksize: int = 64,
    missing_value: float = -9999.0,
) -> Iterator[tuple[pd.DatetimeIndex, np.ndarray]]:
    """Yield date-aligned float32 chunks from a wide HYPE time file.

    Parameters
    ----------
    subids
        Requested SUBIDs and output column order. If omitted, all columns are
        returned in the order stored in the HYPE file.
    start_date, end_date
        Inclusive date filter. Filtering is applied chunk-wise, so the complete
        wide table is never loaded solely to select a time period.
    chunksize
        Number of time rows parsed per pandas chunk.
    missing_value
        HYPE missing-data sentinel. It is converted to NaN.
    """
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1.")

    info = inspect_hype_time_file(path)
    requested = info.subids if subids is None else np.asarray(subids, dtype=np.int64)
    validate_hype_time_file(info, expected_subids=requested)

    requested_names = [str(int(value)) for value in requested]
    usecols = [info.date_column, *requested_names]
    start = pd.Timestamp(start_date).normalize() if start_date is not None else None
    end = pd.Timestamp(end_date).normalize() if end_date is not None else None

    last_date: pd.Timestamp | None = None
    reader = pd.read_csv(
        info.path,
        sep="\t",
        comment="!",
        usecols=usecols,
        chunksize=chunksize,
        na_values=[missing_value, str(int(missing_value))],
        low_memory=False,
    )

    for frame in reader:
        if frame.empty:
            continue
        dates = pd.to_datetime(frame[info.date_column], errors="raise")
        mask = np.ones(len(frame), dtype=bool)
        if start is not None:
            mask &= dates.to_numpy() >= np.datetime64(start)
        if end is not None:
            mask &= dates.to_numpy() <= np.datetime64(end)
        if not mask.any():
            continue

        dates = pd.DatetimeIndex(dates[mask]).normalize()
        if dates.has_duplicates:
            duplicated = dates[dates.duplicated()].unique()[:10]
            raise ValueError(
                f"Duplicate dates in HYPE time file {info.path}: "
                f"{duplicated.astype(str).tolist()}"
            )
        if last_date is not None and dates[0] <= last_date:
            raise ValueError(
                f"Dates are not strictly increasing in HYPE time file {info.path}."
            )
        last_date = dates[-1]

        # pandas usecols does not guarantee the requested order. Reindex columns
        # explicitly to the canonical GeoData SUBID order.
        values = frame.loc[mask, requested_names].to_numpy(dtype=np.float32, copy=True)
        values[np.isclose(values, missing_value, equal_nan=False)] = np.nan
        yield dates, values


def read_hype_time_matrix(
    path: str | Path,
    *,
    subids: Sequence[int] | np.ndarray | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    chunksize: int = 64,
    missing_value: float = -9999.0,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Read a filtered HYPE time series into one ``time x subid`` matrix."""
    dates_parts: list[pd.DatetimeIndex] = []
    values_parts: list[np.ndarray] = []
    for dates, values in iter_hype_time_chunks(
        path,
        subids=subids,
        start_date=start_date,
        end_date=end_date,
        chunksize=chunksize,
        missing_value=missing_value,
    ):
        dates_parts.append(dates)
        values_parts.append(values)

    if not dates_parts:
        nsub = 0 if subids is None else len(subids)
        return pd.DatetimeIndex([]), np.empty((0, nsub), dtype=np.float32)
    return dates_parts[0].append(dates_parts[1:]), np.concatenate(values_parts, axis=0)
