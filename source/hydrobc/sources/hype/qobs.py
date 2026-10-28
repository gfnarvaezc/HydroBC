"""Readers for HYPE-style observed-discharge matrices.

The pre-mapped HYPE observation format is a wide tab-separated table with one
row per date and one column per HYPE SUBID. Unlike model output, observation
files may legitimately contain missing dates and missing values, so this reader
validates ordering/duplicates but does not require daily continuity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HypeQObsFileInfo:
    """Structural information parsed from a HYPE-style Qobs file."""

    path: Path
    date_column: str
    subids: np.ndarray


def inspect_hype_qobs_file(path: str | Path) -> HypeQObsFileInfo:
    """Inspect the header of a HYPE-style ``Qobs.txt`` file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    header: str | None = None
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.strip():
                continue
            if line.startswith("!") or line.startswith("#"):
                continue
            header = line.rstrip("\n\r")
            break

    if header is None:
        raise ValueError(f"No table header found in Qobs file: {path}")

    columns = [token.strip() for token in header.split("\t")]
    if len(columns) < 2:
        raise ValueError(f"Qobs file has fewer than two columns: {path}")

    date_column = columns[0]
    try:
        subids = np.asarray([int(value) for value in columns[1:]], dtype=np.int64)
    except ValueError as exc:
        raise ValueError(f"Non-integer SUBID found in Qobs header: {path}") from exc

    if np.unique(subids).size != subids.size:
        raise ValueError(f"Duplicate SUBIDs found in Qobs header: {path}")

    return HypeQObsFileInfo(path=path, date_column=date_column, subids=subids)


def iter_hype_qobs_chunks(
    path: str | Path,
    *,
    subids: Sequence[int] | np.ndarray | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    chunksize: int = 64,
    missing_value: float = -9999.0,
) -> Iterator[tuple[pd.DatetimeIndex, np.ndarray]]:
    """Yield observation chunks as ``date x station`` float32 matrices.

    Missing dates are allowed. Dates that are present must be strictly
    increasing and unique. Requested SUBIDs are returned in the requested order.
    """
    if chunksize < 1:
        raise ValueError("chunksize must be at least 1.")

    info = inspect_hype_qobs_file(path)
    requested = info.subids if subids is None else np.asarray(subids, dtype=np.int64)
    available = set(info.subids.tolist())
    missing = [int(value) for value in requested if int(value) not in available]
    if missing:
        raise ValueError(
            f"Qobs file {info.path} is missing {len(missing)} requested SUBIDs. "
            f"Examples: {missing[:10]}"
        )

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
        na_values=[missing_value, str(missing_value), str(int(missing_value))],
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
                f"Duplicate dates in Qobs file {info.path}: "
                f"{duplicated.astype(str).tolist()}"
            )
        if last_date is not None and dates[0] <= last_date:
            raise ValueError(f"Dates are not strictly increasing in Qobs file {info.path}.")
        last_date = pd.Timestamp(dates[-1])

        values = frame.loc[mask, requested_names].to_numpy(dtype=np.float32, copy=True)
        values[np.isclose(values, missing_value, equal_nan=False)] = np.nan
        yield dates, values


def read_hype_qobs_matrix(
    path: str | Path,
    *,
    subids: Sequence[int] | np.ndarray | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    chunksize: int = 64,
    missing_value: float = -9999.0,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Read a HYPE-style observation matrix into memory."""
    date_parts: list[pd.DatetimeIndex] = []
    value_parts: list[np.ndarray] = []
    for dates, values in iter_hype_qobs_chunks(
        path,
        subids=subids,
        start_date=start_date,
        end_date=end_date,
        chunksize=chunksize,
        missing_value=missing_value,
    ):
        date_parts.append(dates)
        value_parts.append(values)

    nstation = len(subids) if subids is not None else len(inspect_hype_qobs_file(path).subids)
    if not date_parts:
        return pd.DatetimeIndex([]), np.empty((0, nstation), dtype=np.float32)
    return date_parts[0].append(date_parts[1:]), np.concatenate(value_parts, axis=0)
