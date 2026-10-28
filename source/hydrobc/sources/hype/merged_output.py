"""Reader for WW-HYPE ``time_output_merged.txt`` seasonal forecast files.

Each merged file contains several standard HYPE ``timeXXXX.txt`` blocks delimited
by markers such as::

    ###FILE_START###timeCOUT.txt###
    !! model=...; variable=cout; timestep=month; unit=m3/s; ...
    DATE    <SUBID_1> <SUBID_2> ...
    1990-01 ...
    ...
    ###FILE_END###timeCOUT.txt###

HydroBC reads only requested blocks and converts them to a common
``valid_time x subid`` representation. Forecast initialization time and lead are
not stored explicitly in the file; they are validated/derived by the forecast
adapter from the parent directory and the calendar months contained here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from hydrobc.sources.hype.time_series import HypeTimeMetadata

_START_RE = re.compile(r"^###FILE_START###(?P<name>.+?)###\s*$")
_END_RE = re.compile(r"^###FILE_END###(?P<name>.+?)###\s*$")


@dataclass(frozen=True)
class HypeMergedBlock:
    """One variable block extracted from a merged HYPE forecast file."""

    filename: str
    metadata: HypeTimeMetadata
    valid_time: pd.PeriodIndex
    subids: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class HypeMergedFileInfo:
    """Light-weight inventory of blocks available in a merged forecast file."""

    path: Path
    block_filenames: tuple[str, ...]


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


def inspect_hype_merged_file(path: str | Path) -> HypeMergedFileInfo:
    """Return the ordered list of blocks without parsing the wide tables."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    names: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            match = _START_RE.match(line.strip())
            if match:
                names.append(match.group("name"))
    if not names:
        raise ValueError(f"No ###FILE_START### blocks found in merged HYPE file: {path}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate block names found in merged HYPE file: {path}")
    return HypeMergedFileInfo(path=path, block_filenames=tuple(names))


def _parse_header(line: str, path: Path, filename: str) -> tuple[str, np.ndarray]:
    try:
        date_column, payload = line.rstrip("\n\r").split("\t", 1)
    except ValueError as exc:
        raise ValueError(f"Block {filename} in {path} has fewer than two columns.") from exc
    # np.fromstring is substantially faster than Python-level int conversion for
    # the ~20k-column headers repeated across thousands of hindcast files.
    subids = np.fromstring(payload, sep="\t", dtype=np.int64)
    if subids.size == 0:
        raise ValueError(f"No SUBIDs parsed in block {filename} of {path}.")
    # A malformed non-integer token can make fromstring stop early. Compare token
    # count to catch that case without converting each token in Python.
    expected_count = payload.count("\t") + 1
    if subids.size != expected_count:
        raise ValueError(f"Non-integer or malformed SUBID in block {filename} of {path}.")
    if np.unique(subids).size != subids.size:
        raise ValueError(f"Duplicate SUBIDs in block {filename} of {path}.")
    return date_column.strip(), subids


def _parse_values_row(
    line: str,
    *,
    n_subids: int,
    path: Path,
    filename: str,
    missing_value: float,
) -> tuple[pd.Period, np.ndarray]:
    try:
        date_token, payload = line.rstrip("\n\r").split("\t", 1)
    except ValueError as exc:
        raise ValueError(f"Malformed data row in block {filename} of {path}.") from exc
    try:
        period = pd.Period(date_token.strip(), freq="M")
    except Exception as exc:  # pandas raises multiple date parsing exception types
        raise ValueError(
            f"Invalid monthly date {date_token!r} in block {filename} of {path}."
        ) from exc
    values = np.fromstring(payload, sep="\t", dtype=np.float64)
    if values.size != n_subids:
        raise ValueError(
            f"Block {filename} in {path} has {values.size} values for {n_subids} SUBIDs "
            f"at {period}."
        )
    values[np.isclose(values, missing_value, rtol=0.0, atol=0.0)] = np.nan
    return period, values.astype(np.float32)


def _reindex_values(
    values: np.ndarray,
    source_subids: np.ndarray,
    requested_subids: Sequence[int] | np.ndarray | None,
    *,
    path: Path,
    filename: str,
) -> tuple[np.ndarray, np.ndarray]:
    if requested_subids is None:
        return source_subids, values
    requested = np.asarray(requested_subids, dtype=np.int64)
    if np.array_equal(source_subids, requested):
        return requested, values
    index = {int(subid): i for i, subid in enumerate(source_subids)}
    missing = [int(subid) for subid in requested if int(subid) not in index]
    if missing:
        raise ValueError(
            f"Block {filename} in {path} is missing {len(missing)} requested SUBIDs. "
            f"Examples: {missing[:10]}"
        )
    positions = np.asarray([index[int(subid)] for subid in requested], dtype=np.int64)
    return requested, values[:, positions]


def read_hype_merged_blocks(
    path: str | Path,
    *,
    block_filenames: Iterable[str],
    requested_subids: Sequence[int] | np.ndarray | None = None,
    missing_value: float = -9999.0,
) -> dict[str, HypeMergedBlock]:
    """Read selected variable blocks from ``time_output_merged.txt``.

    Parameters
    ----------
    block_filenames
        Exact embedded filenames, e.g. ``timeCOUT.txt`` and ``timeCPRC.txt``.
    requested_subids
        Optional output SUBID order. If omitted, the file's native order is
        retained. Reindexing is performed independently for each block and
        therefore also validates spatial consistency.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    requested_names = tuple(dict.fromkeys(str(name) for name in block_filenames))
    requested_set = set(requested_names)
    if not requested_names:
        raise ValueError("At least one merged block must be requested.")

    result: dict[str, HypeMergedBlock] = {}
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        iterator = iter(stream)
        for line in iterator:
            start = _START_RE.match(line.strip())
            if not start:
                continue
            filename = start.group("name")
            wanted = filename in requested_set

            try:
                metadata_line = next(iterator)
            except StopIteration as exc:
                raise ValueError(
                    f"Unexpected EOF after start marker for {filename} in {path}."
                ) from exc
            metadata = (
                _parse_metadata_line(metadata_line)
                if metadata_line.startswith("!!")
                else HypeTimeMetadata()
            )
            if not metadata_line.startswith("!!"):
                header_line = metadata_line
            else:
                try:
                    header_line = next(iterator)
                except StopIteration as exc:
                    raise ValueError(
                        f"Unexpected EOF before header for {filename} in {path}."
                    ) from exc

            if wanted:
                date_column, subids = _parse_header(header_line, path, filename)
                if date_column.strip().upper() != "DATE":
                    raise ValueError(
                        f"Expected DATE as first column in block {filename} of {path}; "
                        f"found {date_column!r}."
                    )
            else:
                subids = np.empty(0, dtype=np.int64)

            periods: list[pd.Period] = []
            rows: list[np.ndarray] = []
            for data_line in iterator:
                end = _END_RE.match(data_line.strip())
                if end:
                    if end.group("name") != filename:
                        raise ValueError(
                            f"Mismatched end marker {end.group('name')} for block "
                            f"{filename} in {path}."
                        )
                    break
                if not data_line.strip():
                    continue
                if wanted:
                    period, values = _parse_values_row(
                        data_line,
                        n_subids=len(subids),
                        path=path,
                        filename=filename,
                        missing_value=missing_value,
                    )
                    periods.append(period)
                    rows.append(values)
            else:
                raise ValueError(f"Missing end marker for block {filename} in {path}.")

            if not wanted:
                continue
            if not rows:
                raise ValueError(f"Requested block {filename} in {path} contains no data rows.")
            period_index = pd.PeriodIndex(periods, freq="M")
            if period_index.has_duplicates:
                raise ValueError(f"Duplicate forecast months in block {filename} of {path}.")
            if not period_index.is_monotonic_increasing:
                raise ValueError(
                    f"Forecast months are not increasing in block {filename} of {path}."
                )
            matrix = np.stack(rows, axis=0)
            out_subids, matrix = _reindex_values(
                matrix,
                subids,
                requested_subids,
                path=path,
                filename=filename,
            )
            result[filename] = HypeMergedBlock(
                filename=filename,
                metadata=metadata,
                valid_time=period_index,
                subids=out_subids,
                values=matrix,
            )

    missing_blocks = [name for name in requested_names if name not in result]
    if missing_blocks:
        raise ValueError(f"Merged HYPE file {path} lacks requested block(s): {missing_blocks}")
    return result


def validate_merged_forecast_blocks(
    blocks: Mapping[str, HypeMergedBlock],
    *,
    init_period: pd.Period,
    forecast_length_months: int,
    expected_variables: Mapping[str, str] | None = None,
) -> pd.PeriodIndex:
    """Validate common valid times, monthly timestep, metadata and forecast length."""
    if forecast_length_months < 1:
        raise ValueError("forecast_length_months must be at least 1.")
    if not blocks:
        raise ValueError("No forecast blocks were supplied for validation.")

    first = next(iter(blocks.values()))
    valid_time = first.valid_time
    expected_time = pd.period_range(init_period, periods=forecast_length_months, freq="M")
    if not valid_time.equals(expected_time):
        raise ValueError(
            f"Forecast valid months in {first.filename} are "
            f"{valid_time.astype(str).tolist()}, expected {expected_time.astype(str).tolist()} "
            f"for initialization {init_period}."
        )

    for filename, block in blocks.items():
        if not block.valid_time.equals(valid_time):
            raise ValueError(
                "Forecast blocks in one merged file have inconsistent valid months: "
                f"{filename}."
            )
        if not np.array_equal(block.subids, first.subids):
            raise ValueError(
                "Forecast blocks in one merged file have inconsistent SUBID order: "
                f"{filename}."
            )
        if block.metadata.timestep and block.metadata.timestep.lower() != "month":
            raise ValueError(
                f"Expected monthly HYPE forecast block {filename}; found timestep "
                f"{block.metadata.timestep!r}."
            )
        if expected_variables and filename in expected_variables and block.metadata.variable:
            expected = expected_variables[filename].lower()
            if block.metadata.variable.lower() != expected:
                raise ValueError(
                    f"Expected variable {expected!r} in block {filename}; found "
                    f"{block.metadata.variable!r}."
                )
    return valid_time
