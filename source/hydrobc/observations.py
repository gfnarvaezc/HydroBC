"""Observation ingestion, quality control and canonical products.

This module is deliberately independent of any specific gauge database. The
currently operational path reads HYPE-style Qobs matrices that are already
indexed by SUBID. A separate mapping module can create station-to-SUBID tables
for generic gauge databases when remapping is required.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from hydrobc.signatures import SignatureConfig, compute_simulated_signatures
from hydrobc.sources.hype.geodata import HypeGeoData
from hydrobc.sources.hype.qobs import inspect_hype_qobs_file, read_hype_qobs_matrix
from hydrobc.topology import RiverTopology


@dataclass(frozen=True)
class ObservationBuildDiagnostics:
    """Compact diagnostics written to the Phase-3 QC report."""

    source_path: str
    source_subids: int
    model_subids: int
    matched_stations: int
    source_rows: int
    first_date: str | None
    last_date: str | None
    calendar_days_spanned: int
    missing_calendar_dates: int
    source_date_coverage_fraction: float
    negative_values_removed: int
    stations_no_valid_data: int
    stations_constant: int
    stations_retained: int
    monthly_records: int
    monthly_completeness: float
    evaluation_start: str
    evaluation_end: str
    min_valid_years_by_calendar_month: int
    valid_evaluation_station_month_pairs: int
    area_metadata_stations: int
    area_model_proxy_stations: int


def _load_observed_area_metadata(path: str | Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        table = pd.read_parquet(path)
    else:
        table = pd.read_csv(path)
    required = {"subid", "area_obs_km2"}
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"Observed-area metadata is missing columns: {missing}")
    table = table.loc[:, ["subid", "area_obs_km2"]].copy()
    table["subid"] = pd.to_numeric(table["subid"], errors="raise").astype("int64")
    table["area_obs_km2"] = pd.to_numeric(table["area_obs_km2"], errors="coerce")
    if table["subid"].duplicated().any():
        dup = table.loc[table["subid"].duplicated(), "subid"].tolist()[:10]
        raise ValueError(f"Observed-area metadata contains duplicate SUBIDs: {dup}")
    invalid = (~np.isfinite(table["area_obs_km2"])) | (table["area_obs_km2"] <= 0)
    if invalid.any():
        bad = table.loc[invalid, "subid"].tolist()[:10]
        raise ValueError(f"Observed-area metadata contains invalid areas for SUBIDs: {bad}")
    return table


def _station_areas(
    station_subids: np.ndarray,
    geodata: HypeGeoData,
    topology: RiverTopology,
    observed_area_metadata: pd.DataFrame | None,
    *,
    allow_model_area_proxy: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return model area, observation area, proxy flag and area mismatch."""
    table = geodata.table
    local_area = table["AREA"].to_numpy(dtype=np.float64)
    model_area_all = topology.accumulate(local_area) / 1.0e6
    model_lookup = {
        int(subid): float(area)
        for subid, area in zip(table["SUBID"].to_numpy(dtype=np.int64), model_area_all, strict=True)
    }
    area_model = np.asarray([model_lookup[int(value)] for value in station_subids], dtype=np.float64)
    area_obs = np.full(len(station_subids), np.nan, dtype=np.float64)
    proxy = np.zeros(len(station_subids), dtype=bool)

    if observed_area_metadata is not None:
        obs_lookup = observed_area_metadata.set_index("subid")["area_obs_km2"].to_dict()
        for i, subid in enumerate(station_subids):
            value = obs_lookup.get(int(subid))
            if value is not None and np.isfinite(value) and value > 0:
                area_obs[i] = float(value)

    missing = ~np.isfinite(area_obs)
    if missing.any():
        if not allow_model_area_proxy:
            examples = station_subids[missing][:10].tolist()
            raise ValueError(
                "Observed drainage area is unavailable for some stations and "
                "allow_model_area_proxy=false. Examples: " + str(examples)
            )
        area_obs[missing] = area_model[missing]
        proxy[missing] = True

    area_error = np.full(len(station_subids), np.nan, dtype=np.float64)
    true_obs = ~proxy
    area_error[true_obs] = (
        np.abs(area_model[true_obs] - area_obs[true_obs]) / area_obs[true_obs]
    )
    return area_model, area_obs, proxy, area_error


def _detect_constant_stations(
    q: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect constant records from temporal first differences.

    Missing observations are removed before calculating the temporal derivative.
    A station is constant only when it has at least two finite observations and
    every finite-to-finite change is numerically zero under the configured
    tolerances.
    """
    nstation = q.shape[1]
    no_valid = np.zeros(nstation, dtype=bool)
    constant = np.zeros(nstation, dtype=bool)
    for j in range(nstation):
        values = q[:, j]
        values = values[np.isfinite(values)]
        if values.size == 0:
            no_valid[j] = True
            continue
        if values.size < 2:
            continue
        delta = np.diff(values)
        constant[j] = bool(
            np.all(np.isclose(delta, 0.0, atol=atol, rtol=rtol, equal_nan=False))
        )
    return no_valid, constant


def _monthly_qc(
    dates: pd.DatetimeIndex,
    q: np.ndarray,
    *,
    station_eligible: np.ndarray,
    min_daily_fraction: float,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not 0 < min_daily_fraction <= 1:
        raise ValueError("min_daily_fraction must be in (0, 1].")
    if len(dates) == 0:
        return (
            pd.DatetimeIndex([]),
            np.empty((0, q.shape[1]), dtype=np.float32),
            np.empty((0, q.shape[1]), dtype=np.int16),
            np.empty((0, q.shape[1]), dtype=np.float32),
            np.empty((0, q.shape[1]), dtype=bool),
        )

    periods = pd.period_range(dates.min().to_period("M"), dates.max().to_period("M"), freq="M")
    lookup = {period: i for i, period in enumerate(periods)}
    sums = np.zeros((len(periods), q.shape[1]), dtype=np.float64)
    counts = np.zeros((len(periods), q.shape[1]), dtype=np.int32)

    source_periods = dates.to_period("M")
    for period in source_periods.unique():
        position = lookup[period]
        block = q[source_periods == period]
        valid = np.isfinite(block)
        sums[position] = np.nansum(block, axis=0, dtype=np.float64)
        counts[position] = valid.sum(axis=0, dtype=np.int32)

    expected = np.asarray([period.days_in_month for period in periods], dtype=np.float64)
    fraction = counts / expected[:, None]
    valid_month = (fraction >= min_daily_fraction) & station_eligible[None, :]
    means = np.divide(
        sums,
        counts,
        out=np.full_like(sums, np.nan, dtype=np.float64),
        where=counts > 0,
    )
    means[~valid_month] = np.nan
    return (
        periods.to_timestamp(),
        means.astype(np.float32),
        counts.astype(np.int16),
        fraction.astype(np.float32),
        valid_month,
    )


def _evaluation_mask(
    monthly_time: pd.DatetimeIndex,
    monthly_valid: np.ndarray,
    *,
    start_year: int,
    end_year: int,
    min_valid_years: int,
) -> tuple[np.ndarray, np.ndarray]:
    if min_valid_years < 1:
        raise ValueError("min_valid_years must be >= 1.")
    counts = np.zeros((12, monthly_valid.shape[1]), dtype=np.int16)
    in_period = (monthly_time.year >= start_year) & (monthly_time.year <= end_year)
    for month in range(1, 13):
        mask = in_period & (monthly_time.month == month)
        if mask.any():
            counts[month - 1] = monthly_valid[mask].sum(axis=0).astype(np.int16)
    return counts >= min_valid_years, counts


def _complete_daily_period(
    dates: pd.DatetimeIndex,
    q: np.ndarray,
    *,
    start_year: int,
    end_year: int,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Reindex observations to a complete daily calendar for signature QC."""
    full_dates = pd.date_range(
        pd.Timestamp(start_year, 1, 1),
        pd.Timestamp(end_year, 12, 31),
        freq="D",
    )
    out = np.full((len(full_dates), q.shape[1]), np.nan, dtype=np.float32)
    if len(dates) == 0:
        return full_dates, out
    keep = (dates.year >= start_year) & (dates.year <= end_year)
    if not keep.any():
        return full_dates, out
    source_dates = dates[keep]
    positions = full_dates.get_indexer(source_dates)
    if (positions < 0).any():
        raise RuntimeError("Failed to align observation dates to evaluation calendar.")
    out[positions] = q[keep]
    return full_dates, out


def build_premapped_observation_products(
    qobs_path: str | Path,
    geodata: HypeGeoData,
    topology: RiverTopology,
    *,
    observed_area_path: str | Path | None = None,
    allow_model_area_proxy: bool = True,
    missing_value: float = -9999.0,
    chunksize: int = 64,
    monthly_completeness: float = 0.75,
    min_valid_years_by_calendar_month: int = 5,
    constant_diff_atol: float = 1.0e-12,
    constant_diff_rtol: float = 1.0e-10,
    evaluation_start_year: int = 1990,
    evaluation_end_year: int = 2022,
    signature_config: SignatureConfig | None = None,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset, ObservationBuildDiagnostics]:
    """Build canonical Phase-3 products from a pre-mapped HYPE Qobs file."""
    info = inspect_hype_qobs_file(qobs_path)
    model_subids = geodata.table["SUBID"].to_numpy(dtype=np.int64)
    model_set = set(model_subids.tolist())
    station_subids = np.asarray(
        [int(value) for value in info.subids if int(value) in model_set], dtype=np.int64
    )
    if station_subids.size == 0:
        raise ValueError("Qobs and GeoData have no SUBIDs in common.")

    dates, q_raw = read_hype_qobs_matrix(
        qobs_path,
        subids=station_subids,
        chunksize=chunksize,
        missing_value=missing_value,
    )
    q = q_raw.astype(np.float32, copy=True)
    negative = np.isfinite(q) & (q < 0)
    n_negative = int(negative.sum())
    q[negative] = np.nan

    no_valid, constant = _detect_constant_stations(
        q,
        atol=constant_diff_atol,
        rtol=constant_diff_rtol,
    )
    station_eligible = ~(no_valid | constant)

    area_metadata = _load_observed_area_metadata(observed_area_path)
    area_model, area_obs, area_proxy, area_error = _station_areas(
        station_subids,
        geodata,
        topology,
        area_metadata,
        allow_model_area_proxy=allow_model_area_proxy,
    )

    monthly_time, monthly_q, monthly_count, monthly_fraction, monthly_valid = _monthly_qc(
        dates,
        q,
        station_eligible=station_eligible,
        min_daily_fraction=monthly_completeness,
    )
    eval_mask, eval_year_count = _evaluation_mask(
        monthly_time,
        monthly_valid,
        start_year=evaluation_start_year,
        end_year=evaluation_end_year,
        min_valid_years=min_valid_years_by_calendar_month,
    )

    network_lookup = {
        int(subid): int(network)
        for subid, network in zip(topology.subid, topology.network_id, strict=True)
    }
    station_network = np.asarray(
        [network_lookup[int(value)] for value in station_subids], dtype=np.int64
    )
    station_index = np.arange(len(station_subids), dtype=np.int32)

    common_station_vars = {
        "subid": ("station", station_subids),
        "network_id": ("station", station_network),
        "area_model_km2": ("station", area_model.astype(np.float32)),
        "area_obs_km2": ("station", area_obs.astype(np.float32)),
        "area_obs_is_model_proxy": ("station", area_proxy.astype(np.int8)),
        "area_relative_error": ("station", area_error.astype(np.float32)),
        "station_no_valid_data": ("station", no_valid.astype(np.int8)),
        "station_constant": ("station", constant.astype(np.int8)),
        "station_eligible": ("station", station_eligible.astype(np.int8)),
    }

    daily_ds = xr.Dataset(
        data_vars={
            "qobs_m3s": (("time", "station"), q),
            **common_station_vars,
        },
        coords={"time": dates.values, "station": station_index},
    )
    daily_ds.attrs.update(
        {
            "title": "Quality-controlled daily observed streamflow",
            "source_format": "HYPE-style pre-mapped Qobs matrix",
            "missing_dates_policy": "Allowed; missing calendar days remain absent from daily source coordinate.",
            "negative_flow_policy": "Finite Q < 0 is converted to NaN.",
            "constant_station_policy": (
                "Stations whose finite temporal first differences are all numerically zero are "
                "flagged and excluded from monthly targets/signatures."
            ),
            "area_obs_policy": (
                "Observed area metadata is used when supplied; otherwise area_model_km2 is used "
                "as an explicit temporary proxy when allow_model_area_proxy=true."
            ),
        }
    )
    daily_ds["qobs_m3s"].attrs.update(units="m3/s", long_name="Observed daily discharge")
    daily_ds["area_model_km2"].attrs["units"] = "km2"
    daily_ds["area_obs_km2"].attrs["units"] = "km2"
    daily_ds["area_relative_error"].attrs.update(
        units="1",
        note="NaN when area_obs_km2 is the model-area proxy; not an ML predictor.",
    )

    monthly_specific = (
        monthly_q.astype(np.float64) * 86.4 / area_obs[None, :]
    ).astype(np.float32)
    monthly_ds = xr.Dataset(
        data_vars={
            "qobs_monthly_m3s": (("time", "station"), monthly_q),
            "qobs_specific_mmday": (("time", "station"), monthly_specific),
            "valid_day_count": (("time", "station"), monthly_count),
            "valid_day_fraction": (("time", "station"), monthly_fraction),
            "monthly_valid": (("time", "station"), monthly_valid.astype(np.int8)),
            "evaluation_valid_years": (
                ("calendar_month", "station"), eval_year_count.astype(np.int16)
            ),
            "evaluation_mask": (("calendar_month", "station"), eval_mask.astype(np.int8)),
            **common_station_vars,
        },
        coords={
            "time": monthly_time.values,
            "calendar_month": np.arange(1, 13, dtype=np.int8),
            "station": station_index,
        },
    )
    monthly_ds.attrs.update(
        {
            "title": "Monthly observed streamflow targets and evaluation mask",
            "monthly_completeness_threshold": monthly_completeness,
            "evaluation_period": f"{evaluation_start_year}-01-01/{evaluation_end_year}-12-31",
            "minimum_valid_years_by_calendar_month": min_valid_years_by_calendar_month,
            "specific_discharge_definition": "qobs_specific_mmday = qobs_monthly_m3s * 86.4 / area_obs_km2",
        }
    )
    monthly_ds["qobs_monthly_m3s"].attrs["units"] = "m3/s"
    monthly_ds["qobs_specific_mmday"].attrs["units"] = "mm/day"
    monthly_ds["valid_day_fraction"].attrs["units"] = "1"

    # Observed hydrological signatures are evaluated on a complete daily calendar
    # over the same requested analysis period. This prevents missing source dates
    # from artificially inflating annual completeness.
    signature_dates, signature_q = _complete_daily_period(
        dates,
        q,
        start_year=evaluation_start_year,
        end_year=evaluation_end_year,
    )
    signature_q[:, ~station_eligible] = np.nan
    q_specific_daily = (
        signature_q.astype(np.float64) * 86.4 / area_obs[None, :]
    ).astype(np.float32)
    signature_ds = compute_simulated_signatures(
        q_specific_daily,
        signature_dates,
        station_subids,
        precipitation_annual_mm=None,
        precipitation_years=None,
        config=signature_config,
    )
    signature_ds = signature_ds.rename({"subid": "station"})
    signature_ds = signature_ds.assign_coords(station=station_index)
    signature_ds["subid"] = ("station", station_subids)
    signature_ds["area_obs_km2"] = ("station", area_obs.astype(np.float32))
    signature_ds["area_obs_is_model_proxy"] = ("station", area_proxy.astype(np.int8))
    signature_ds.attrs.update(
        {
            "title": "Hydrological signatures from observed streamflow",
            "period": f"{evaluation_start_year}-01-01/{evaluation_end_year}-12-31",
            "streamflow_input": "daily observed specific discharge using area_obs_km2",
            "RC_EQP_note": (
                "RC and EQP are NaN because no observed precipitation source is supplied by the "
                "HYPE-style Qobs file. They can be populated by a future observation adapter."
            ),
        }
    )

    if len(dates):
        calendar_days_spanned = int((dates.max() - dates.min()).days + 1)
        missing_calendar_dates = calendar_days_spanned - len(dates)
        source_date_coverage_fraction = len(dates) / calendar_days_spanned
    else:
        calendar_days_spanned = 0
        missing_calendar_dates = 0
        source_date_coverage_fraction = float("nan")

    diagnostics = ObservationBuildDiagnostics(
        source_path=str(Path(qobs_path)),
        source_subids=int(len(info.subids)),
        model_subids=int(len(model_subids)),
        matched_stations=int(len(station_subids)),
        source_rows=int(len(dates)),
        first_date=None if len(dates) == 0 else str(dates.min().date()),
        last_date=None if len(dates) == 0 else str(dates.max().date()),
        calendar_days_spanned=calendar_days_spanned,
        missing_calendar_dates=missing_calendar_dates,
        source_date_coverage_fraction=float(source_date_coverage_fraction),
        negative_values_removed=n_negative,
        stations_no_valid_data=int(no_valid.sum()),
        stations_constant=int(constant.sum()),
        stations_retained=int(station_eligible.sum()),
        monthly_records=int(len(monthly_time)),
        monthly_completeness=float(monthly_completeness),
        evaluation_start=f"{evaluation_start_year}-01-01",
        evaluation_end=f"{evaluation_end_year}-12-31",
        min_valid_years_by_calendar_month=int(min_valid_years_by_calendar_month),
        valid_evaluation_station_month_pairs=int(eval_mask.sum()),
        area_metadata_stations=int((~area_proxy).sum()),
        area_model_proxy_stations=int(area_proxy.sum()),
    )
    return daily_ds, monthly_ds, signature_ds, diagnostics
