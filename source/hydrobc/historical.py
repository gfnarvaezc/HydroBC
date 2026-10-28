"""WW-HYPE historical-simulation processing for HydroBC predictors.

This module converts daily HYPE time-output text files into three compact,
model-independent products:

1. monthly basin-aggregated historical variables;
2. basin hydro-climatic descriptors and hydrological signatures;
3. initialization-state predictors for each monthly hindcast initialization.

Daily HYPE text files are processed in chunks. Only daily COUT is retained in
memory for the signature calculation; the other variables are reduced to
monthly products while streaming.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import xarray as xr

from hydrobc.signatures import SignatureConfig, compute_simulated_signatures
from hydrobc.sources.hype.geodata import HypeGeoData
from hydrobc.sources.hype.time_series import (
    HypeTimeFileInfo,
    inspect_hype_time_file,
    iter_hype_time_chunks,
    validate_hype_time_file,
)
from hydrobc.topology import RiverTopology


@dataclass(frozen=True)
class HistoricalVariableSpec:
    """How one HYPE daily output variable is transformed for HydroBC."""

    key: str
    hype_id: str
    filename: str
    temporal_aggregation: str  # "sum" or "mean"
    spatial_aggregation: str  # "area_weighted" or "direct"
    canonical_name: str
    expected_unit: str | None = None
    is_initial_state: bool = False


DEFAULT_HISTORICAL_SPECS: tuple[HistoricalVariableSpec, ...] = (
    HistoricalVariableSpec(
        key="precipitation",
        hype_id="CPRC",
        filename="timeCPRC.txt",
        temporal_aggregation="sum",
        spatial_aggregation="area_weighted",
        canonical_name="precipitation",
        expected_unit="mm/[period]",
    ),
    HistoricalVariableSpec(
        key="potential_evapotranspiration",
        hype_id="EPOT",
        filename="timeEPOT.txt",
        temporal_aggregation="sum",
        spatial_aggregation="area_weighted",
        canonical_name="potential_evapotranspiration",
        expected_unit="mm/[period]",
    ),
    HistoricalVariableSpec(
        key="actual_evapotranspiration",
        hype_id="EVAP",
        filename="timeEVAP.txt",
        temporal_aggregation="sum",
        spatial_aggregation="area_weighted",
        canonical_name="actual_evapotranspiration",
        expected_unit="mm/[period]",
    ),
    HistoricalVariableSpec(
        key="temperature",
        hype_id="CTMP",
        filename="timeCTMP.txt",
        temporal_aggregation="mean",
        spatial_aggregation="area_weighted",
        canonical_name="air_temperature",
        expected_unit="°C",
    ),
    HistoricalVariableSpec(
        key="streamflow",
        hype_id="COUT",
        filename="timeCOUT.txt",
        temporal_aggregation="mean",
        spatial_aggregation="direct",
        canonical_name="streamflow",
        expected_unit="m3/s",
    ),
    HistoricalVariableSpec(
        key="snow_water_equivalent",
        hype_id="SNOW",
        filename="timeSNOW.txt",
        temporal_aggregation="mean",
        spatial_aggregation="area_weighted",
        canonical_name="snow_water_equivalent",
        expected_unit="mm",
        is_initial_state=True,
    ),
    HistoricalVariableSpec(
        key="soil_moisture",
        hype_id="SOIM",
        filename="timeSOIM.txt",
        temporal_aggregation="mean",
        spatial_aggregation="area_weighted",
        canonical_name="soil_moisture",
        expected_unit="mm",
        is_initial_state=True,
    ),
)


@dataclass(frozen=True)
class VariableDiagnostics:
    """QC summary for one historical HYPE variable."""

    path: str
    hype_variable: str
    source_unit: str | None
    first_date: str | None
    last_date: str | None
    n_days: int
    missing_fraction: float
    n_initial_exact_missing: int = 0
    n_initial_prev7_missing: int = 0
    n_initial_prev30_missing: int = 0
    n_initial_prevmonth_missing: int = 0
    n_incomplete_month_cells: int = 0


@dataclass(frozen=True)
class HistoricalBuildDiagnostics:
    """Container for Phase-2 quality-control information."""

    variables: dict[str, VariableDiagnostics]
    climatology_start: str
    climatology_end: str
    n_months: int
    n_initializations: int
    descriptor_summary: dict[str, dict[str, float | int]]


def _safe_nanmean_axis0(values: np.ndarray) -> np.ndarray:
    """Column-wise nanmean without warnings for all-NaN columns."""
    arr = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(arr)
    count = valid.sum(axis=0)
    total = np.where(valid, arr, 0.0).sum(axis=0)
    return np.divide(
        total,
        count,
        out=np.full(arr.shape[1], np.nan, dtype=np.float64),
        where=count > 0,
    )


def _summarize_descriptors(dataset: xr.Dataset) -> dict[str, dict[str, float | int]]:
    """Return compact finite-coverage and distribution diagnostics for 1-D descriptors."""
    summary: dict[str, dict[str, float | int]] = {}
    for name, data in dataset.data_vars.items():
        if data.ndim != 1 or data.dims != ("subid",):
            continue
        values = np.asarray(data.values)
        if not np.issubdtype(values.dtype, np.number):
            continue
        finite = np.isfinite(values)
        n_total = int(values.size)
        n_finite = int(finite.sum())
        item: dict[str, float | int] = {
            "n_total": n_total,
            "n_finite": n_finite,
            "finite_fraction": float(n_finite / n_total) if n_total else float("nan"),
        }
        if n_finite:
            valid = values[finite].astype(np.float64)
            item.update(
                min=float(np.min(valid)),
                p01=float(np.quantile(valid, 0.01)),
                median=float(np.median(valid)),
                p99=float(np.quantile(valid, 0.99)),
                max=float(np.max(valid)),
            )
        summary[name] = item
    return summary


def _initialization_dates(start_year: int, end_year: int, day: int = 1) -> pd.DatetimeIndex:
    if not 1 <= day <= 28:
        raise ValueError("initialization_day must be between 1 and 28 for all-month portability.")
    values = [
        pd.Timestamp(year=year, month=month, day=day)
        for year in range(start_year, end_year + 1)
        for month in range(1, 13)
    ]
    return pd.DatetimeIndex(values)


def _previous_month_start(date: pd.Timestamp) -> pd.Timestamp:
    return (date.to_period("M") - 1).to_timestamp()


def _spatial_transform(
    values_time_subid: np.ndarray,
    spec: HistoricalVariableSpec,
    topology: RiverTopology,
    local_area_m2: np.ndarray,
) -> np.ndarray:
    if spec.spatial_aggregation == "direct":
        return values_time_subid.astype(np.float32, copy=False)
    if spec.spatial_aggregation != "area_weighted":
        raise ValueError(f"Unknown spatial aggregation: {spec.spatial_aggregation}")
    # RiverTopology uses SUBID as its first dimension, hence the transpose.
    basin = topology.weighted_mean(values_time_subid.T, local_area_m2).T
    return basin.astype(np.float32)


def _monthly_reduce(
    dates: pd.DatetimeIndex,
    basin_values: np.ndarray,
    month_positions: Mapping[pd.Period, int],
    sums: np.ndarray,
    counts: np.ndarray,
) -> None:
    periods = dates.to_period("M")
    for period in periods.unique():
        position = month_positions.get(period)
        if position is None:
            continue
        mask = periods == period
        block = basin_values[mask]
        valid = np.isfinite(block)
        sums[position] += np.nansum(block, axis=0, dtype=np.float64)
        counts[position] += valid.sum(axis=0, dtype=np.int32)


def _finalize_monthly(
    sums: np.ndarray,
    counts: np.ndarray,
    temporal_aggregation: str,
    *,
    expected_days: np.ndarray,
    min_daily_fraction: float,
) -> tuple[np.ndarray, int]:
    if not 0 < min_daily_fraction <= 1:
        raise ValueError("min_daily_fraction must be in (0, 1].")
    if expected_days.shape != (sums.shape[0],):
        raise ValueError("expected_days must contain one value per monthly row.")

    coverage = counts / expected_days[:, None]
    complete = coverage >= min_daily_fraction
    n_incomplete = int((~complete).sum())

    if temporal_aggregation == "sum":
        out = sums.copy()
        out[~complete] = np.nan
        return out.astype(np.float32), n_incomplete
    if temporal_aggregation == "mean":
        out = np.divide(
            sums,
            counts,
            out=np.full_like(sums, np.nan, dtype=np.float64),
            where=counts > 0,
        )
        out[~complete] = np.nan
        return out.astype(np.float32), n_incomplete
    raise ValueError(f"Unknown temporal aggregation: {temporal_aggregation}")


def _window_mean(
    history: deque[tuple[pd.Timestamp, np.ndarray]],
    date: pd.Timestamp,
    ndays: int,
) -> np.ndarray | None:
    start = date - pd.Timedelta(days=ndays)
    vectors = [values for stamp, values in history if start <= stamp < date]
    if len(vectors) != ndays:
        return None
    stacked = np.stack(vectors, axis=0).astype(np.float64, copy=False)
    valid = np.isfinite(stacked)
    count = valid.sum(axis=0)
    total = np.where(valid, stacked, 0.0).sum(axis=0)
    mean = np.divide(
        total,
        count,
        out=np.full(stacked.shape[1], np.nan, dtype=np.float64),
        where=count > 0,
    )
    return mean.astype(np.float32)


def _process_variable(
    path: Path,
    spec: HistoricalVariableSpec,
    *,
    subids: np.ndarray,
    topology: RiverTopology,
    local_area_m2: np.ndarray,
    climatology_start: pd.Timestamp,
    climatology_end: pd.Timestamp,
    initialization_dates: pd.DatetimeIndex,
    initialization_day: int,
    chunksize: int,
    missing_value: float,
    monthly_min_daily_fraction: float,
    require_daily_continuity: bool,
) -> tuple[
    np.ndarray,
    pd.DatetimeIndex,
    dict[str, np.ndarray] | None,
    tuple[pd.DatetimeIndex, np.ndarray] | None,
    VariableDiagnostics,
    HypeTimeFileInfo,
]:
    info = inspect_hype_time_file(path)
    validate_hype_time_file(
        info,
        expected_variable=spec.hype_id,
        expected_timestep="day",
        expected_subids=subids,
    )

    extended_start = climatology_start
    if spec.is_initial_state and len(initialization_dates):
        extended_start = min(
            climatology_start,
            _previous_month_start(initialization_dates[0]),
            initialization_dates[0] - pd.Timedelta(days=30),
        )

    all_months = pd.period_range(
        extended_start.to_period("M"), climatology_end.to_period("M"), freq="M"
    )
    month_positions = {period: i for i, period in enumerate(all_months)}
    monthly_sum = np.zeros((len(all_months), len(subids)), dtype=np.float64)
    monthly_count = np.zeros((len(all_months), len(subids)), dtype=np.int32)

    init_features: dict[str, np.ndarray] | None = None
    init_lookup: dict[pd.Timestamp, int] = {}
    history: deque[tuple[pd.Timestamp, np.ndarray]] = deque(maxlen=30)
    if spec.is_initial_state:
        init_lookup = {stamp.normalize(): i for i, stamp in enumerate(initialization_dates)}
        shape = (len(initialization_dates), len(subids))
        prefix = spec.canonical_name
        init_features = {
            f"{prefix}_init_exact": np.full(shape, np.nan, dtype=np.float32),
            f"{prefix}_prev_7d_mean": np.full(shape, np.nan, dtype=np.float32),
            f"{prefix}_prev_30d_mean": np.full(shape, np.nan, dtype=np.float32),
            f"{prefix}_prev_month_mean": np.full(shape, np.nan, dtype=np.float32),
        }

    daily_dates_parts: list[pd.DatetimeIndex] = []
    daily_values_parts: list[np.ndarray] = []
    retain_daily = spec.hype_id.upper() == "COUT"

    n_days = 0
    n_missing = 0
    n_total = 0
    first_date: pd.Timestamp | None = None
    last_date: pd.Timestamp | None = None
    previous_date: pd.Timestamp | None = None

    for dates, local_values in iter_hype_time_chunks(
        path,
        subids=subids,
        start_date=extended_start,
        end_date=climatology_end,
        chunksize=chunksize,
        missing_value=missing_value,
    ):
        if require_daily_continuity:
            if previous_date is not None and dates[0] != previous_date + pd.Timedelta(days=1):
                raise ValueError(
                    f"Historical HYPE file {path} has a date gap between "
                    f"{previous_date.date()} and {dates[0].date()}."
                )
            if len(dates) > 1:
                gaps = np.diff(dates.values).astype("timedelta64[D]").astype(np.int64)
                if np.any(gaps != 1):
                    bad = int(np.flatnonzero(gaps != 1)[0])
                    raise ValueError(
                        f"Historical HYPE file {path} has a date gap between "
                        f"{dates[bad].date()} and {dates[bad + 1].date()}."
                    )
            previous_date = pd.Timestamp(dates[-1])

        basin_values = _spatial_transform(local_values, spec, topology, local_area_m2)
        _monthly_reduce(dates, basin_values, month_positions, monthly_sum, monthly_count)

        n_days += len(dates)
        n_missing += int(np.isnan(basin_values).sum())
        n_total += int(basin_values.size)
        first_date = dates[0] if first_date is None else min(first_date, dates[0])
        last_date = dates[-1] if last_date is None else max(last_date, dates[-1])

        if retain_daily:
            keep = (dates >= climatology_start) & (dates <= climatology_end)
            if keep.any():
                daily_dates_parts.append(dates[keep])
                daily_values_parts.append(basin_values[keep].astype(np.float32, copy=False))

        if spec.is_initial_state and init_features is not None:
            for stamp, values in zip(dates, basin_values, strict=True):
                stamp = pd.Timestamp(stamp).normalize()
                position = init_lookup.get(stamp)
                if position is not None:
                    init_features[f"{spec.canonical_name}_init_exact"][position] = values
                    mean7 = _window_mean(history, stamp, 7)
                    mean30 = _window_mean(history, stamp, 30)
                    if mean7 is not None:
                        init_features[f"{spec.canonical_name}_prev_7d_mean"][position] = mean7
                    if mean30 is not None:
                        init_features[f"{spec.canonical_name}_prev_30d_mean"][position] = mean30
                history.append((stamp, values.copy()))

    expected_days = np.asarray([period.days_in_month for period in all_months], dtype=np.float64)
    monthly_all, n_incomplete_month_cells = _finalize_monthly(
        monthly_sum,
        monthly_count,
        spec.temporal_aggregation,
        expected_days=expected_days,
        min_daily_fraction=monthly_min_daily_fraction,
    )

    # Previous-calendar-month state is derived from the already completed
    # monthly mean, ensuring no information from the forecast month is used.
    if spec.is_initial_state and init_features is not None:
        for i, init_date in enumerate(initialization_dates):
            previous = init_date.to_period("M") - 1
            position = month_positions.get(previous)
            if position is not None:
                init_features[f"{spec.canonical_name}_prev_month_mean"][i] = (
                    monthly_all[position]
                )

    main_months = pd.period_range(
        climatology_start.to_period("M"), climatology_end.to_period("M"), freq="M"
    )
    main_positions = np.asarray([month_positions[period] for period in main_months], dtype=np.int64)
    monthly_main = monthly_all[main_positions]
    monthly_times = main_months.to_timestamp()

    daily: tuple[pd.DatetimeIndex, np.ndarray] | None = None
    if retain_daily:
        if daily_dates_parts:
            daily = (
                daily_dates_parts[0].append(daily_dates_parts[1:]),
                np.concatenate(daily_values_parts, axis=0),
            )
        else:
            daily = (pd.DatetimeIndex([]), np.empty((0, len(subids)), dtype=np.float32))

    def count_all_missing(name: str) -> int:
        if init_features is None:
            return 0
        return int(np.all(~np.isfinite(init_features[name]), axis=1).sum())

    diagnostics = VariableDiagnostics(
        path=str(path),
        hype_variable=spec.hype_id,
        source_unit=info.metadata.unit,
        first_date=None if first_date is None else str(first_date.date()),
        last_date=None if last_date is None else str(last_date.date()),
        n_days=n_days,
        missing_fraction=(n_missing / n_total if n_total else float("nan")),
        n_initial_exact_missing=(
            count_all_missing(f"{spec.canonical_name}_init_exact")
            if spec.is_initial_state
            else 0
        ),
        n_initial_prev7_missing=(
            count_all_missing(f"{spec.canonical_name}_prev_7d_mean")
            if spec.is_initial_state
            else 0
        ),
        n_initial_prev30_missing=(
            count_all_missing(f"{spec.canonical_name}_prev_30d_mean")
            if spec.is_initial_state
            else 0
        ),
        n_initial_prevmonth_missing=(
            count_all_missing(f"{spec.canonical_name}_prev_month_mean")
            if spec.is_initial_state
            else 0
        ),
        n_incomplete_month_cells=n_incomplete_month_cells,
    )
    return monthly_main, monthly_times, init_features, daily, diagnostics, info


def _annual_flux(monthly: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    """Return calendar-year sums from monthly mm values."""
    time = pd.DatetimeIndex(monthly["time"].values)
    years = np.unique(time.year)
    out = np.full((len(years), monthly.sizes["subid"]), np.nan, dtype=np.float64)
    values = monthly.values.astype(np.float64)
    for iy, year in enumerate(years):
        block = values[time.year == year]
        valid = np.isfinite(block).sum(axis=0) == 12
        sums = np.nansum(block, axis=0)
        out[iy, valid] = sums[valid]
    return years.astype(np.int32), out


def _storage_change_variability(monthly_state: xr.DataArray) -> np.ndarray:
    """Standard deviation of consecutive monthly storage changes (mm/month)."""
    delta = np.diff(monthly_state.values.astype(np.float64), axis=0)
    return np.nanstd(delta, axis=0, ddof=0).astype(np.float32)


def build_historical_products(
    geodata: HypeGeoData,
    topology: RiverTopology,
    historical_dir: str | Path,
    *,
    start_year: int = 1990,
    end_year: int = 2022,
    initialization_day: int = 1,
    chunksize: int = 64,
    missing_value: float = -9999.0,
    monthly_min_daily_fraction: float = 1.0,
    require_daily_continuity: bool = True,
    variable_specs: tuple[HistoricalVariableSpec, ...] = DEFAULT_HISTORICAL_SPECS,
    signature_config: SignatureConfig | None = None,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset, HistoricalBuildDiagnostics]:
    """Build monthly history, static historical descriptors and init states."""
    historical_dir = Path(historical_dir)
    if not historical_dir.exists():
        raise FileNotFoundError(historical_dir)

    climatology_start = pd.Timestamp(year=start_year, month=1, day=1)
    climatology_end = pd.Timestamp(year=end_year, month=12, day=31)
    init_dates = _initialization_dates(start_year, end_year, initialization_day)

    table = geodata.table
    subids = table["SUBID"].to_numpy(dtype=np.int64)
    local_area_m2 = table["AREA"].to_numpy(dtype=np.float64)
    area_model_km2 = topology.accumulate(local_area_m2) / 1.0e6

    monthly_vars: dict[str, tuple[tuple[str, str], np.ndarray]] = {}
    init_vars: dict[str, tuple[tuple[str, str], np.ndarray]] = {}
    diagnostics: dict[str, VariableDiagnostics] = {}
    source_metadata: dict[str, HypeTimeFileInfo] = {}
    cout_daily: tuple[pd.DatetimeIndex, np.ndarray] | None = None
    monthly_times: pd.DatetimeIndex | None = None

    for spec in variable_specs:
        path = historical_dir / spec.filename
        monthly, times, initial, daily, diag, info = _process_variable(
            path,
            spec,
            subids=subids,
            topology=topology,
            local_area_m2=local_area_m2,
            climatology_start=climatology_start,
            climatology_end=climatology_end,
            initialization_dates=init_dates,
            initialization_day=initialization_day,
            chunksize=chunksize,
            missing_value=missing_value,
            monthly_min_daily_fraction=monthly_min_daily_fraction,
            require_daily_continuity=require_daily_continuity,
        )
        if monthly_times is None:
            monthly_times = times
        elif not monthly_times.equals(times):
            raise RuntimeError("Historical variables produced inconsistent monthly coordinates.")
        monthly_vars[spec.canonical_name] = (("time", "subid"), monthly)
        if initial:
            for name, values in initial.items():
                init_vars[name] = (("init_time", "subid"), values)
        if daily is not None:
            cout_daily = daily
        diagnostics[spec.key] = diag
        source_metadata[spec.key] = info

    if monthly_times is None:
        raise RuntimeError("No historical variables were processed.")

    monthly_ds = xr.Dataset(
        data_vars=monthly_vars,
        coords={"time": monthly_times.values, "subid": subids},
    )
    monthly_ds["specific_discharge"] = (
        ("time", "subid"),
        (monthly_ds["streamflow"].values * 86.4 / area_model_km2[None, :]).astype(
            np.float32
        ),
    )
    monthly_ds["area_model_km2"] = ("subid", area_model_km2.astype(np.float32))
    monthly_ds.attrs.update(
        {
            "title": "WW-HYPE monthly historical basin variables",
            "period": f"{start_year}-01-01/{end_year}-12-31",
            "spatial_aggregation": (
                "CPRC, EPOT, EVAP, CTMP, SNOW and SOIM are upstream AREA-weighted means; "
                "COUT is used directly at each SUBID outlet because it already represents upstream flow."
            ),
            "streamflow_normalization": "specific_discharge = COUT[m3/s] * 86.4 / area_model_km2",
            "monthly_min_daily_fraction": monthly_min_daily_fraction,
            "require_daily_continuity": str(require_daily_continuity).lower(),
        }
    )

    # Source-aware units. These canonical monthly units follow HYPE aggregation.
    unit_map = {
        "precipitation": "mm/month",
        "potential_evapotranspiration": "mm/month",
        "actual_evapotranspiration": "mm/month",
        "air_temperature": "degC",
        "streamflow": "m3/s",
        "specific_discharge": "mm/day",
        "snow_water_equivalent": "mm",
        "soil_moisture": "mm",
        "area_model_km2": "km2",
    }
    for name, units in unit_map.items():
        if name in monthly_ds:
            monthly_ds[name].attrs["units"] = units

    init_ds = xr.Dataset(
        data_vars=init_vars,
        coords={"init_time": init_dates.values, "subid": subids},
    )
    init_ds.attrs.update(
        {
            "title": "WW-HYPE historical initialization-state predictors",
            "initialization_day": initialization_day,
            "exact_state_definition": "Daily historical state on init_time.",
            "previous_7d_definition": "Mean of the 7 calendar days immediately before init_time.",
            "previous_30d_definition": "Mean of the 30 calendar days immediately before init_time.",
            "previous_month_definition": "Mean over the complete calendar month preceding init_time.",
            "leakage_policy": "All antecedent-window predictors exclude the initialization day.",
        }
    )
    for name in init_ds.data_vars:
        init_ds[name].attrs["units"] = "mm"

    # Hydro-climatic descriptors.
    p_years, annual_p = _annual_flux(monthly_ds["precipitation"])
    aet_years, annual_aet = _annual_flux(monthly_ds["actual_evapotranspiration"])
    pet_years, annual_pet = _annual_flux(monthly_ds["potential_evapotranspiration"])
    if not (np.array_equal(p_years, aet_years) and np.array_equal(p_years, pet_years)):
        raise RuntimeError("Annual P/AET/PET coordinates are inconsistent.")

    pa = _safe_nanmean_axis0(annual_p)
    aet = _safe_nanmean_axis0(annual_aet)
    pet = _safe_nanmean_axis0(annual_pet)
    eti = np.divide(aet, pa, out=np.full_like(aet, np.nan), where=pa > 0)
    di = np.divide(pet, pa, out=np.full_like(pet, np.nan), where=pa > 0)
    dswe = _storage_change_variability(monthly_ds["snow_water_equivalent"])
    dsm = _storage_change_variability(monthly_ds["soil_moisture"])

    descriptor_ds = xr.Dataset(
        data_vars={
            "Pa": ("subid", pa.astype(np.float32)),
            "AET": ("subid", aet.astype(np.float32)),
            "PET": ("subid", pet.astype(np.float32)),
            "ETI": ("subid", eti.astype(np.float32)),
            "DI": ("subid", di.astype(np.float32)),
            "DSWE": ("subid", dswe.astype(np.float32)),
            "DSM": ("subid", dsm.astype(np.float32)),
        },
        coords={"subid": subids},
    )
    descriptor_ds["Pa"].attrs.update(units="mm/year", long_name="Annual mean precipitation")
    descriptor_ds["AET"].attrs.update(
        units="mm/year", long_name="Actual annual mean evapotranspiration"
    )
    descriptor_ds["PET"].attrs.update(
        units="mm/year", long_name="Potential annual mean evapotranspiration"
    )
    descriptor_ds["ETI"].attrs.update(units="1", long_name="Evaporative index AET/Pa")
    descriptor_ds["DI"].attrs.update(units="1", long_name="Dryness index PET/Pa")
    descriptor_ds["DSWE"].attrs.update(
        units="mm/month",
        long_name="Snow-water-equivalent monthly-change variability",
        definition="population standard deviation of consecutive monthly mean SWE changes",
    )
    descriptor_ds["DSM"].attrs.update(
        units="mm/month",
        long_name="Soil-moisture monthly-change variability",
        definition="population standard deviation of consecutive monthly mean soil-moisture changes",
    )

    if cout_daily is None or len(cout_daily[0]) == 0:
        raise RuntimeError("Daily COUT is required for hydrological signatures but was not retained.")
    cout_dates, cout_m3s = cout_daily
    q_specific = (
        cout_m3s.astype(np.float64) * 86.4 / area_model_km2[None, :]
    ).astype(np.float32)
    signature_ds = compute_simulated_signatures(
        q_specific,
        cout_dates,
        subids,
        precipitation_annual_mm=annual_p,
        precipitation_years=p_years,
        config=signature_config,
    )
    descriptor_ds = xr.merge([descriptor_ds, signature_ds], compat="override")
    descriptor_ds.attrs.update(
        {
            "title": "WW-HYPE historical basin descriptors",
            "period": f"{start_year}-01-01/{end_year}-12-31",
            "storage_change_definition": (
                "DSWE and DSM use the standard deviation of consecutive monthly storage changes."
            ),
        }
    )

    qc = HistoricalBuildDiagnostics(
        variables=diagnostics,
        climatology_start=str(climatology_start.date()),
        climatology_end=str(climatology_end.date()),
        n_months=len(monthly_times),
        n_initializations=len(init_dates),
        descriptor_summary=_summarize_descriptors(descriptor_ds),
    )
    return monthly_ds, descriptor_ds, init_ds, qc


def write_netcdf4(dataset: xr.Dataset, path: str | Path, *, complevel: int = 4) -> None:
    """Write a compressed NetCDF4 scientific product with a safe fallback."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding: dict[str, dict[str, object]] = {}
    for name, array in dataset.data_vars.items():
        if np.issubdtype(array.dtype, np.floating):
            encoding[name] = {"dtype": "float32"}
        elif np.issubdtype(array.dtype, np.integer):
            encoding[name] = {}
    try:
        import netCDF4  # noqa: F401

        for name in encoding:
            encoding[name].update({"zlib": True, "complevel": complevel, "shuffle": True})
        dataset.to_netcdf(path, engine="netcdf4", encoding=encoding)
    except ImportError:
        # netCDF4 is part of the Freja environment. The scipy fallback keeps
        # development/test environments functional.
        fallback = {
            name: {key: value for key, value in settings.items() if key == "dtype"}
            for name, settings in encoding.items()
        }
        dataset.to_netcdf(path, engine="scipy", encoding=fallback)
