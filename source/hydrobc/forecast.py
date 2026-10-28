"""Phase 4: WW-HYPE seasonal hindcast ingestion and canonical forecast products.

The production path is intentionally streaming. A complete WW-HYPE continent
contains thousands of ``time_output_merged.txt`` files; HydroBC processes one
initialization/member at a time, writes member-level data incrementally to
NetCDF4, and accumulates the selected-member ensemble mean in memory only for
that initialization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from hydrobc.sources.hype.geodata import HypeGeoData
from hydrobc.sources.hype.merged_output import (
    read_hype_merged_blocks,
    validate_merged_forecast_blocks,
)
from hydrobc.topology import RiverTopology


@dataclass(frozen=True)
class ForecastVariableSpec:
    """Mapping and spatial treatment of one WW-HYPE forecast variable."""

    key: str
    hype_id: str
    filename: str
    canonical_name: str
    spatial_aggregation: str  # area_weighted or direct
    units: str


DEFAULT_FORECAST_SPECS: tuple[ForecastVariableSpec, ...] = (
    ForecastVariableSpec(
        key="precipitation",
        hype_id="CPRC",
        filename="timeCPRC.txt",
        canonical_name="precipitation",
        spatial_aggregation="area_weighted",
        units="mm/month",
    ),
    ForecastVariableSpec(
        key="actual_evapotranspiration",
        hype_id="EVAP",
        filename="timeEVAP.txt",
        canonical_name="actual_evapotranspiration",
        spatial_aggregation="area_weighted",
        units="mm/month",
    ),
    ForecastVariableSpec(
        key="temperature",
        hype_id="CTMP",
        filename="timeCTMP.txt",
        canonical_name="air_temperature",
        spatial_aggregation="area_weighted",
        units="degC",
    ),
    ForecastVariableSpec(
        key="streamflow",
        hype_id="COUT",
        filename="timeCOUT.txt",
        canonical_name="streamflow",
        spatial_aggregation="direct",
        units="m3/s",
    ),
    ForecastVariableSpec(
        key="soil_moisture",
        hype_id="SOIM",
        filename="timeSOIM.txt",
        canonical_name="soil_moisture",
        spatial_aggregation="area_weighted",
        units="mm",
    ),
)


_CANONICAL_FORECAST_VARIABLES: dict[str, tuple[str, str]] = {
    "precipitation": ("precipitation", "mm/month"),
    "potential_evapotranspiration": ("potential_evapotranspiration", "mm/month"),
    "actual_evapotranspiration": ("actual_evapotranspiration", "mm/month"),
    "temperature": ("air_temperature", "degC"),
    "streamflow": ("streamflow", "m3/s"),
    "soil_moisture": ("soil_moisture", "mm"),
    "snow_water_equivalent": ("snow_water_equivalent", "mm"),
    "runoff": ("runoff", "mm/month"),
}


def forecast_specs_from_config(
    forecast_config: Mapping[str, object],
) -> tuple[ForecastVariableSpec, ...]:
    """Build HYPE variable specifications from the YAML forecast section.

    The adapter is therefore not hard-wired to the current five XGBoost dynamic
    predictors. EPOT, SNOW or other registered HYPE variables can be added later
    by editing YAML only.
    """
    variables = forecast_config.get("variables", {})
    if not isinstance(variables, Mapping) or not variables:
        return DEFAULT_FORECAST_SPECS
    spatial = forecast_config.get("spatial_aggregation", {})
    if not isinstance(spatial, Mapping):
        raise ValueError("forecast.spatial_aggregation must be a mapping.")
    area_weighted = {str(v).upper() for v in spatial.get("area_weighted", [])}
    direct = {str(v).upper() for v in spatial.get("direct_at_outlet", [])}

    specs: list[ForecastVariableSpec] = []
    for key, hype_value in variables.items():
        key = str(key)
        hype_id = str(hype_value).upper()
        if key not in _CANONICAL_FORECAST_VARIABLES:
            raise ValueError(
                f"Unknown forecast variable key {key!r}. Register its canonical name "
                "and units first."
            )
        if (hype_id in area_weighted) == (hype_id in direct):
            raise ValueError(
                f"HYPE forecast variable {hype_id} must occur in exactly one "
                "spatial-aggregation group."
            )
        canonical_name, units = _CANONICAL_FORECAST_VARIABLES[key]
        specs.append(
            ForecastVariableSpec(
                key=key,
                hype_id=hype_id,
                filename=f"time{hype_id}.txt",
                canonical_name=canonical_name,
                spatial_aggregation=("area_weighted" if hype_id in area_weighted else "direct"),
                units=units,
            )
        )
    if not any(spec.canonical_name == "streamflow" for spec in specs):
        raise ValueError("Forecast variable configuration must include streamflow/COUT.")
    return tuple(specs)


@dataclass(frozen=True)
class ForecastManifestDiagnostics:
    expected_initializations: int
    discovered_initializations: int
    selected_member_count: int
    min_available_members: int
    max_available_members: int
    initializations_with_extra_members: int
    initializations_with_missing_members: int


@dataclass(frozen=True)
class ForecastBuildDiagnostics:
    continent: str
    n_initializations: int
    n_target_subids: int
    n_selected_members: int
    forecast_length_months: int
    target_scope: str
    member_missing_fraction: dict[str, float]
    ensemble_missing_fraction: dict[str, float]
    manifest: ForecastManifestDiagnostics


def discover_hype_forecast_manifest(
    forecast_root: str | Path,
    continent: str,
    *,
    start_year: int,
    end_year: int,
    member_count: int = 25,
    merged_filename: str = "time_output_merged.txt",
    strict: bool = True,
) -> tuple[pd.DataFrame, ForecastManifestDiagnostics]:
    """Discover WW-HYPE year/month/member files and select the lowest member IDs.

    WW-HYPE stores the member identifier as a numeric directory. The current
    experiment uses 25 members consistently, while later years may contain 51.
    HydroBC therefore selects the lowest ``member_count`` numeric IDs for every
    initialization and records the full available-member count for QC.
    """
    root = Path(forecast_root) / continent
    if not root.exists():
        raise FileNotFoundError(root)
    if member_count < 1:
        raise ValueError("member_count must be at least 1.")

    records: list[dict[str, object]] = []
    available_counts: list[int] = []
    missing_inits = 0
    extra_inits = 0
    expected_initializations = (end_year - start_year + 1) * 12

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            init_time = pd.Timestamp(year=year, month=month, day=1)
            init_dir = root / f"{year:04d}" / f"{month:02d}"
            if not init_dir.exists():
                missing_inits += 1
                if strict:
                    raise FileNotFoundError(
                        f"Missing forecast initialization directory: {init_dir}"
                    )
                continue

            member_dirs: list[tuple[int, Path]] = []
            for entry in init_dir.iterdir():
                if not entry.is_dir():
                    continue
                try:
                    member_id = int(entry.name)
                except ValueError:
                    continue
                member_dirs.append((member_id, entry))
            member_dirs.sort(key=lambda item: item[0])
            available = len(member_dirs)
            available_counts.append(available)
            if available > member_count:
                extra_inits += 1
            if available < member_count:
                missing_inits += 1
                if strict:
                    raise ValueError(
                        f"Initialization {init_time:%Y-%m} has {available} member directories; "
                        f"{member_count} are required."
                    )

            selected = member_dirs[:member_count]
            if not selected:
                continue
            for rank, (member_id, member_dir) in enumerate(selected):
                path = member_dir / merged_filename
                if not path.exists():
                    if strict:
                        raise FileNotFoundError(path)
                    continue
                records.append(
                    {
                        "init_time": init_time,
                        "year": year,
                        "initial_month": month,
                        "member_rank": rank,
                        "member_id": member_id,
                        "available_member_count": available,
                        "path": str(path),
                    }
                )

    if not records:
        raise ValueError(f"No usable forecast member files discovered below {root}")
    manifest = pd.DataFrame.from_records(records).sort_values(
        ["init_time", "member_rank"]
    ).reset_index(drop=True)

    counts_selected = manifest.groupby("init_time").size()
    incomplete_times = counts_selected.index[counts_selected < member_count]
    incomplete_selected = len(incomplete_times)
    if strict and incomplete_selected:
        raise ValueError(
            f"{incomplete_selected} initialization(s) contain fewer than {member_count} usable "
            "time_output_merged files."
        )
    if not strict and incomplete_selected:
        # Debug/incomplete mode skips partial initializations instead of emitting a
        # non-canonical member axis that Phase 5 could accidentally consume.
        manifest = manifest[~manifest["init_time"].isin(incomplete_times)].copy()
        if manifest.empty:
            raise ValueError("No complete selected-member initialization remains in the manifest.")

    diagnostics = ForecastManifestDiagnostics(
        expected_initializations=expected_initializations,
        discovered_initializations=int(manifest["init_time"].nunique()),
        selected_member_count=member_count,
        min_available_members=int(min(available_counts)) if available_counts else 0,
        max_available_members=int(max(available_counts)) if available_counts else 0,
        initializations_with_extra_members=extra_inits,
        initializations_with_missing_members=max(missing_inits, incomplete_selected),
    )
    return manifest, diagnostics


def validate_manifest_calendar(
    manifest: pd.DataFrame,
    *,
    start_year: int,
    end_year: int,
    member_count: int,
) -> None:
    """Validate complete monthly initialization coverage and selected member ranks."""
    expected = pd.date_range(
        f"{start_year:04d}-01-01", f"{end_year:04d}-12-01", freq="MS"
    )
    found = pd.DatetimeIndex(sorted(pd.to_datetime(manifest["init_time"].unique())))
    if not found.equals(expected):
        missing = expected.difference(found)
        extra = found.difference(expected)
        raise ValueError(
            f"Forecast manifest calendar mismatch. Missing={missing.astype(str).tolist()[:10]}, "
            f"extra={extra.astype(str).tolist()[:10]}."
        )
    for init_time, frame in manifest.groupby("init_time"):
        ranks = frame["member_rank"].to_numpy(dtype=int)
        expected_ranks = np.arange(member_count, dtype=int)
        if not np.array_equal(ranks, expected_ranks):
            raise ValueError(
                f"Initialization {pd.Timestamp(init_time):%Y-%m} does not contain canonical "
                f"selected member ranks 0..{member_count - 1}."
            )


def target_subids_from_observations(
    observations_path: str | Path,
    geodata_subids: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Select unique observation-linked SUBIDs in canonical GeoData order."""
    path = Path(observations_path)
    if not path.exists():
        raise FileNotFoundError(path)
    with xr.open_dataset(path) as ds:
        if "subid" not in ds:
            raise ValueError(f"Observation dataset lacks a 'subid' variable: {path}")
        observed = np.asarray(ds["subid"].values, dtype=np.int64)
    observed_set = set(int(value) for value in observed)
    geodata_subids = np.asarray(geodata_subids, dtype=np.int64)
    selected = geodata_subids[np.asarray([int(s) in observed_set for s in geodata_subids])]
    if selected.size == 0:
        raise ValueError(f"No observation SUBIDs from {path} occur in this GeoData domain.")
    return selected


def _target_indices(all_subids: np.ndarray, target_subids: np.ndarray) -> np.ndarray:
    index = {int(subid): i for i, subid in enumerate(all_subids)}
    missing = [int(value) for value in target_subids if int(value) not in index]
    if missing:
        raise ValueError(f"Target SUBIDs absent from GeoData: {missing[:10]}")
    return np.asarray([index[int(value)] for value in target_subids], dtype=np.int64)


def process_hype_forecast_member(
    path: str | Path,
    *,
    init_period: pd.Period,
    geodata: HypeGeoData,
    topology: RiverTopology,
    target_subids: Sequence[int] | np.ndarray,
    forecast_length_months: int = 7,
    variable_specs: tuple[ForecastVariableSpec, ...] = DEFAULT_FORECAST_SPECS,
    missing_value: float = -9999.0,
) -> tuple[pd.PeriodIndex, dict[str, np.ndarray], dict[str, str | None]]:
    """Read and spatially aggregate one member file for selected target basins."""
    all_subids = geodata.table["SUBID"].to_numpy(dtype=np.int64)
    target_subids = np.asarray(target_subids, dtype=np.int64)
    target_idx = _target_indices(all_subids, target_subids)
    local_area_m2 = geodata.table["AREA"].to_numpy(dtype=np.float64)
    area_model_km2_all = topology.accumulate(local_area_m2) / 1.0e6
    area_model_km2 = area_model_km2_all[target_idx]

    block_names = [spec.filename for spec in variable_specs]
    blocks = read_hype_merged_blocks(
        path,
        block_filenames=block_names,
        requested_subids=all_subids,
        missing_value=missing_value,
    )
    valid_time = validate_merged_forecast_blocks(
        blocks,
        init_period=init_period,
        forecast_length_months=forecast_length_months,
        expected_variables={spec.filename: spec.hype_id for spec in variable_specs},
    )

    output: dict[str, np.ndarray] = {}
    units: dict[str, str | None] = {}
    for spec in variable_specs:
        block = blocks[spec.filename]
        local = block.values
        if spec.spatial_aggregation == "area_weighted":
            basin = topology.weighted_mean(local.T, local_area_m2).T
            values = basin[:, target_idx]
        elif spec.spatial_aggregation == "direct":
            values = local[:, target_idx]
        else:
            raise ValueError(f"Unknown spatial aggregation {spec.spatial_aggregation!r}.")
        output[spec.canonical_name] = values.astype(np.float32)
        units[spec.canonical_name] = spec.units

    if "streamflow" not in output:
        raise ValueError("Forecast specifications must include COUT/streamflow.")
    output["specific_discharge"] = (
        output["streamflow"].astype(np.float64) * 86.4 / area_model_km2[None, :]
    ).astype(np.float32)
    units["specific_discharge"] = "mm/day"
    return valid_time, output, units


def load_initial_conditions(
    path: str | Path,
    *,
    init_times: pd.DatetimeIndex,
    target_subids: np.ndarray,
) -> dict[str, np.ndarray]:
    """Read Phase-2 initialization-state variables for Phase-4 target basins."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with xr.open_dataset(path) as ds:
        if "init_time" not in ds.coords or "subid" not in ds.coords:
            raise ValueError(
                f"Initial-condition dataset has no init_time/subid coordinates: {path}"
            )
        available_times = pd.DatetimeIndex(ds["init_time"].values).normalize()
        available_subids = np.asarray(ds["subid"].values, dtype=np.int64)
        time_index = {stamp: i for i, stamp in enumerate(available_times)}
        subid_index = {int(value): i for i, value in enumerate(available_subids)}
        missing_times = [stamp for stamp in init_times if stamp.normalize() not in time_index]
        missing_subids = [int(value) for value in target_subids if int(value) not in subid_index]
        if missing_times:
            raise ValueError(
                f"Initial-condition dataset lacks {len(missing_times)} required "
                "initialization dates. "
                f"Examples: {[str(v.date()) for v in missing_times[:5]]}"
            )
        if missing_subids:
            raise ValueError(
                f"Initial-condition dataset lacks {len(missing_subids)} target SUBIDs. "
                f"Examples: {missing_subids[:10]}"
            )
        ti = np.asarray([time_index[stamp.normalize()] for stamp in init_times], dtype=np.int64)
        si = np.asarray([subid_index[int(value)] for value in target_subids], dtype=np.int64)
        result: dict[str, np.ndarray] = {}
        for name, array in ds.data_vars.items():
            if array.dims != ("init_time", "subid"):
                continue
            values = np.asarray(array.values[np.ix_(ti, si)], dtype=np.float32)
            result[name] = values
    return result


class _ForecastNetCDFWriter:
    """Incremental NetCDF4 writer for member and ensemble-mean forecast products."""

    TIME_UNITS = "days since 1970-01-01 00:00:00"
    CALENDAR = "standard"

    def __init__(
        self,
        member_path: Path,
        mean_path: Path,
        *,
        target_subids: np.ndarray,
        area_model_km2: np.ndarray,
        network_id: np.ndarray,
        member_count: int,
        forecast_length_months: int,
        variable_units: Mapping[str, str | None],
        initial_condition_names: Sequence[str],
        complevel: int = 4,
    ) -> None:
        try:
            import netCDF4
        except ImportError as exc:
            raise RuntimeError(
                "Phase-4 production writing requires netCDF4. It is included in environment.yml."
            ) from exc

        self.netCDF4 = netCDF4
        self.member_path = Path(member_path)
        self.mean_path = Path(mean_path)
        self.member_path.parent.mkdir(parents=True, exist_ok=True)
        self.mean_path.parent.mkdir(parents=True, exist_ok=True)
        self.members = netCDF4.Dataset(self.member_path, "w", format="NETCDF4")
        self.mean = netCDF4.Dataset(self.mean_path, "w", format="NETCDF4")
        self.variable_units = dict(variable_units)
        self.initial_condition_names = tuple(initial_condition_names)
        self._create_common_dimensions(
            self.members,
            target_subids,
            area_model_km2,
            network_id,
            member_count,
            forecast_length_months,
            include_member=True,
        )
        self._create_common_dimensions(
            self.mean,
            target_subids,
            area_model_km2,
            network_id,
            member_count,
            forecast_length_months,
            include_member=False,
        )
        nsub = len(target_subids)
        sub_chunk_member = max(1, min(256, nsub))
        sub_chunk_mean = max(1, min(512, nsub))
        for name, units in self.variable_units.items():
            vm = self.members.createVariable(
                name,
                "f4",
                ("init_time", "lead", "member", "subid"),
                zlib=True,
                complevel=complevel,
                shuffle=True,
                chunksizes=(1, forecast_length_months, 1, sub_chunk_member),
                fill_value=np.float32(np.nan),
            )
            ve = self.mean.createVariable(
                name,
                "f4",
                ("init_time", "lead", "subid"),
                zlib=True,
                complevel=complevel,
                shuffle=True,
                chunksizes=(1, forecast_length_months, sub_chunk_mean),
                fill_value=np.float32(np.nan),
            )
            if units:
                vm.units = units
                ve.units = units
        for name in self.initial_condition_names:
            var = self.mean.createVariable(
                name,
                "f4",
                ("init_time", "subid"),
                zlib=True,
                complevel=complevel,
                shuffle=True,
                chunksizes=(1, sub_chunk_mean),
                fill_value=np.float32(np.nan),
            )
            var.units = "mm"

        self.members.title = "WW-HYPE member-level seasonal hindcasts for HydroBC"
        self.mean.title = "WW-HYPE selected-member ensemble-mean seasonal hindcasts for HydroBC"
        common = (
            "CPRC/EVAP/CTMP/SOIM are upstream AREA-weighted basin means; COUT is direct "
            "at the target SUBID outlet. specific_discharge=COUT*86.4/area_model_km2."
        )
        self.members.spatial_aggregation = common
        self.mean.spatial_aggregation = common

    def _create_common_dimensions(
        self,
        ds,
        target_subids: np.ndarray,
        area_model_km2: np.ndarray,
        network_id: np.ndarray,
        member_count: int,
        forecast_length_months: int,
        *,
        include_member: bool,
    ) -> None:
        ds.createDimension("init_time", None)
        ds.createDimension("lead", forecast_length_months)
        ds.createDimension("subid", len(target_subids))
        if include_member:
            ds.createDimension("member", member_count)
        init_var = ds.createVariable("init_time", "f8", ("init_time",))
        init_var.units = self.TIME_UNITS
        init_var.calendar = self.CALENDAR
        valid = ds.createVariable("valid_time", "f8", ("init_time", "lead"))
        valid.units = self.TIME_UNITS
        valid.calendar = self.CALENDAR
        ds.createVariable("lead", "i1", ("lead",))[:] = np.arange(
            forecast_length_months, dtype=np.int8
        )
        ds.createVariable("subid", "i8", ("subid",))[:] = target_subids
        ds.createVariable("area_model_km2", "f4", ("subid",))[:] = area_model_km2.astype(np.float32)
        ds["area_model_km2"].units = "km2"
        ds.createVariable("network_id", "i8", ("subid",))[:] = network_id
        ds.createVariable("initial_month", "i1", ("init_time",))
        ds.createVariable("initial_month_sin", "f4", ("init_time",))
        ds.createVariable("initial_month_cos", "f4", ("init_time",))
        ds.createVariable("selected_member_count", "i2", ("init_time",))
        if include_member:
            ds.createVariable("member", "i2", ("member",))[:] = np.arange(
                member_count, dtype=np.int16
            )
            ds.createVariable("source_member_id", "i2", ("init_time", "member"))

    def write_time_metadata(
        self,
        init_index: int,
        *,
        init_time: pd.Timestamp,
        valid_time: pd.PeriodIndex,
        source_member_ids: np.ndarray,
    ) -> None:
        init_py = init_time.to_pydatetime()
        valid_py = [period.to_timestamp().to_pydatetime() for period in valid_time]
        init_num = self.netCDF4.date2num(init_py, self.TIME_UNITS, self.CALENDAR)
        valid_num = self.netCDF4.date2num(valid_py, self.TIME_UNITS, self.CALENDAR)
        month = init_time.month
        angle = 2.0 * np.pi * month / 12.0
        for ds in (self.members, self.mean):
            ds["init_time"][init_index] = init_num
            ds["valid_time"][init_index, :] = valid_num
            ds["initial_month"][init_index] = month
            ds["initial_month_sin"][init_index] = np.sin(angle)
            ds["initial_month_cos"][init_index] = np.cos(angle)
            ds["selected_member_count"][init_index] = len(source_member_ids)
        self.members["source_member_id"][init_index, :] = source_member_ids.astype(np.int16)

    def write_member(
        self,
        init_index: int,
        member_rank: int,
        data: Mapping[str, np.ndarray],
    ) -> None:
        for name, values in data.items():
            self.members[name][init_index, :, member_rank, :] = values.astype(np.float32)

    def write_ensemble_mean(
        self,
        init_index: int,
        data: Mapping[str, np.ndarray],
    ) -> None:
        for name, values in data.items():
            self.mean[name][init_index, :, :] = values.astype(np.float32)

    def write_initial_conditions(
        self,
        init_index: int,
        data: Mapping[str, np.ndarray],
    ) -> None:
        for name, values in data.items():
            if name in self.mean.variables:
                self.mean[name][init_index, :] = values.astype(np.float32)

    def sync(self) -> None:
        self.members.sync()
        self.mean.sync()

    def close(self) -> None:
        self.members.close()
        self.mean.close()

    def __enter__(self) -> "_ForecastNetCDFWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def build_hype_forecast_products(
    *,
    forecast_root: str | Path,
    continent: str,
    geodata: HypeGeoData,
    topology: RiverTopology,
    target_subids: np.ndarray,
    member_path: str | Path,
    ensemble_mean_path: str | Path,
    manifest_path: str | Path,
    initial_conditions_path: str | Path | None,
    start_year: int = 1990,
    end_year: int = 2022,
    member_count: int = 25,
    forecast_length_months: int = 7,
    merged_filename: str = "time_output_merged.txt",
    missing_value: float = -9999.0,
    ensemble_min_valid_member_fraction: float = 1.0,
    strict_manifest: bool = True,
    variable_specs: tuple[ForecastVariableSpec, ...] = DEFAULT_FORECAST_SPECS,
    target_scope: str = "observed_subids",
    max_initializations: int | None = None,
) -> ForecastBuildDiagnostics:
    """Build member-level and ensemble-mean NetCDF products from WW-HYPE hindcasts."""
    if not 0 < ensemble_min_valid_member_fraction <= 1:
        raise ValueError("ensemble_min_valid_member_fraction must be in (0, 1].")
    manifest, manifest_diag = discover_hype_forecast_manifest(
        forecast_root,
        continent,
        start_year=start_year,
        end_year=end_year,
        member_count=member_count,
        merged_filename=merged_filename,
        strict=strict_manifest,
    )
    if strict_manifest:
        validate_manifest_calendar(
            manifest,
            start_year=start_year,
            end_year=end_year,
            member_count=member_count,
        )

    init_times = pd.DatetimeIndex(sorted(pd.to_datetime(manifest["init_time"].unique())))
    if max_initializations is not None:
        if max_initializations < 1:
            raise ValueError("max_initializations must be at least 1 when supplied.")
        init_times = init_times[:max_initializations]
        manifest = manifest[manifest["init_time"].isin(init_times)].copy()
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)

    all_subids = geodata.table["SUBID"].to_numpy(dtype=np.int64)
    target_subids = np.asarray(target_subids, dtype=np.int64)
    target_idx = _target_indices(all_subids, target_subids)
    local_area_m2 = geodata.table["AREA"].to_numpy(dtype=np.float64)
    area_model_all = topology.accumulate(local_area_m2) / 1.0e6
    area_model = area_model_all[target_idx]
    network_id = topology.network_id[target_idx]

    initial_conditions: dict[str, np.ndarray] = {}
    if initial_conditions_path is not None:
        initial_conditions = load_initial_conditions(
            initial_conditions_path,
            init_times=init_times,
            target_subids=target_subids,
        )

    # Inspect/process one member first to establish canonical output variables and units.
    first_row = manifest.iloc[0]
    first_init = pd.Timestamp(first_row["init_time"])
    first_valid, first_data, variable_units = process_hype_forecast_member(
        first_row["path"],
        init_period=first_init.to_period("M"),
        geodata=geodata,
        topology=topology,
        target_subids=target_subids,
        forecast_length_months=forecast_length_months,
        variable_specs=variable_specs,
        missing_value=missing_value,
    )

    member_missing = {name: 0 for name in first_data}
    member_total = {name: 0 for name in first_data}
    ensemble_missing = {name: 0 for name in first_data}
    ensemble_total = {name: 0 for name in first_data}
    minimum_valid_members = int(math.ceil(member_count * ensemble_min_valid_member_fraction))

    with _ForecastNetCDFWriter(
        Path(member_path),
        Path(ensemble_mean_path),
        target_subids=target_subids,
        area_model_km2=area_model,
        network_id=network_id,
        member_count=member_count,
        forecast_length_months=forecast_length_months,
        variable_units=variable_units,
        initial_condition_names=list(initial_conditions),
    ) as writer:
        for init_index, init_time in enumerate(init_times):
            frame = manifest[manifest["init_time"] == init_time].sort_values("member_rank")
            if len(frame) != member_count:
                raise ValueError(
                    f"Initialization {init_time:%Y-%m} has {len(frame)} selected files; "
                    f"{member_count} required for canonical output."
                )
            source_member_ids = frame["member_id"].to_numpy(dtype=np.int16)
            sums = {
                name: np.zeros((forecast_length_months, len(target_subids)), dtype=np.float64)
                for name in first_data
            }
            counts = {
                name: np.zeros((forecast_length_months, len(target_subids)), dtype=np.int16)
                for name in first_data
            }
            valid_ref: pd.PeriodIndex | None = None

            for _, row in frame.iterrows():
                rank = int(row["member_rank"])
                if init_index == 0 and rank == 0:
                    valid_time, data = first_valid, first_data
                else:
                    valid_time, data, _ = process_hype_forecast_member(
                        row["path"],
                        init_period=init_time.to_period("M"),
                        geodata=geodata,
                        topology=topology,
                        target_subids=target_subids,
                        forecast_length_months=forecast_length_months,
                        variable_specs=variable_specs,
                        missing_value=missing_value,
                    )
                if valid_ref is None:
                    valid_ref = valid_time
                elif not valid_time.equals(valid_ref):
                    raise ValueError(
                        f"Members have inconsistent valid months at initialization "
                        f"{init_time:%Y-%m}."
                    )
                writer.write_member(init_index, rank, data)
                for name, values in data.items():
                    valid = np.isfinite(values)
                    sums[name] += np.where(valid, values, 0.0)
                    counts[name] += valid.astype(np.int16)
                    member_missing[name] += int((~valid).sum())
                    member_total[name] += int(values.size)

            assert valid_ref is not None
            ensemble: dict[str, np.ndarray] = {}
            for name in sums:
                mean = np.divide(
                    sums[name],
                    counts[name],
                    out=np.full_like(sums[name], np.nan, dtype=np.float64),
                    where=counts[name] >= minimum_valid_members,
                ).astype(np.float32)
                ensemble[name] = mean
                ensemble_missing[name] += int(np.isnan(mean).sum())
                ensemble_total[name] += int(mean.size)

            writer.write_time_metadata(
                init_index,
                init_time=init_time,
                valid_time=valid_ref,
                source_member_ids=source_member_ids,
            )
            writer.write_ensemble_mean(init_index, ensemble)
            if initial_conditions:
                writer.write_initial_conditions(
                    init_index,
                    {name: values[init_index] for name, values in initial_conditions.items()},
                )
            # Flush each initialization so a running HPC job leaves a valid partial file.
            writer.sync()

    return ForecastBuildDiagnostics(
        continent=continent,
        n_initializations=len(init_times),
        n_target_subids=len(target_subids),
        n_selected_members=member_count,
        forecast_length_months=forecast_length_months,
        target_scope=target_scope,
        member_missing_fraction={
            name: (
                member_missing[name] / member_total[name]
                if member_total[name]
                else float("nan")
            )
            for name in member_missing
        },
        ensemble_missing_fraction={
            name: (
                ensemble_missing[name] / ensemble_total[name]
                if ensemble_total[name]
                else float("nan")
            )
            for name in ensemble_missing
        },
        manifest=manifest_diag,
    )


def diagnostics_to_dict(diagnostics: ForecastBuildDiagnostics) -> dict[str, object]:
    """JSON-ready representation used by the CLI."""
    return asdict(diagnostics)
