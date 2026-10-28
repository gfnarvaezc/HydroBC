"""Degree-of-regulation descriptors for HydroBC.

The primary DoR definition follows the experiment design used in the LAI study:
for each HYPE basin, the numerator is the sum of upstream lake/reservoir mean
seasonal volume amplitudes, and the denominator is natural mean annual runoff
volume. GLDAS is the primary runoff source; a HYPE runoff-depth sensitivity can
be added when a continuous CRUN product is available.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable
import json

import numpy as np
import pandas as pd
import xarray as xr

from hydrobc.topology import RiverTopology
from hydrobc.sources.hype.geodata import HypeGeoData


LAKE_REQUIRED_COLUMNS = (
    "Hylak_id",
    "Lake_type",
    "mean_seasonal_amplitude",
    "Depth_avg",
    "Pour_lat",
    "Pour_long",
)


@dataclass(frozen=True)
class RegulationDiagnostics:
    """QC summary for a regulation descriptor product."""

    n_subbasins: int
    n_lakes_source: int
    n_lakes_kept: int
    n_lakes_mapped: int
    n_lakes_unmapped: int
    n_subbasins_with_upstream_storage: int
    gldas_variable: str
    gldas_units_source: str
    gldas_years: str
    n_subbasins_with_gldas_runoff: int
    n_finite_dor_gldas: int
    n_dor_gldas_gt_one: int
    hype_runoff_available: bool
    n_finite_dor_hype: int


def compute_seasonal_volume_amplitude_m3(table: pd.DataFrame) -> np.ndarray:
    """Return sigma(A) * h in m3 for each lake/reservoir.

    ``mean_seasonal_amplitude`` is an area amplitude in km2 and ``Depth_avg`` is
    mean depth in metres. This intentionally uses the seasonal amplitude, not
    mean lake area or total variation.
    """
    area_amp = pd.to_numeric(table["mean_seasonal_amplitude"], errors="coerce").to_numpy(float)
    depth = pd.to_numeric(table["Depth_avg"], errors="coerce").to_numpy(float)
    out = area_amp * 1.0e6 * depth
    out[(~np.isfinite(out)) | (out < 0)] = np.nan
    return out


def read_lake_table(path: str | Path, *, lake_types: Iterable[int] = (1, 2, 3)) -> pd.DataFrame:
    """Read and QC the Li/HydroLAKES table required by the DoR numerator."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        table = pd.read_parquet(path)
    else:
        table = pd.read_csv(path)
    missing = [name for name in LAKE_REQUIRED_COLUMNS if name not in table.columns]
    if missing:
        raise ValueError(f"Lake table is missing required columns: {missing}")
    keep = table["Lake_type"].isin([int(v) for v in lake_types])
    table = table.loc[keep].copy()
    table["seasonal_volume_amplitude_m3"] = compute_seasonal_volume_amplitude_m3(table)
    valid = (
        np.isfinite(pd.to_numeric(table["Pour_lat"], errors="coerce"))
        & np.isfinite(pd.to_numeric(table["Pour_long"], errors="coerce"))
        & np.isfinite(table["seasonal_volume_amplitude_m3"])
    )
    return table.loc[valid].reset_index(drop=True)


def map_lakes_to_hype(
    lakes: pd.DataFrame,
    basin_path: str | Path,
    *,
    subid_column: str = "SUBID",
    nearest_max_distance_km: float = 100.0,
    projected_crs: str = "EPSG:6933",
) -> pd.DataFrame:
    """Assign lake pour points to HYPE subbasins.

    Point-in-polygon is primary. Points not falling in a polygon can use the
    nearest polygon within a configurable distance. The returned mapping keeps
    the method and distance for audit/QC.
    """
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise RuntimeError("Regulation mapping requires geopandas.") from exc

    basins = gpd.read_file(basin_path)
    if subid_column not in basins.columns:
        # HYPE shapefiles sometimes store SUBID as float.
        candidates = [c for c in basins.columns if c.upper() == subid_column.upper()]
        if not candidates:
            raise ValueError(f"Basin polygons do not contain {subid_column!r}.")
        basins = basins.rename(columns={candidates[0]: subid_column})
    basins = basins[[subid_column, "geometry"]].copy()
    basins[subid_column] = pd.to_numeric(basins[subid_column], errors="raise").astype("int64")
    if basins.crs is None:
        raise ValueError("Basin polygons must define a CRS.")

    points = gpd.GeoDataFrame(
        lakes.copy(),
        geometry=gpd.points_from_xy(lakes["Pour_long"], lakes["Pour_lat"]),
        crs="EPSG:4326",
    ).to_crs(basins.crs)
    joined = gpd.sjoin(points, basins, how="left", predicate="within")
    # Boundary points can fail 'within'; intersect is a safe second pass.
    missing = joined[subid_column].isna()
    if missing.any():
        second = gpd.sjoin(points.loc[missing], basins, how="left", predicate="intersects")
        second = second[~second.index.duplicated(keep="first")]
        joined.loc[second.index, subid_column] = second[subid_column]

    joined["mapping_method"] = np.where(joined[subid_column].notna(), "point_in_polygon", "unmapped")
    joined["mapping_distance_km"] = np.where(joined[subid_column].notna(), 0.0, np.nan)

    missing = joined[subid_column].isna()
    if missing.any() and nearest_max_distance_km > 0:
        pproj = points.loc[missing].to_crs(projected_crs)
        bproj = basins.to_crs(projected_crs)
        nearest = gpd.sjoin_nearest(
            pproj,
            bproj,
            how="left",
            max_distance=float(nearest_max_distance_km) * 1000.0,
            distance_col="_distance_m",
        )
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        ok = nearest[subid_column].notna()
        idx = nearest.index[ok]
        joined.loc[idx, subid_column] = nearest.loc[idx, subid_column]
        joined.loc[idx, "mapping_method"] = "nearest_polygon"
        joined.loc[idx, "mapping_distance_km"] = nearest.loc[idx, "_distance_m"].to_numpy(float) / 1000.0

    joined = pd.DataFrame(joined.drop(columns=["geometry", "index_right"], errors="ignore"))
    joined[subid_column] = pd.to_numeric(joined[subid_column], errors="coerce").astype("Int64")
    return joined


def _coord_name(dataset: xr.Dataset, candidates: tuple[str, ...]) -> str:
    for name in candidates:
        if name in dataset.coords or name in dataset.dims:
            return name
    raise ValueError(f"None of the coordinate names {candidates} were found.")


def _select_runoff_variable(dataset: xr.Dataset, configured: str | None) -> str:
    if configured:
        if configured not in dataset.data_vars:
            raise ValueError(
                f"Configured GLDAS runoff variable {configured!r} not found. "
                f"Available: {list(dataset.data_vars)}"
            )
        return configured
    candidates = [
        name for name in dataset.data_vars
        if "runoff" in name.lower() or "qs" == name.lower() or "qsb" in name.lower()
    ]
    if len(candidates) == 1:
        return candidates[0]
    if len(dataset.data_vars) == 1:
        return next(iter(dataset.data_vars))
    raise ValueError(
        "GLDAS runoff variable is ambiguous. Set regulation.gldas.runoff_variable. "
        f"Available variables: {list(dataset.data_vars)}"
    )


def _annual_depth_factor_to_mm(units: str, configured_factor: float | None) -> float:
    if configured_factor is not None:
        return float(configured_factor)
    norm = units.lower().replace(" ", "").replace("**", "^")
    # Annual accumulated water-equivalent depth: 1 kg m-2 == 1 mm water.
    if norm in {"mm", "mm/year", "mmyr-1", "mmyear-1", "kgm-2", "kg/m2"}:
        return 1.0
    if norm in {"m", "m/year", "myr-1", "myear-1"}:
        return 1000.0
    raise ValueError(
        f"Unsupported or ambiguous annual runoff units {units!r}. Set "
        "regulation.gldas.conversion_factor_to_mm explicitly."
    )


def gldas_runoff_at_subbasins(
    runoff_path: str | Path,
    geodata: HypeGeoData,
    topology: RiverTopology,
    *,
    runoff_variable: str | None = None,
    conversion_factor_to_mm: float | None = None,
    start_year: int | None = None,
    end_year: int | None = None,
) -> tuple[np.ndarray, dict[str, str]]:
    """Sample GLDAS annual runoff depth at local HYPE subbasin centres.

    The input is expected to contain annual accumulated runoff. A climatological
    mean is computed first, then sampled/interpolated to HYPE local subbasin
    centres. Finally, local values are accumulated to full upstream-basin mean
    runoff depth using HYPE local AREA weights.
    """
    with xr.open_dataset(runoff_path) as ds:
        var_name = _select_runoff_variable(ds, runoff_variable)
        lat_name = _coord_name(ds, ("lat", "latitude", "y"))
        lon_name = _coord_name(ds, ("lon", "longitude", "x"))
        da = ds[var_name]
        units = str(da.attrs.get("units", ""))
        factor = _annual_depth_factor_to_mm(units, conversion_factor_to_mm)

        time_names = [name for name in da.dims if name not in {lat_name, lon_name}]
        selected_years = "single_climatology"
        if time_names:
            if len(time_names) != 1:
                raise ValueError(
                    f"Runoff variable {var_name!r} has unsupported extra dimensions {time_names}."
                )
            time_name = time_names[0]
            coord = ds[time_name]
            try:
                years = pd.DatetimeIndex(pd.to_datetime(coord.values)).year
            except Exception:
                years = np.asarray(coord.values, dtype=int)
            mask = np.ones(len(years), dtype=bool)
            if start_year is not None:
                mask &= years >= int(start_year)
            if end_year is not None:
                mask &= years <= int(end_year)
            if not mask.any():
                raise ValueError("No GLDAS runoff years remain after period selection.")
            idx = np.flatnonzero(mask)
            da = da.isel({time_name: idx}).mean(time_name, skipna=True)
            selected_years = f"{int(years[idx[0]])}-{int(years[idx[-1]])}"

        # Normalize longitude convention before interpolation.
        model_lon = geodata.table["LONGITUDE"].to_numpy(dtype=float)
        model_lat = geodata.table["LATITUDE"].to_numpy(dtype=float)
        grid_lon = np.asarray(ds[lon_name].values)
        if grid_lon.ndim != 1 or np.asarray(ds[lat_name].values).ndim != 1:
            raise ValueError("Current GLDAS adapter requires 1-D latitude/longitude coordinates.")
        if np.nanmax(grid_lon) > 180 and np.nanmin(model_lon) < 0:
            model_lon = np.mod(model_lon, 360.0)

        sampled = da.interp(
            {
                lat_name: xr.DataArray(model_lat, dims="subid"),
                lon_name: xr.DataArray(model_lon, dims="subid"),
            },
            method="linear",
        ).values.astype(float)
        # At edges, fall back to nearest to avoid avoidable NaNs.
        missing = ~np.isfinite(sampled)
        if missing.any():
            nearest = da.interp(
                {
                    lat_name: xr.DataArray(model_lat[missing], dims="subid_missing"),
                    lon_name: xr.DataArray(model_lon[missing], dims="subid_missing"),
                },
                method="nearest",
            ).values.astype(float)
            sampled[missing] = nearest
        sampled *= factor

    local_area = geodata.table["AREA"].to_numpy(dtype=float)
    basin_runoff = topology.weighted_mean(sampled, local_area)
    meta = {
        "variable": var_name,
        "units_source": units,
        "years": selected_years,
    }
    return basin_runoff.astype(np.float64), meta


def _load_hype_runoff_depth(
    path: str | Path | None,
    subids: np.ndarray,
    *,
    variable: str = "CRUN_annual_mean_mm",
) -> np.ndarray | None:
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    with xr.open_dataset(path) as ds:
        if variable not in ds:
            return None
        available = np.asarray(ds["subid"].values, dtype=np.int64)
        lookup = {int(v): i for i, v in enumerate(available)}
        out = np.full(len(subids), np.nan, dtype=float)
        for i, sid in enumerate(subids):
            j = lookup.get(int(sid))
            if j is not None:
                out[i] = float(ds[variable].values[j])
        return out


def build_regulation_descriptors(
    *,
    geodata: HypeGeoData,
    topology: RiverTopology,
    lake_table_path: str | Path,
    basin_path: str | Path,
    gldas_runoff_path: str | Path,
    lake_types: Iterable[int] = (1, 2, 3),
    gldas_runoff_variable: str | None = None,
    gldas_conversion_factor_to_mm: float | None = None,
    gldas_start_year: int | None = None,
    gldas_end_year: int | None = None,
    hype_runoff_path: str | Path | None = None,
    hype_runoff_variable: str = "CRUN_annual_mean_mm",
    nearest_lake_distance_km: float = 100.0,
    projected_crs: str = "EPSG:6933",
) -> tuple[xr.Dataset, pd.DataFrame, RegulationDiagnostics]:
    """Build DoR_GLDAS (primary) and optional DoR_HYPE sensitivity."""
    source = pd.read_parquet(lake_table_path) if str(lake_table_path).lower().endswith((".parquet", ".pq")) else pd.read_csv(lake_table_path)
    n_source = len(source)
    lakes = read_lake_table(lake_table_path, lake_types=lake_types)
    mapped = map_lakes_to_hype(
        lakes,
        basin_path,
        nearest_max_distance_km=nearest_lake_distance_km,
        projected_crs=projected_crs,
    )
    valid_map = mapped["SUBID"].notna()
    local_lookup = {int(sid): i for i, sid in enumerate(topology.subid)}
    local_volume = np.zeros(len(topology.subid), dtype=np.float64)
    for row in mapped.loc[valid_map].itertuples(index=False):
        sid = int(getattr(row, "SUBID"))
        idx = local_lookup.get(sid)
        if idx is not None:
            local_volume[idx] += float(row.seasonal_volume_amplitude_m3)
    upstream_volume = topology.accumulate(local_volume)

    local_area_m2 = geodata.table["AREA"].to_numpy(dtype=float)
    basin_area_km2 = topology.accumulate(local_area_m2) / 1.0e6
    gldas_mm_year, gmeta = gldas_runoff_at_subbasins(
        gldas_runoff_path,
        geodata,
        topology,
        runoff_variable=gldas_runoff_variable,
        conversion_factor_to_mm=gldas_conversion_factor_to_mm,
        start_year=gldas_start_year,
        end_year=gldas_end_year,
    )
    gldas_volume = gldas_mm_year * basin_area_km2 * 1000.0
    dor_gldas = np.divide(
        upstream_volume,
        gldas_volume,
        out=np.full_like(upstream_volume, np.nan),
        where=np.isfinite(gldas_volume) & (gldas_volume > 0),
    )

    hype_mm_year = _load_hype_runoff_depth(
        hype_runoff_path,
        topology.subid,
        variable=hype_runoff_variable,
    )
    dor_hype = np.full_like(dor_gldas, np.nan)
    if hype_mm_year is not None:
        hype_volume = hype_mm_year * basin_area_km2 * 1000.0
        dor_hype = np.divide(
            upstream_volume,
            hype_volume,
            out=np.full_like(upstream_volume, np.nan),
            where=np.isfinite(hype_volume) & (hype_volume > 0),
        )

    dataset = xr.Dataset(
        data_vars={
            "DoR": ("subid", dor_gldas.astype(np.float32)),
            "DoR_GLDAS": ("subid", dor_gldas.astype(np.float32)),
            "DoR_HYPE": ("subid", dor_hype.astype(np.float32)),
            "upstream_seasonal_storage_amplitude_m3": (
                "subid", upstream_volume.astype(np.float64)
            ),
            "gldas_runoff_mean_mm_year": ("subid", gldas_mm_year.astype(np.float32)),
            "area_model_km2": ("subid", basin_area_km2.astype(np.float64)),
        },
        coords={"subid": topology.subid.astype(np.int64)},
    )
    if hype_mm_year is not None:
        dataset["hype_runoff_mean_mm_year"] = (
            "subid", np.asarray(hype_mm_year, dtype=np.float32)
        )
    dataset.attrs.update(
        {
            "title": "WW-HYPE degree of regulation descriptors",
            "primary_DoR": "DoR_GLDAS",
            "numerator_definition": "sum upstream mean_seasonal_amplitude_km2 * Depth_avg_m",
            "lake_types": ",".join(str(int(v)) for v in lake_types),
            "gldas_variable": gmeta["variable"],
            "gldas_units_source": gmeta["units_source"],
            "gldas_years": gmeta["years"],
            "DoR_clipped": "false",
        }
    )
    dataset["DoR"].attrs.update({"units": "1", "long_name": "Degree of regulation using GLDAS runoff"})
    dataset["DoR_GLDAS"].attrs["units"] = "1"
    dataset["DoR_HYPE"].attrs["units"] = "1"

    diagnostics = RegulationDiagnostics(
        n_subbasins=len(topology.subid),
        n_lakes_source=n_source,
        n_lakes_kept=len(lakes),
        n_lakes_mapped=int(valid_map.sum()),
        n_lakes_unmapped=int((~valid_map).sum()),
        n_subbasins_with_upstream_storage=int(np.sum(upstream_volume > 0)),
        gldas_variable=gmeta["variable"],
        gldas_units_source=gmeta["units_source"],
        gldas_years=gmeta["years"],
        n_subbasins_with_gldas_runoff=int(np.isfinite(gldas_mm_year).sum()),
        n_finite_dor_gldas=int(np.isfinite(dor_gldas).sum()),
        n_dor_gldas_gt_one=int(np.sum(dor_gldas > 1)),
        hype_runoff_available=hype_mm_year is not None,
        n_finite_dor_hype=int(np.isfinite(dor_hype).sum()),
    )
    return dataset, mapped, diagnostics


def write_regulation_products(
    dataset: xr.Dataset,
    mapping: pd.DataFrame,
    diagnostics: RegulationDiagnostics,
    *,
    netcdf_path: str | Path,
    mapping_path: str | Path,
    qc_path: str | Path,
) -> None:
    """Write regulation descriptor, audit mapping and QC products."""
    netcdf_path = Path(netcdf_path)
    mapping_path = Path(mapping_path)
    qc_path = Path(qc_path)
    netcdf_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    qc_path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {name: {"zlib": True, "complevel": 4} for name in dataset.data_vars}
    dataset.to_netcdf(netcdf_path, engine="netcdf4", encoding=encoding)
    mapping.to_parquet(mapping_path, index=False)
    qc_path.write_text(json.dumps(asdict(diagnostics), indent=2), encoding="utf-8")
