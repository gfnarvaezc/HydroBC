"""Construction of static WW-HYPE basin descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from hydrobc.landcover import MergedLandcoverMapping, merge_slc_fractions
from hydrobc.sources.hype.geodata import HypeGeoData
from hydrobc.topology import RiverTopology


@dataclass(frozen=True)
class StaticDescriptorDiagnostics:
    """Quality-control summary produced while building static descriptors."""

    area_rel_error_median: float
    area_rel_error_p95: float
    area_rel_error_p99: float
    area_rel_error_max: float
    area_within_tolerance_fraction: float
    sumarea_rel_error_median: float
    sumarea_rel_error_max: float
    local_slc_sum_error_max: float
    basin_slc_sum_error_max: float
    slc_within_tolerance_fraction: float
    landcover_sum_error_max: float
    landcover_within_tolerance_fraction: float


def _relative_error(estimated: np.ndarray, reference: np.ndarray) -> np.ndarray:
    estimated = np.asarray(estimated, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    return np.divide(
        np.abs(estimated - reference),
        np.abs(reference),
        out=np.full_like(reference, np.nan, dtype=np.float64),
        where=np.abs(reference) > 0,
    )


def build_static_descriptors(
    geodata: HypeGeoData,
    topology: RiverTopology,
    weighted_mean_columns: tuple[str, ...] = ("ELEV_MEAN", "SLOPE_MEAN"),
    area_relative_tolerance: float = 0.01,
    slc_sum_tolerance: float = 0.001,
    merged_landcover_mapping: MergedLandcoverMapping | None = None,
) -> tuple[xr.Dataset, StaticDescriptorDiagnostics]:
    """Build local and upstream-aggregated static descriptors for every SUBID."""
    table = geodata.table
    local_area_m2 = table["AREA"].to_numpy(dtype=np.float64)
    accumulated_area_m2 = topology.accumulate(local_area_m2)
    computed_uparea_m2 = accumulated_area_m2 - local_area_m2

    # HYPE UPAREA excludes the local subbasin AREA. AREA + UPAREA is therefore
    # the direct metadata counterpart of the topology-derived total basin area.
    reported_total_m2 = local_area_m2 + table["UPAREA"].to_numpy(dtype=np.float64)
    area_rel_error = _relative_error(accumulated_area_m2, reported_total_m2)

    # SUMAREA is stored in km2 and can be rounded. Keep this diagnostic separate
    # from the higher-precision AREA + UPAREA check.
    sumarea_reported_km2 = table["SUMAREA"].to_numpy(dtype=np.float64)
    accumulated_area_km2 = accumulated_area_m2 / 1.0e6
    sumarea_rel_error = _relative_error(accumulated_area_km2, sumarea_reported_km2)

    slc_local = table.loc[:, geodata.slc_columns].to_numpy(dtype=np.float64)
    slc_basin = topology.weighted_mean(slc_local, local_area_m2)
    local_slc_sum = np.nansum(slc_local, axis=1)
    basin_slc_sum = np.nansum(slc_basin, axis=1)
    local_slc_sum_error = np.abs(local_slc_sum - 1.0)
    basin_slc_sum_error = np.abs(basin_slc_sum - 1.0)

    slc_class_ids = np.asarray(
        [int(column.split("_")[1]) for column in geodata.slc_columns], dtype=np.int16
    )
    coordinates = {
        "subid": table["SUBID"].to_numpy(dtype=np.int64),
        "slc_class": slc_class_ids,
    }

    data_vars: dict[str, tuple | xr.DataArray] = {
        "maindown": ("subid", table["MAINDOWN"].to_numpy(dtype=np.int64)),
        "network_id": ("subid", topology.network_id.astype(np.int64)),
        "area_local_km2": ("subid", local_area_m2 / 1.0e6),
        "area_model_km2": ("subid", accumulated_area_km2),
        "uparea_computed_km2": ("subid", computed_uparea_m2 / 1.0e6),
        "uparea_reported_km2": (
            "subid",
            table["UPAREA"].to_numpy(dtype=np.float64) / 1.0e6,
        ),
        "sumarea_reported_km2": ("subid", sumarea_reported_km2),
        "area_relative_error": ("subid", area_rel_error),
        "sumarea_relative_error": ("subid", sumarea_rel_error),
        "slc_fraction_local": (("subid", "slc_class"), slc_local),
        "slc_fraction_basin": (("subid", "slc_class"), slc_basin),
        "slc_sum_local": ("subid", local_slc_sum),
        "slc_sum_basin": ("subid", basin_slc_sum),
    }

    landcover_sum_error = np.full(geodata.n_subbasins, np.nan, dtype=np.float64)
    if merged_landcover_mapping is not None:
        landcover_local = merge_slc_fractions(
            slc_local, slc_class_ids, merged_landcover_mapping
        )
        landcover_basin = merge_slc_fractions(
            slc_basin, slc_class_ids, merged_landcover_mapping
        )
        landcover_sum_local = np.nansum(landcover_local, axis=1)
        landcover_sum_basin = np.nansum(landcover_basin, axis=1)
        landcover_sum_error = np.abs(landcover_sum_basin - 1.0)
        coordinates["landcover_class"] = np.asarray(
            merged_landcover_mapping.class_order, dtype=str
        )
        data_vars["landcover_fraction_local"] = (
            ("subid", "landcover_class"), landcover_local
        )
        data_vars["landcover_fraction_basin"] = (
            ("subid", "landcover_class"), landcover_basin
        )
        data_vars["landcover_sum_local"] = ("subid", landcover_sum_local)
        data_vars["landcover_sum_basin"] = ("subid", landcover_sum_basin)

    for column in weighted_mean_columns:
        if column not in table.columns:
            raise ValueError(f"Requested weighted-mean column not present in GeoData: {column}")
        local = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=np.float64)
        basin = topology.weighted_mean(local, local_area_m2)
        normalized_name = column.lower()
        data_vars[f"{normalized_name}_local"] = ("subid", local)
        data_vars[f"{normalized_name}_basin"] = ("subid", basin)

    for column in ["LONGITUDE", "LATITUDE", "HAROID"]:
        if column in table.columns:
            values = pd.to_numeric(table[column], errors="coerce").to_numpy()
            data_vars[column.lower()] = ("subid", values)

    dataset = xr.Dataset(data_vars=data_vars, coords=coordinates)
    dataset.attrs.update(
        {
            "title": "WW-HYPE static basin descriptors",
            "area_definition": (
                "area_model_km2 is topology-derived drainage area from accumulated local AREA; "
                "it is the model area to use for normalizing simulated streamflow."
            ),
            "topology_definition": "Connectivity derived from SUBID -> MAINDOWN only.",
            "branchdata_status": "not_applied",
            "slc_definition": (
                "SLC fractions are preserved for all available classes. When a merged mapping is "
                "configured, the same fractions are also aggregated to explicit land-cover groups."
            ),
            "merged_landcover_enabled": str(merged_landcover_mapping is not None).lower(),
        }
    )
    if merged_landcover_mapping is not None:
        dataset.attrs.update(
            {
                "merged_landcover_source_legend": merged_landcover_mapping.source_legend or "",
                "merged_landcover_source_report": merged_landcover_mapping.source_report or "",
                "merged_landcover_notes": merged_landcover_mapping.notes or "",
            }
        )
        dataset["landcover_class"].attrs["long_names"] = "; ".join(
            f"{key}={merged_landcover_mapping.long_names[key]}"
            for key in merged_landcover_mapping.class_order
        )

    diagnostics = StaticDescriptorDiagnostics(
        area_rel_error_median=float(np.nanmedian(area_rel_error)),
        area_rel_error_p95=float(np.nanpercentile(area_rel_error, 95)),
        area_rel_error_p99=float(np.nanpercentile(area_rel_error, 99)),
        area_rel_error_max=float(np.nanmax(area_rel_error)),
        area_within_tolerance_fraction=float(
            np.nanmean(area_rel_error <= area_relative_tolerance)
        ),
        sumarea_rel_error_median=float(np.nanmedian(sumarea_rel_error)),
        sumarea_rel_error_max=float(np.nanmax(sumarea_rel_error)),
        local_slc_sum_error_max=float(np.nanmax(local_slc_sum_error)),
        basin_slc_sum_error_max=float(np.nanmax(basin_slc_sum_error)),
        slc_within_tolerance_fraction=float(
            np.nanmean(basin_slc_sum_error <= slc_sum_tolerance)
        ),
        landcover_sum_error_max=(
            float(np.nanmax(landcover_sum_error))
            if merged_landcover_mapping is not None
            else float("nan")
        ),
        landcover_within_tolerance_fraction=(
            float(np.nanmean(landcover_sum_error <= slc_sum_tolerance))
            if merged_landcover_mapping is not None
            else float("nan")
        ),
    )
    return dataset, diagnostics


def write_static_descriptors(dataset: xr.Dataset, path: str | Path) -> None:
    """Write static descriptors to NetCDF4 when available, with a safe fallback."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    encoding: dict[str, dict[str, object]] = {}
    float_variables = [
        name for name, array in dataset.data_vars.items() if np.issubdtype(array.dtype, np.floating)
    ]
    for name in float_variables:
        encoding[name] = {"dtype": "float32"}

    try:
        import netCDF4  # noqa: F401

        for name in float_variables:
            encoding[name].update({"zlib": True, "complevel": 4, "shuffle": True})
        dataset.to_netcdf(path, engine="netcdf4", encoding=encoding)
    except ImportError:
        # The production environment is expected to have netCDF4. This fallback
        # keeps development/test environments usable without silently changing
        # the scientific content.
        dataset.to_netcdf(path, engine="scipy", encoding=encoding)
