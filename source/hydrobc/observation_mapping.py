"""Generic gauge-to-WW-HYPE spatial mapping utilities.

This module supports the future observation path in which gauges are not already
indexed by HYPE SUBID. It intentionally consumes generic station metadata rather
than R2D2-specific objects so provider adapters can remain isolated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GaugeMappingConfig:
    """Configuration for generic station-to-basin matching."""

    area_relative_tolerance: float = 0.20
    candidate_count: int = 8
    initial_search_radius_km: float = 25.0
    max_search_radius_km: float = 500.0
    distance_scale_km: float = 50.0
    projected_crs: str = "EPSG:6933"


def map_gauges_to_hype(
    stations: pd.DataFrame,
    basin_file: str,
    model_area_by_subid: pd.Series | dict[int, float],
    *,
    config: GaugeMappingConfig | None = None,
    station_id_column: str = "station_id",
    longitude_column: str = "longitude",
    latitude_column: str = "latitude",
    observed_area_column: str = "area_obs_km2",
    layer: str | None = None,
) -> pd.DataFrame:
    """Map generic gauge coordinates to HYPE basin polygons.

    The containing polygon is preferred when its drainage area is compatible
    with the observed station area. If the area mismatch exceeds the configured
    tolerance, nearby basin polygons are searched and ranked using drainage-area
    mismatch plus point-to-polygon distance. If observed area is unavailable,
    spatial containment/distance alone is used.

    Parameters
    ----------
    stations
        DataFrame containing station ID, longitude and latitude. Observed
        drainage area is optional.
    basin_file
        HYPE basin polygon dataset readable by GeoPandas (e.g. GeoPackage).
    model_area_by_subid
        Model drainage area in km2 keyed by HYPE SUBID.
    """
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError(
            "Generic gauge mapping requires the HydroBC 'geo' dependencies."
        ) from exc

    config = config or GaugeMappingConfig()
    required = {station_id_column, longitude_column, latitude_column}
    missing = sorted(required.difference(stations.columns))
    if missing:
        raise ValueError(f"Station metadata is missing required columns: {missing}")

    station_table = stations.copy()
    station_table[longitude_column] = pd.to_numeric(
        station_table[longitude_column], errors="raise"
    )
    station_table[latitude_column] = pd.to_numeric(
        station_table[latitude_column], errors="raise"
    )
    if observed_area_column in station_table:
        station_table[observed_area_column] = pd.to_numeric(
            station_table[observed_area_column], errors="coerce"
        )
    else:
        station_table[observed_area_column] = np.nan

    basin_kwargs = {} if layer is None else {"layer": layer}
    basins = gpd.read_file(basin_file, **basin_kwargs)
    if "SUBID" not in basins.columns:
        raise ValueError("Basin polygon dataset must contain a SUBID column.")
    basins = basins.loc[:, ["SUBID", "geometry"]].copy()
    basins["SUBID"] = pd.to_numeric(basins["SUBID"], errors="raise").astype("int64")
    basins = basins.loc[basins.geometry.notna() & ~basins.geometry.is_empty].copy()
    if basins.crs is None:
        raise ValueError("Basin polygon dataset has no CRS.")
    basins = basins.to_crs("EPSG:4326")

    area_lookup = (
        {int(k): float(v) for k, v in model_area_by_subid.items()}
        if hasattr(model_area_by_subid, "items")
        else dict(model_area_by_subid)
    )
    missing_area = [int(v) for v in basins["SUBID"] if int(v) not in area_lookup]
    if missing_area:
        raise ValueError(
            "Model area is unavailable for some basin polygons. Examples: "
            f"{missing_area[:10]}"
        )
    basins["area_model_km2"] = [area_lookup[int(v)] for v in basins["SUBID"]]

    geometry = [Point(xy) for xy in zip(
        station_table[longitude_column], station_table[latitude_column], strict=True
    )]
    gauges = gpd.GeoDataFrame(station_table, geometry=geometry, crs="EPSG:4326")

    joined = gpd.sjoin(
        gauges,
        basins.loc[:, ["SUBID", "area_model_km2", "geometry"]],
        how="left",
        predicate="within",
    )
    # Boundary points can fail `within`; a second pass using `intersects` is
    # handled naturally by the nearby-candidate search below.
    direct_by_station: dict[object, tuple[int, float]] = {}
    for _, row in joined.dropna(subset=["SUBID"]).iterrows():
        sid = row[station_id_column]
        direct_by_station.setdefault(sid, (int(row["SUBID"]), float(row["area_model_km2"])))

    basins_proj = basins.to_crs(config.projected_crs).reset_index(drop=True)
    gauges_proj = gauges.to_crs(config.projected_crs)
    spatial_index = basins_proj.sindex

    rows: list[dict[str, object]] = []
    for idx, gauge in gauges_proj.iterrows():
        sid = station_table.loc[idx, station_id_column]
        lon = float(station_table.loc[idx, longitude_column])
        lat = float(station_table.loc[idx, latitude_column])
        observed_area = station_table.loc[idx, observed_area_column]
        observed_area = float(observed_area) if np.isfinite(observed_area) and observed_area > 0 else np.nan

        direct = direct_by_station.get(sid)
        direct_ok = False
        direct_error = np.nan
        if direct is not None:
            direct_subid, direct_model_area = direct
            if np.isfinite(observed_area):
                direct_error = abs(direct_model_area - observed_area) / observed_area
                direct_ok = direct_error <= config.area_relative_tolerance
            else:
                direct_ok = True

        if direct_ok and direct is not None:
            chosen_subid, chosen_model_area = direct
            chosen_distance_km = 0.0
            method = "point_in_polygon"
            area_error = direct_error
        else:
            radius_km = config.initial_search_radius_km
            candidate_idx: list[int] = []
            while radius_km <= config.max_search_radius_km and len(candidate_idx) < config.candidate_count:
                bounds = gauge.geometry.buffer(radius_km * 1000.0).bounds
                candidate_idx = list(spatial_index.intersection(bounds))
                radius_km *= 2.0
            if direct is not None:
                direct_positions = basins_proj.index[basins_proj["SUBID"] == direct[0]].tolist()
                candidate_idx.extend(direct_positions)
            candidate_idx = list(dict.fromkeys(candidate_idx))
            if not candidate_idx:
                # Last-resort nearest polygon from GeoPandas spatial index.
                nearest = spatial_index.nearest(gauge.geometry, return_all=False)
                candidate_idx = np.asarray(nearest)[1].reshape(-1).tolist()

            scored: list[tuple[float, int, float, float, float]] = []
            for candidate in candidate_idx:
                basin = basins_proj.iloc[int(candidate)]
                subid = int(basin["SUBID"])
                model_area = float(basin["area_model_km2"])
                distance_km = float(gauge.geometry.distance(basin.geometry) / 1000.0)
                if np.isfinite(observed_area):
                    rel_error = abs(model_area - observed_area) / observed_area
                    score = rel_error + distance_km / config.distance_scale_km
                else:
                    rel_error = np.nan
                    score = distance_km / config.distance_scale_km
                scored.append((score, subid, model_area, distance_km, rel_error))
            if not scored:
                raise RuntimeError(f"No HYPE basin candidate found for station {sid!r}.")
            _, chosen_subid, chosen_model_area, chosen_distance_km, area_error = min(scored)
            method = "nearby_area_score" if np.isfinite(observed_area) else "nearest_spatial"

        if np.isfinite(observed_area):
            qc = (
                "accepted"
                if float(area_error) <= config.area_relative_tolerance
                else "area_mismatch"
            )
        else:
            qc = "accepted_no_observed_area"

        rows.append(
            {
                "station_id": sid,
                "longitude": lon,
                "latitude": lat,
                "area_obs_km2": observed_area,
                "subid": int(chosen_subid),
                "area_model_km2": float(chosen_model_area),
                "area_relative_error": float(area_error) if np.isfinite(area_error) else np.nan,
                "mapping_distance_km": float(chosen_distance_km),
                "mapping_method": method,
                "mapping_qc": qc,
            }
        )

    return pd.DataFrame(rows)
