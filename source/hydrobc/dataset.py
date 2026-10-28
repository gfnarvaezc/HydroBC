"""Phase 5: assemble canonical machine-learning tables for HydroBC.

The ensemble-mean table is the default training product. Rows are retained even
when the observed target is missing so the same table can support forecast
inspection, plotting and later application. Observation sufficiency is carried
as explicit flags and is never used to silently drop rows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from hydrobc.splitting import (
    SplitDiagnostics,
    entity_cv_folds,
    entity_holdout_labels,
    summarize_entity_split,
    temporal_cv_blocks,
    temporal_split_labels,
)


DEFAULT_HYDROCLIMATE_FEATURES = ("Pa", "ETI", "DI", "DSWE", "DSM")
DEFAULT_SIGNATURE_FEATURES = (
    "Qm",
    "RC",
    "EQP",
    "HPC",
    "q05",
    "q70",
    "q95",
    "mFDC",
    "DPar",
    "CV",
    "Flash",
    "PD",
    "RLD",
    "DLD",
    "BFI",
)
DEFAULT_INITIAL_FEATURES = (
    "soil_moisture_init_exact",
    "snow_water_equivalent_init_exact",
)
DEFAULT_FORECAST_FEATURES = {
    "Prec": "precipitation",
    "ET": "actual_evapotranspiration",
    "T": "air_temperature",
    "Streamflow": "specific_discharge",
    "SOIM": "soil_moisture",
}


@dataclass(frozen=True)
class DatasetBuildDiagnostics:
    """Quality-control summary for a Phase-5 ML table."""

    continent: str
    n_stations: int
    n_initializations: int
    n_leads: int
    n_rows: int
    n_rows_with_target: int
    n_metric_eligible_rows: int
    n_train_eligible_rows: int
    n_test_metric_eligible_rows: int
    default_split_scheme: str
    split_counts: dict[str, int]
    station_split_test_fraction: float
    network_split_test_fraction: float
    temporal_test_start: str
    temporal_purge_start: str
    temporal_latest_target_init: str
    dor_available: bool
    member_level_written: bool


@dataclass(frozen=True)
class DatasetFeatureManifest:
    """Explicit feature contract consumed by Phase 6."""

    target: str
    static_features: tuple[str, ...]
    initial_condition_features: tuple[str, ...]
    forecast_features: tuple[str, ...]
    temporal_features_global: tuple[str, ...]
    temporal_features_by_initial_month: tuple[str, ...]
    auxiliary_columns: tuple[str, ...]
    leakage_exclusions: tuple[str, ...]
    units: dict[str, str]


def _sanitize_landcover_name(value: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower()).strip("_")
    return f"LC_{clean}"


def _subid_positions(dataset: xr.Dataset, subids: np.ndarray) -> np.ndarray:
    if "subid" not in dataset.coords and "subid" not in dataset:
        raise ValueError("Dataset has no SUBID coordinate/variable.")
    available = np.asarray(dataset["subid"].values, dtype=np.int64)
    lookup = {int(value): i for i, value in enumerate(available)}
    missing = [int(value) for value in subids if int(value) not in lookup]
    if missing:
        raise ValueError(f"Dataset is missing required SUBIDs: {missing[:10]}")
    return np.asarray([lookup[int(value)] for value in subids], dtype=np.int64)


def _station_ids(observations: xr.Dataset, subids: np.ndarray) -> np.ndarray:
    if "station_id" in observations:
        return np.asarray(observations["station_id"].values).astype(str)
    # Pre-mapped HYPE observations have one canonical record per SUBID. Using the
    # SUBID string keeps the identifier stable across regenerated Phase-3 files.
    if np.unique(subids).size == subids.size:
        return subids.astype(str)
    return np.asarray(observations["station"].values).astype(str)


def build_station_feature_table(
    observations: xr.Dataset,
    static: xr.Dataset,
    historical: xr.Dataset,
    *,
    continent: str,
    regulation: xr.Dataset | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Build one row per observed station with static model predictors and metadata."""
    if "station" not in observations.dims:
        raise ValueError("Observation dataset must have a station dimension.")
    station_subids = np.asarray(observations["subid"].values, dtype=np.int64)
    station_ids = _station_ids(observations, station_subids)
    static_idx = _subid_positions(static, station_subids)
    historical_idx = _subid_positions(historical, station_subids)

    def obs_values(name: str, default: float | int = np.nan) -> np.ndarray:
        if name in observations:
            return np.asarray(observations[name].values)
        return np.full(station_subids.size, default)

    frame = pd.DataFrame(
        {
            "continent": np.full(station_subids.size, continent, dtype=object),
            "station_index": np.asarray(observations["station"].values, dtype=np.int32),
            "station_id": station_ids,
            "subid": station_subids,
            "network_id": obs_values("network_id", -1).astype(np.int64),
            "area_obs_km2": obs_values("area_obs_km2").astype(np.float32),
            "area_obs_is_model_proxy": obs_values("area_obs_is_model_proxy", 1).astype(np.int8),
            "station_eligible": obs_values("station_eligible", 1).astype(np.int8),
        }
    )

    # Exact predictor aliases matching the descriptor table used in the study.
    static_aliases = {
        "Area": "area_model_km2",
        "Elevation": "elev_mean_basin",
        "Slope": "slope_mean_basin",
    }
    for alias, source in static_aliases.items():
        if source not in static:
            raise ValueError(f"Static descriptor dataset lacks required variable {source!r}.")
        frame[alias] = np.asarray(static[source].values[static_idx], dtype=np.float32)

    for name in (*DEFAULT_HYDROCLIMATE_FEATURES, *DEFAULT_SIGNATURE_FEATURES):
        if name not in historical:
            raise ValueError(f"Historical descriptor dataset lacks required variable {name!r}.")
        frame[name] = np.asarray(historical[name].values[historical_idx], dtype=np.float32)

    # AET/PET are retained as auxiliary analysis columns even though they are not
    # part of the default XGBoost predictor set.
    for name in ("AET", "PET"):
        if name in historical:
            frame[name] = np.asarray(historical[name].values[historical_idx], dtype=np.float32)

    for source, output in (("longitude", "model_longitude"), ("latitude", "model_latitude")):
        if source in static:
            frame[output] = np.asarray(static[source].values[static_idx], dtype=np.float32)

    if "landcover_fraction_basin" in static:
        classes = np.asarray(static["landcover_class"].values).astype(str)
        fractions = np.asarray(static["landcover_fraction_basin"].values[static_idx], dtype=np.float32)
        for j, value in enumerate(classes):
            frame[_sanitize_landcover_name(value)] = fractions[:, j]

    dor_available = False
    if regulation is not None and "DoR" in regulation:
        regulation_idx = _subid_positions(regulation, station_subids)
        frame["DoR"] = np.asarray(regulation["DoR"].values[regulation_idx], dtype=np.float32)
        dor_available = np.isfinite(frame["DoR"].to_numpy()).any()
    else:
        # Reserve the final predictor column now so Phase 6 has a stable schema.
        # A later regulation step can populate it without changing the table contract.
        frame["DoR"] = np.float32(np.nan)

    return frame, dor_available


def _period_lookup(times: Sequence[object]) -> dict[pd.Period, int]:
    index = pd.DatetimeIndex(pd.to_datetime(np.asarray(times))).to_period("M")
    return {period: i for i, period in enumerate(index)}


def _observation_arrays_for_valid_times(
    observations: xr.Dataset,
    valid_times: pd.DatetimeIndex,
) -> dict[str, np.ndarray]:
    """Return lead x station observation arrays aligned to forecast valid months."""
    lookup = _period_lookup(observations["time"].values)
    nlead = len(valid_times)
    nstation = observations.sizes["station"]
    target = np.full((nlead, nstation), np.nan, dtype=np.float32)
    q_m3s = np.full_like(target, np.nan)
    valid_fraction = np.full_like(target, np.nan)
    monthly_valid = np.zeros((nlead, nstation), dtype=bool)
    evaluation = np.zeros((nlead, nstation), dtype=bool)

    eval_mask = np.asarray(observations["evaluation_mask"].values, dtype=bool)
    for lead, stamp in enumerate(valid_times):
        source_idx = lookup.get(pd.Timestamp(stamp).to_period("M"))
        if source_idx is not None:
            target[lead] = np.asarray(
                observations["qobs_specific_mmday"].values[source_idx], dtype=np.float32
            )
            q_m3s[lead] = np.asarray(
                observations["qobs_monthly_m3s"].values[source_idx], dtype=np.float32
            )
            valid_fraction[lead] = np.asarray(
                observations["valid_day_fraction"].values[source_idx], dtype=np.float32
            )
            monthly_valid[lead] = np.asarray(
                observations["monthly_valid"].values[source_idx], dtype=bool
            )
        evaluation[lead] = eval_mask[pd.Timestamp(stamp).month - 1]

    return {
        "target_qobs_specific_mmday": target,
        "qobs_monthly_m3s": q_m3s,
        "obs_valid_day_fraction": valid_fraction,
        "obs_monthly_valid": monthly_valid,
        "obs_evaluation_mask": evaluation,
    }


def _forecast_init_times(forecast: xr.Dataset) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(np.asarray(forecast["init_time"].values))).normalize()


def _forecast_valid_times(forecast: xr.Dataset, init_index: int) -> pd.DatetimeIndex:
    values = np.asarray(forecast["valid_time"].isel(init_time=init_index).values)
    return pd.DatetimeIndex(pd.to_datetime(values)).normalize()


def _has_target_by_initialization(
    forecast: xr.Dataset,
    observations: xr.Dataset,
) -> np.ndarray:
    obs_lookup = _period_lookup(observations["time"].values)
    target = np.asarray(observations["qobs_specific_mmday"].values)
    obs_any = np.any(np.isfinite(target), axis=1)
    result = np.zeros(forecast.sizes["init_time"], dtype=bool)
    for i in range(forecast.sizes["init_time"]):
        for stamp in _forecast_valid_times(forecast, i):
            idx = obs_lookup.get(stamp.to_period("M"))
            if idx is not None and obs_any[idx]:
                result[i] = True
                break
    return result


def _split_contract(
    station_features: pd.DataFrame,
    forecast: xr.Dataset,
    observations: xr.Dataset,
    *,
    test_fraction: float,
    random_seed: int,
    temporal_test_years: int,
    temporal_purge_months: int,
    temporal_test_start: str | None,
    n_cv_folds: int,
) -> tuple[dict[str, np.ndarray], SplitDiagnostics]:
    station_ids = station_features["station_id"].to_numpy(dtype=object)
    network_ids = station_features["network_id"].to_numpy(dtype=np.int64)

    station_split = entity_holdout_labels(
        station_ids, test_fraction=test_fraction, seed=random_seed
    )
    network_split = entity_holdout_labels(
        network_ids, test_fraction=test_fraction, seed=random_seed + 1
    )
    station_cv = entity_cv_folds(
        station_ids,
        station_split,
        n_folds=n_cv_folds,
        seed=random_seed + 2,
    )
    network_cv = entity_cv_folds(
        network_ids,
        network_split,
        n_folds=n_cv_folds,
        seed=random_seed + 3,
    )

    init_times = _forecast_init_times(forecast)
    has_target = _has_target_by_initialization(forecast, observations)
    temporal_split, test_start, purge_start, latest_target = temporal_split_labels(
        init_times,
        has_target,
        test_years=temporal_test_years,
        purge_months=temporal_purge_months,
        explicit_test_start=temporal_test_start,
    )
    temporal_cv = temporal_cv_blocks(
        init_times,
        temporal_split,
        n_folds=n_cv_folds,
    )

    split_diag = SplitDiagnostics(
        station_test_fraction=summarize_entity_split(station_split),
        network_test_fraction=summarize_entity_split(network_split),
        temporal_test_start=str(test_start.date()),
        temporal_purge_start=str(purge_start.date()),
        temporal_latest_target_init=str(latest_target.date()),
        n_cv_folds=n_cv_folds,
    )
    arrays = {
        "split_station": station_split,
        "split_network": network_split,
        "cv_fold_station": station_cv,
        "cv_fold_network": network_cv,
        "split_temporal": temporal_split,
        "cv_fold_temporal": temporal_cv,
    }
    return arrays, split_diag


def _forecast_station_positions(forecast: xr.Dataset, station_subids: np.ndarray) -> np.ndarray:
    available = np.asarray(forecast["subid"].values, dtype=np.int64)
    lookup = {int(value): i for i, value in enumerate(available)}
    missing = [int(value) for value in station_subids if int(value) not in lookup]
    if missing:
        raise ValueError(
            "Forecast product does not contain all observation-linked SUBIDs. "
            f"Examples: {missing[:10]}"
        )
    return np.asarray([lookup[int(value)] for value in station_subids], dtype=np.int64)


def _initial_condition_aliases(config: Mapping[str, object]) -> dict[str, str]:
    configured = config.get("initial_condition_aliases")
    if isinstance(configured, Mapping):
        return {str(k): str(v) for k, v in configured.items()}
    return {
        "SOIM_init": "soil_moisture_init_exact",
        "SNOW_init": "snow_water_equivalent_init_exact",
    }


def historical_model_lowflow_floor(
    historical_monthly: xr.Dataset,
    station_subids: np.ndarray,
    *,
    quantile: float = 0.01,
) -> np.ndarray:
    """Return calendar-month x station low-flow floors from historical HYPE.

    The floor is derived only from model data so it remains available in ungauged
    basins. It is intentionally an auxiliary post-processing constraint, not an
    XGBoost predictor.
    """
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must lie in [0, 1].")
    if "specific_discharge" not in historical_monthly:
        raise ValueError("Historical monthly dataset lacks specific_discharge.")
    idx = _subid_positions(historical_monthly, station_subids)
    values = np.asarray(historical_monthly["specific_discharge"].values[:, idx], dtype=float)
    months = pd.DatetimeIndex(historical_monthly["time"].values).month.to_numpy()
    out = np.full((12, len(station_subids)), np.nan, dtype=np.float32)
    for month in range(1, 13):
        part = values[months == month]
        if part.size:
            with np.errstate(all="ignore"):
                out[month - 1] = np.nanquantile(part, quantile, axis=0).astype(np.float32)
    return out


def assemble_ensemble_mean_initialization(
    forecast: xr.Dataset,
    observations: xr.Dataset,
    station_features: pd.DataFrame,
    *,
    init_index: int,
    split_arrays: Mapping[str, np.ndarray],
    default_split_scheme: str,
    initial_condition_aliases: Mapping[str, str] | None = None,
    historical_lowflow_floor: np.ndarray | None = None,
) -> pd.DataFrame:
    """Assemble one initialization of the canonical ensemble-mean ML table."""
    station_subids = station_features["subid"].to_numpy(dtype=np.int64)
    station_pos = _forecast_station_positions(forecast, station_subids)
    valid_times = _forecast_valid_times(forecast, init_index)
    nlead = len(valid_times)
    nstation = len(station_features)
    init_time = _forecast_init_times(forecast)[init_index]

    # Station-major ordering keeps repeated static attributes contiguous within a
    # Parquet row group and improves compression.
    station_repeat = np.repeat(np.arange(nstation, dtype=np.int32), nlead)
    lead_repeat = np.tile(np.arange(nlead, dtype=np.int8), nstation)
    frame = station_features.iloc[station_repeat].reset_index(drop=True).copy()
    frame["init_time"] = init_time
    frame["valid_time"] = np.tile(valid_times.values, nstation)
    frame["lead"] = lead_repeat
    frame["initial_month"] = np.int8(init_time.month)
    frame["valid_month"] = pd.DatetimeIndex(frame["valid_time"]).month.astype(np.int8)
    if historical_lowflow_floor is not None:
        if historical_lowflow_floor.shape != (12, nstation):
            raise ValueError("historical_lowflow_floor must have shape (12, nstation).")
        # frame ordering is station-major, then lead.
        floor_values = np.empty(len(frame), dtype=np.float32)
        valid_month = frame["valid_month"].to_numpy(dtype=np.int8)
        station_idx = station_repeat
        floor_values[:] = historical_lowflow_floor[valid_month - 1, station_idx]
        frame["historical_model_lowflow_floor_mmday"] = floor_values
    frame["initial_month_sin"] = np.float32(np.sin(2.0 * np.pi * init_time.month / 12.0))
    frame["initial_month_cos"] = np.float32(np.cos(2.0 * np.pi * init_time.month / 12.0))

    obs = _observation_arrays_for_valid_times(observations, valid_times)
    for name, values in obs.items():
        frame[name] = values.T.reshape(-1)

    dynamic = {
        "Prec": "precipitation",
        "ET": "actual_evapotranspiration",
        "T_degC": "air_temperature",
        "Streamflow_specific_mmday": "specific_discharge",
        "Streamflow_m3s": "streamflow",
        "SOIM": "soil_moisture",
    }
    for output, source in dynamic.items():
        if source not in forecast:
            raise ValueError(f"Forecast ensemble-mean dataset lacks variable {source!r}.")
        values = np.asarray(
            forecast[source].isel(init_time=init_index).values[:, station_pos],
            dtype=np.float32,
        )
        frame[output] = values.T.reshape(-1)
    frame["T"] = (frame["T_degC"].to_numpy(dtype=np.float32) + np.float32(273.15)).astype(
        np.float32
    )
    days_in_month = pd.DatetimeIndex(frame["valid_time"]).days_in_month.to_numpy(dtype=np.float32)
    frame["Streamflow_monthly_mm"] = (
        frame["Streamflow_specific_mmday"].to_numpy(dtype=np.float32) * days_in_month
    ).astype(np.float32)
    frame["Streamflow"] = frame["Streamflow_specific_mmday"].to_numpy(dtype=np.float32)

    aliases = dict(initial_condition_aliases or {})
    if not aliases:
        aliases = {
            "SOIM_init": "soil_moisture_init_exact",
            "SNOW_init": "snow_water_equivalent_init_exact",
        }
    for output, source in aliases.items():
        if source not in forecast:
            raise ValueError(
                f"Forecast ensemble-mean dataset lacks requested initial-condition variable {source!r}."
            )
        station_values = np.asarray(
            forecast[source].isel(init_time=init_index).values[station_pos], dtype=np.float32
        )
        frame[output] = np.repeat(station_values, nlead)

    # All available Phase-2 initialization-state variants remain auxiliary columns.
    reserved = set(aliases.values())
    for name, array in forecast.data_vars.items():
        if array.dims != ("init_time", "subid") or name in reserved:
            continue
        values = np.asarray(array.isel(init_time=init_index).values[station_pos], dtype=np.float32)
        frame[name] = np.repeat(values, nlead)

    frame["target_available"] = np.isfinite(frame["target_qobs_specific_mmday"].to_numpy())
    frame["metric_eligible"] = (
        frame["target_available"].to_numpy(dtype=bool)
        & frame["obs_evaluation_mask"].to_numpy(dtype=bool)
    )

    for scheme in ("station", "network"):
        labels = np.asarray(split_arrays[f"split_{scheme}"], dtype=object)
        folds = np.asarray(split_arrays[f"cv_fold_{scheme}"], dtype=np.int16)
        frame[f"split_{scheme}"] = labels[station_repeat]
        frame[f"cv_fold_{scheme}"] = folds[station_repeat]
    temporal_label = str(np.asarray(split_arrays["split_temporal"], dtype=object)[init_index])
    temporal_fold = int(np.asarray(split_arrays["cv_fold_temporal"], dtype=np.int16)[init_index])
    frame["split_temporal"] = temporal_label
    frame["cv_fold_temporal"] = np.int16(temporal_fold)

    if default_split_scheme not in {"station_holdout", "network_holdout", "temporal_holdout"}:
        raise ValueError(f"Unknown default split scheme: {default_split_scheme}")
    suffix = default_split_scheme.replace("_holdout", "")
    frame["split"] = frame[f"split_{suffix}"]
    frame["cv_fold"] = frame[f"cv_fold_{suffix}"].astype(np.int16)
    frame["train_eligible"] = (
        (frame["split"] == "train") & frame["target_available"]
    )
    frame["test_metric_eligible"] = (
        (frame["split"] == "test") & frame["metric_eligible"]
    )
    return frame


def _member_initialization_frame(
    member_forecast: xr.Dataset,
    mean_forecast: xr.Dataset,
    observations: xr.Dataset,
    station_features: pd.DataFrame,
    *,
    init_index: int,
    split_arrays: Mapping[str, np.ndarray],
    default_split_scheme: str,
    initial_condition_aliases: Mapping[str, str] | None = None,
    historical_lowflow_floor: np.ndarray | None = None,
) -> pd.DataFrame:
    """Assemble one initialization with one row per member/lead/station."""
    base = assemble_ensemble_mean_initialization(
        mean_forecast,
        observations,
        station_features,
        init_index=init_index,
        split_arrays=split_arrays,
        default_split_scheme=default_split_scheme,
        initial_condition_aliases=initial_condition_aliases,
        historical_lowflow_floor=historical_lowflow_floor,
    )
    nmember = member_forecast.sizes["member"]
    nlead = member_forecast.sizes["lead"]
    nstation = len(station_features)
    station_subids = station_features["subid"].to_numpy(dtype=np.int64)
    station_pos = _forecast_station_positions(member_forecast, station_subids)

    # Repeat the canonical metadata row for each member, then replace dynamic
    # ensemble-mean predictors with member-specific values.
    frame = base.loc[base.index.repeat(nmember)].reset_index(drop=True)
    member_rank = np.tile(np.arange(nmember, dtype=np.int16), len(base))
    frame["member"] = member_rank
    source_member = np.asarray(
        member_forecast["source_member_id"].isel(init_time=init_index).values,
        dtype=np.int16,
    )
    frame["source_member_id"] = source_member[member_rank]

    dynamic = {
        "Prec": "precipitation",
        "ET": "actual_evapotranspiration",
        "T_degC": "air_temperature",
        "Streamflow_specific_mmday": "specific_discharge",
        "Streamflow_m3s": "streamflow",
        "SOIM": "soil_moisture",
    }
    # Member dataset is lead x member x subid. Convert to station x lead x member
    # to match the repeated base-row ordering.
    for output, source in dynamic.items():
        values = np.asarray(
            member_forecast[source].isel(init_time=init_index).values[:, :, station_pos],
            dtype=np.float32,
        )
        ordered = np.transpose(values, (2, 0, 1)).reshape(nstation * nlead * nmember)
        frame[output] = ordered
    frame["T"] = (frame["T_degC"].to_numpy(dtype=np.float32) + np.float32(273.15)).astype(
        np.float32
    )
    days_in_month = pd.DatetimeIndex(frame["valid_time"]).days_in_month.to_numpy(dtype=np.float32)
    frame["Streamflow_monthly_mm"] = (
        frame["Streamflow_specific_mmday"].to_numpy(dtype=np.float32) * days_in_month
    ).astype(np.float32)
    frame["Streamflow"] = frame["Streamflow_specific_mmday"].to_numpy(dtype=np.float32)
    return frame


class _StreamingParquetWriter:
    """Write pandas chunks to one Parquet file with a stable Arrow schema."""

    def __init__(self, path: Path, *, compression: str = "zstd") -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "Phase-5 Parquet writing requires pyarrow. It is included in environment.yml."
            ) from exc
        self.pa = pa
        self.pq = pq
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.compression = compression
        self.writer = None

    def write(self, frame: pd.DataFrame) -> None:
        table = self.pa.Table.from_pandas(frame, preserve_index=False)
        if self.writer is None:
            self.writer = self.pq.ParquetWriter(
                self.path,
                table.schema,
                compression=self.compression,
                use_dictionary=True,
            )
        elif table.schema != self.writer.schema:
            table = table.cast(self.writer.schema)
        self.writer.write_table(table)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()

    def __enter__(self) -> "_StreamingParquetWriter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def feature_manifest_from_station_table(
    station_features: pd.DataFrame,
    *,
    initial_condition_aliases: Mapping[str, str] | None = None,
) -> DatasetFeatureManifest:
    landcover = tuple(name for name in station_features.columns if name.startswith("LC_"))
    static = (
        "Pa",
        "ETI",
        "DI",
        "DSWE",
        "DSM",
        "Area",
        "Elevation",
        "Slope",
        *landcover,
        *DEFAULT_SIGNATURE_FEATURES,
        "DoR",
    )
    aliases = tuple((initial_condition_aliases or {"SOIM_init": "", "SNOW_init": ""}).keys())
    forecast = ("ET", "Prec", "T", "Streamflow", "SOIM")
    auxiliary = (
        "AET",
        "PET",
        "T_degC",
        "Streamflow_m3s",
        "Streamflow_specific_mmday",
        "Streamflow_monthly_mm",
        "historical_model_lowflow_floor_mmday",
        "qobs_monthly_m3s",
        "obs_valid_day_fraction",
        "obs_monthly_valid",
        "obs_evaluation_mask",
        "target_available",
        "metric_eligible",
        "train_eligible",
        "test_metric_eligible",
        "split_station",
        "split_network",
        "split_temporal",
        "cv_fold_station",
        "cv_fold_network",
        "cv_fold_temporal",
    )
    leakage = (
        "qobs_monthly_m3s",
        "obs_valid_day_fraction",
        "obs_monthly_valid",
        "obs_evaluation_mask",
        "metric_eligible",
        "test_metric_eligible",
        "area_obs_km2",
        "area_obs_is_model_proxy",
    )
    units = {
        "Pa": "mm/year",
        "DSWE": "mm/month",
        "DSM": "mm/month",
        "Area": "km2",
        "Elevation": "m",
        "ET": "mm/month",
        "Prec": "mm/month",
        "T": "K",
        "Streamflow": "mm/day",
        "Streamflow_specific_mmday": "mm/day",
        "Streamflow_monthly_mm": "mm/month",
        "historical_model_lowflow_floor_mmday": "mm/day",
        "SOIM": "mm",
        "SOIM_init": "mm",
        "SNOW_init": "mm",
        "target_qobs_specific_mmday": "mm/day",
    }
    return DatasetFeatureManifest(
        target="target_qobs_specific_mmday",
        static_features=tuple(static),
        initial_condition_features=aliases,
        forecast_features=forecast,
        temporal_features_global=("lead", "initial_month_sin", "initial_month_cos"),
        temporal_features_by_initial_month=("lead",),
        auxiliary_columns=auxiliary,
        leakage_exclusions=leakage,
        units=units,
    )


def build_ml_parquet_products(
    *,
    continent: str,
    ensemble_mean_path: str | Path,
    member_path: str | Path,
    observations_path: str | Path,
    static_path: str | Path,
    historical_descriptors_path: str | Path,
    historical_monthly_path: str | Path | None = None,
    output_mean_path: str | Path,
    output_station_path: str | Path,
    output_member_dir: str | Path,
    feature_manifest_path: str | Path,
    qc_path: str | Path,
    regulation_path: str | Path | None = None,
    default_split_scheme: str = "network_holdout",
    test_fraction: float = 0.20,
    random_seed: int = 42,
    temporal_test_years: int = 5,
    temporal_purge_months: int = 6,
    temporal_test_start: str | None = None,
    n_cv_folds: int = 5,
    parquet_compression: str = "zstd",
    write_member_level: bool = False,
    initial_condition_aliases: Mapping[str, str] | None = None,
    max_initializations: int | None = None,
    historical_lowflow_floor_quantile: float = 0.01,
) -> DatasetBuildDiagnostics:
    """Create the canonical Phase-5 ensemble-mean and optional member ML tables."""
    paths = [ensemble_mean_path, observations_path, static_path, historical_descriptors_path]
    if historical_monthly_path is not None:
        paths.append(historical_monthly_path)
    for value in paths:
        if not Path(value).exists():
            raise FileNotFoundError(value)
    if write_member_level and not Path(member_path).exists():
        raise FileNotFoundError(member_path)

    regulation_context = (
        xr.open_dataset(regulation_path) if regulation_path is not None and Path(regulation_path).exists() else None
    )
    historical_monthly_context = (
        xr.open_dataset(historical_monthly_path)
        if historical_monthly_path is not None and Path(historical_monthly_path).exists()
        else None
    )
    try:
        with (
            xr.open_dataset(ensemble_mean_path) as forecast,
            xr.open_dataset(observations_path) as observations,
            xr.open_dataset(static_path) as static,
            xr.open_dataset(historical_descriptors_path) as historical,
        ):
            station_features, dor_available = build_station_feature_table(
                observations,
                static,
                historical,
                continent=continent,
                regulation=regulation_context,
            )
            lowflow_floor = None
            if historical_monthly_context is not None:
                lowflow_floor = historical_model_lowflow_floor(
                    historical_monthly_context,
                    station_features["subid"].to_numpy(dtype=np.int64),
                    quantile=float(historical_lowflow_floor_quantile),
                )
            station_features.to_parquet(
                output_station_path,
                index=False,
                compression=parquet_compression,
            )

            split_arrays, split_diag = _split_contract(
                station_features,
                forecast,
                observations,
                test_fraction=test_fraction,
                random_seed=random_seed,
                temporal_test_years=temporal_test_years,
                temporal_purge_months=temporal_purge_months,
                temporal_test_start=temporal_test_start,
                n_cv_folds=n_cv_folds,
            )
            aliases = dict(initial_condition_aliases or {})
            if not aliases:
                aliases = {"SOIM_init": "soil_moisture_init_exact", "SNOW_init": "snow_water_equivalent_init_exact"}

            manifest = feature_manifest_from_station_table(
                station_features,
                initial_condition_aliases=aliases,
            )
            Path(feature_manifest_path).parent.mkdir(parents=True, exist_ok=True)
            Path(feature_manifest_path).write_text(
                json.dumps(asdict(manifest), indent=2), encoding="utf-8"
            )

            n_init = forecast.sizes["init_time"]
            if max_initializations is not None:
                n_init = min(n_init, max_initializations)
            counts = {
                "rows": 0,
                "target": 0,
                "metric": 0,
                "train": 0,
                "test_metric": 0,
            }
            split_counts: dict[str, int] = {}
            with _StreamingParquetWriter(
                Path(output_mean_path), compression=parquet_compression
            ) as writer:
                for i in range(n_init):
                    frame = assemble_ensemble_mean_initialization(
                        forecast,
                        observations,
                        station_features,
                        init_index=i,
                        split_arrays=split_arrays,
                        default_split_scheme=default_split_scheme,
                        initial_condition_aliases=aliases,
                        historical_lowflow_floor=lowflow_floor,
                    )
                    writer.write(frame)
                    counts["rows"] += len(frame)
                    counts["target"] += int(frame["target_available"].sum())
                    counts["metric"] += int(frame["metric_eligible"].sum())
                    counts["train"] += int(frame["train_eligible"].sum())
                    counts["test_metric"] += int(frame["test_metric_eligible"].sum())
                    for key, value in frame["split"].value_counts().items():
                        split_counts[str(key)] = split_counts.get(str(key), 0) + int(value)

            if write_member_level:
                output_member_dir = Path(output_member_dir)
                output_member_dir.mkdir(parents=True, exist_ok=True)
                with xr.open_dataset(member_path) as members:
                    if members.sizes["init_time"] < n_init:
                        raise ValueError("Member forecast has fewer initializations than ensemble mean.")
                    init_times = _forecast_init_times(forecast)
                    for i in range(n_init):
                        frame = _member_initialization_frame(
                            members,
                            forecast,
                            observations,
                            station_features,
                            init_index=i,
                            split_arrays=split_arrays,
                            default_split_scheme=default_split_scheme,
                            initial_condition_aliases=aliases,
                            historical_lowflow_floor=lowflow_floor,
                        )
                        stamp = init_times[i]
                        year_dir = output_member_dir / f"init_year={stamp.year:04d}"
                        year_dir.mkdir(parents=True, exist_ok=True)
                        frame.to_parquet(
                            year_dir / f"part-{stamp:%Y%m}.parquet",
                            index=False,
                            compression=parquet_compression,
                        )

            diagnostics = DatasetBuildDiagnostics(
                continent=continent,
                n_stations=len(station_features),
                n_initializations=n_init,
                n_leads=forecast.sizes["lead"],
                n_rows=counts["rows"],
                n_rows_with_target=counts["target"],
                n_metric_eligible_rows=counts["metric"],
                n_train_eligible_rows=counts["train"],
                n_test_metric_eligible_rows=counts["test_metric"],
                default_split_scheme=default_split_scheme,
                split_counts=split_counts,
                station_split_test_fraction=split_diag.station_test_fraction,
                network_split_test_fraction=split_diag.network_test_fraction,
                temporal_test_start=split_diag.temporal_test_start,
                temporal_purge_start=split_diag.temporal_purge_start,
                temporal_latest_target_init=split_diag.temporal_latest_target_init,
                dor_available=dor_available,
                member_level_written=write_member_level,
            )
            Path(qc_path).parent.mkdir(parents=True, exist_ok=True)
            Path(qc_path).write_text(json.dumps(asdict(diagnostics), indent=2), encoding="utf-8")
            return diagnostics
    finally:
        if regulation_context is not None:
            regulation_context.close()
        if historical_monthly_context is not None:
            historical_monthly_context.close()
