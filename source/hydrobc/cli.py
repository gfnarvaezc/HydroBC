"""Command-line interface for HydroBC."""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd
import xarray as xr
from dataclasses import asdict
from pathlib import Path

from hydrobc.config import load_config, resolve_path
from hydrobc.dataset import build_ml_parquet_products
from hydrobc.global_dataset import build_global_dataset
from hydrobc.descriptors import build_static_descriptors, write_static_descriptors
from hydrobc.historical import build_historical_products, write_netcdf4
from hydrobc.forecast import (
    build_hype_forecast_products,
    diagnostics_to_dict as forecast_diagnostics_to_dict,
    forecast_specs_from_config,
    target_subids_from_observations,
)
from hydrobc.landcover import load_landcover_mapping
from hydrobc.observation_mapping import GaugeMappingConfig, map_gauges_to_hype
from hydrobc.observations import build_premapped_observation_products
from hydrobc.regulation import build_regulation_descriptors, write_regulation_products
from hydrobc.training import (
    predict_members_with_mean_shift,
    predict_members_with_mean_shift_from_forecast,
    predict_parquet,
    train_xgboost_models,
)
from hydrobc.evaluation import (
    EvaluationDiagnostics,
    forecast_metric_table,
    forecast_verification_cases,
    historical_metric_table,
    reliability_table,
)
from hydrobc.signatures import SignatureConfig
from hydrobc.sources.hype.geodata import read_geodata
from hydrobc.topology import RiverTopology


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def _repository_root(config_path: Path) -> Path:
    # configs/wwhype.yaml -> repository root
    if config_path.parent.name == "configs":
        return config_path.parent.parent.resolve()
    return Path.cwd().resolve()


def _geodata_path(args: argparse.Namespace, config: dict, repo_root: Path) -> Path:
    if getattr(args, "geodata", None):
        return Path(args.geodata).resolve()
    geodata_value = config["paths"]["geodata"].get(args.continent)
    if geodata_value is None:
        raise KeyError(f"No GeoData path configured for continent '{args.continent}'.")
    return resolve_path(geodata_value, repo_root)


def build_static(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)
    geodata_path = _geodata_path(args, config, repo_root)

    static_dir = resolve_path(config["paths"]["outputs"]["static"], repo_root)
    qc_dir = resolve_path(config["paths"]["outputs"]["qc"], repo_root)
    output_path = (
        Path(args.output).resolve()
        if args.output
        else static_dir / f"static_descriptors_{args.continent}.nc"
    )
    report_path = qc_dir / f"topology_static_qc_{args.continent}.json"

    logging.info("Reading GeoData: %s", geodata_path)
    geodata = read_geodata(geodata_path)
    logging.info(
        "Detected %d subbasins and %d SLC classes",
        geodata.n_subbasins,
        len(geodata.slc_columns),
    )

    terminal_codes = tuple(config["hype"].get("terminal_downstream_codes", [-9999]))
    topology = RiverTopology.from_geodata(geodata.table, terminal_codes=terminal_codes)
    top_diag = topology.diagnostics()

    qc_config = config["qc"]["topology"]
    static_config = config["static_descriptors"]
    weighted_columns = tuple(static_config["weighted_mean_columns"])

    landcover_mapping = None
    if bool(static_config.get("merged_landcover_enabled", False)):
        mapping_value = static_config.get("merged_landcover_mapping")
        if not mapping_value:
            raise ValueError(
                "merged_landcover_enabled=true but no merged_landcover_mapping is configured."
            )
        mapping_path = resolve_path(mapping_value, repo_root)
        logging.info("Loading merged land-cover mapping: %s", mapping_path)
        landcover_mapping = load_landcover_mapping(mapping_path)

    dataset, static_diag = build_static_descriptors(
        geodata=geodata,
        topology=topology,
        weighted_mean_columns=weighted_columns,
        area_relative_tolerance=float(qc_config["area_relative_tolerance"]),
        slc_sum_tolerance=float(qc_config["slc_sum_tolerance"]),
        merged_landcover_mapping=landcover_mapping,
    )

    write_static_descriptors(dataset, output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "continent": args.continent,
        "geodata": str(geodata_path),
        "output": str(output_path),
        "topology": asdict(top_diag),
        "static_qc": asdict(static_diag),
        "thresholds": qc_config,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nWW-HYPE topology/static validation")
    print("----------------------------------")
    print(f"Continent:                     {args.continent}")
    print(f"Subbasins read:                {top_diag.n_subbasins}")
    print(f"Terminal subbasins:            {top_diag.n_terminal_subbasins}")
    print(f"Independent networks:          {top_diag.n_networks}")
    print(f"Invalid MAINDOWN references:   {top_diag.n_invalid_downstream}")
    print(f"Cycle nodes:                   {top_diag.n_cycle_nodes}")
    print()
    print("Accumulated-area validation (vs AREA + UPAREA):")
    print(f"  median relative error:       {static_diag.area_rel_error_median:.6g}")
    print(f"  95th percentile:             {static_diag.area_rel_error_p95:.6g}")
    print(f"  99th percentile:             {static_diag.area_rel_error_p99:.6g}")
    print(f"  maximum:                     {static_diag.area_rel_error_max:.6g}")
    print(f"  within tolerance:            {100*static_diag.area_within_tolerance_fraction:.2f}%")
    print()
    print("SLC fraction validation:")
    print(f"  max local |sum(SLC)-1|:      {static_diag.local_slc_sum_error_max:.6g}")
    print(f"  max basin |sum(SLC)-1|:      {static_diag.basin_slc_sum_error_max:.6g}")
    print(f"  within tolerance:            {100*static_diag.slc_within_tolerance_fraction:.2f}%")
    if landcover_mapping is not None:
        print()
        print("Merged land-cover validation:")
        print(f"  classes:                     {len(landcover_mapping.class_order)}")
        print(f"  max basin |sum(LC)-1|:       {static_diag.landcover_sum_error_max:.6g}")
        print(
            f"  within tolerance:            "
            f"{100*static_diag.landcover_within_tolerance_fraction:.2f}%"
        )
    print()
    print(f"NetCDF: {output_path}")
    print(f"QC JSON: {report_path}")

    area_pass = static_diag.area_within_tolerance_fraction == 1.0
    slc_pass = static_diag.slc_within_tolerance_fraction == 1.0
    landcover_pass = (
        landcover_mapping is None
        or static_diag.landcover_within_tolerance_fraction == 1.0
    )
    print(f"STATUS: {'PASS' if area_pass and slc_pass and landcover_pass else 'CHECK'}")
    return 0


def build_historical(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)
    geodata_path = _geodata_path(args, config, repo_root)

    if args.historical_dir:
        historical_dir = Path(args.historical_dir).resolve()
    else:
        value = config["paths"].get("historical", {}).get(args.continent)
        if value is None:
            raise KeyError(
                f"No historical directory configured for continent '{args.continent}'. "
                "Use --historical-dir or set paths.historical in the YAML file."
            )
        historical_dir = resolve_path(value, repo_root)

    output_cfg = config["paths"]["outputs"]
    historical_out = resolve_path(output_cfg["historical"], repo_root)
    qc_dir = resolve_path(output_cfg["qc"], repo_root)
    historical_out.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)

    monthly_path = historical_out / f"historical_monthly_{args.continent}.nc"
    descriptor_path = historical_out / f"historical_descriptors_{args.continent}.nc"
    init_path = historical_out / f"initial_conditions_{args.continent}.nc"
    report_path = qc_dir / f"historical_qc_{args.continent}.json"

    logging.info("Reading GeoData: %s", geodata_path)
    geodata = read_geodata(geodata_path)
    terminal_codes = tuple(config["hype"].get("terminal_downstream_codes", [-9999]))
    topology = RiverTopology.from_geodata(geodata.table, terminal_codes=terminal_codes)

    hist_cfg = config["historical"]
    period = hist_cfg["climatology_period"]
    sig_cfg = hist_cfg.get("signatures", {})
    signature_config = SignatureConfig(
        min_valid_fraction=float(sig_cfg.get("min_valid_fraction", 0.80)),
        min_valid_years=int(sig_cfg.get("min_valid_years", 5)),
        min_valid_days=int(sig_cfg.get("min_valid_days", 365)),
        min_peaks=int(sig_cfg.get("min_peaks", 10)),
        bfi_alpha=float(sig_cfg.get("bfi_alpha", 0.925)),
        hpc_threshold_multiplier=float(sig_cfg.get("hpc_threshold_multiplier", 3.0)),
        undefined_pd_policy=str(sig_cfg.get("undefined_pd_policy", "nan")),
        undefined_limb_policy=str(sig_cfg.get("undefined_limb_policy", "nan")),
        quantile_block_size=int(sig_cfg.get("quantile_block_size", 512)),
    )

    logging.info("Processing historical HYPE directory: %s", historical_dir)
    monthly_ds, descriptor_ds, init_ds, qc = build_historical_products(
        geodata,
        topology,
        historical_dir,
        start_year=int(period["start_year"]),
        end_year=int(period["end_year"]),
        initialization_day=int(hist_cfg.get("initialization_day", 1)),
        chunksize=int(hist_cfg.get("reader_chunksize_days", 64)),
        missing_value=float(hist_cfg.get("missing_value", -9999.0)),
        monthly_min_daily_fraction=float(hist_cfg.get("monthly_min_daily_fraction", 1.0)),
        require_daily_continuity=bool(hist_cfg.get("require_daily_continuity", True)),
        signature_config=signature_config,
    )

    logging.info("Writing monthly history: %s", monthly_path)
    write_netcdf4(monthly_ds, monthly_path)
    logging.info("Writing historical descriptors: %s", descriptor_path)
    write_netcdf4(descriptor_ds, descriptor_path)
    logging.info("Writing initialization conditions: %s", init_path)
    write_netcdf4(init_ds, init_path)

    report = {
        "continent": args.continent,
        "geodata": str(geodata_path),
        "historical_dir": str(historical_dir),
        "outputs": {
            "monthly": str(monthly_path),
            "descriptors": str(descriptor_path),
            "initial_conditions": str(init_path),
        },
        "qc": asdict(qc),
        "signature_config": asdict(signature_config),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nWW-HYPE historical processing")
    print("-------------------------------")
    print(f"Continent:                     {args.continent}")
    print(f"Period:                        {qc.climatology_start} to {qc.climatology_end}")
    print(f"Monthly records:               {qc.n_months}")
    print(f"Initialization dates:          {qc.n_initializations}")
    print(f"Monthly NetCDF:                {monthly_path}")
    print(f"Descriptor NetCDF:             {descriptor_path}")
    print(f"Initial-condition NetCDF:      {init_path}")
    print(f"QC JSON:                       {report_path}")
    print("STATUS: completed; inspect QC JSON for per-variable coverage")
    return 0


def _signature_config_from_mapping(mapping: dict) -> SignatureConfig:
    return SignatureConfig(
        min_valid_fraction=float(mapping.get("min_valid_fraction", 0.80)),
        min_valid_years=int(mapping.get("min_valid_years", 5)),
        min_valid_days=int(mapping.get("min_valid_days", 365)),
        min_peaks=int(mapping.get("min_peaks", 10)),
        bfi_alpha=float(mapping.get("bfi_alpha", 0.925)),
        hpc_threshold_multiplier=float(mapping.get("hpc_threshold_multiplier", 3.0)),
        undefined_pd_policy=str(mapping.get("undefined_pd_policy", "nan")),
        undefined_limb_policy=str(mapping.get("undefined_limb_policy", "nan")),
        quantile_block_size=int(mapping.get("quantile_block_size", 512)),
    )


def build_observations(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)
    geodata_path = _geodata_path(args, config, repo_root)

    if args.qobs:
        qobs_path = Path(args.qobs).resolve()
    else:
        value = config.get("paths", {}).get("observations", {}).get("premapped_qobs")
        if value is None:
            raise KeyError(
                "No pre-mapped Qobs path configured. Use --qobs or set "
                "paths.observations.premapped_qobs in the YAML file."
            )
        qobs_path = resolve_path(value, repo_root)

    obs_cfg = config.get("observations", {})
    area_cfg = obs_cfg.get("area", {})
    if args.area_metadata:
        area_metadata_path: Path | None = Path(args.area_metadata).resolve()
    else:
        value = area_cfg.get("metadata_path")
        area_metadata_path = None if value in (None, "") else resolve_path(value, repo_root)

    outputs = config["paths"]["outputs"]
    obs_out = resolve_path(outputs["observations"], repo_root)
    qc_dir = resolve_path(outputs["qc"], repo_root)
    obs_out.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)

    daily_path = obs_out / f"observations_daily_{args.continent}.nc"
    monthly_path = obs_out / f"observations_monthly_{args.continent}.nc"
    signature_path = obs_out / f"observed_signatures_{args.continent}.nc"
    report_path = qc_dir / f"observations_qc_{args.continent}.json"

    logging.info("Reading GeoData: %s", geodata_path)
    geodata = read_geodata(geodata_path)
    terminal_codes = tuple(config["hype"].get("terminal_downstream_codes", [-9999]))
    topology = RiverTopology.from_geodata(geodata.table, terminal_codes=terminal_codes)

    qc_cfg = config["qc"]["observations"]
    hindcast = config["project"]["hindcast_period"]
    signature_cfg = _signature_config_from_mapping(obs_cfg.get("signatures", {}))

    logging.info("Processing pre-mapped Qobs: %s", qobs_path)
    daily_ds, monthly_ds, signature_ds, diagnostics = build_premapped_observation_products(
        qobs_path,
        geodata,
        topology,
        observed_area_path=area_metadata_path,
        allow_model_area_proxy=bool(area_cfg.get("allow_model_area_proxy", True)),
        missing_value=float(obs_cfg.get("missing_value", -9999.0)),
        chunksize=int(obs_cfg.get("reader_chunksize_days", 64)),
        monthly_completeness=float(qc_cfg.get("monthly_completeness", 0.75)),
        min_valid_years_by_calendar_month=int(
            qc_cfg.get("min_valid_years_by_calendar_month", 5)
        ),
        constant_diff_atol=float(qc_cfg.get("constant_diff_atol", 1.0e-12)),
        constant_diff_rtol=float(qc_cfg.get("constant_diff_rtol", 1.0e-10)),
        evaluation_start_year=int(hindcast["start_year"]),
        evaluation_end_year=int(hindcast["end_year"]),
        signature_config=signature_cfg,
    )

    write_netcdf4(daily_ds, daily_path)
    write_netcdf4(monthly_ds, monthly_path)
    write_netcdf4(signature_ds, signature_path)

    report = {
        "continent": args.continent,
        "geodata": str(geodata_path),
        "qobs": str(qobs_path),
        "area_metadata": None if area_metadata_path is None else str(area_metadata_path),
        "outputs": {
            "daily": str(daily_path),
            "monthly": str(monthly_path),
            "signatures": str(signature_path),
        },
        "qc": asdict(diagnostics),
        "thresholds": qc_cfg,
        "signature_config": asdict(signature_cfg),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nWW-HYPE observation processing")
    print("-------------------------------")
    print(f"Continent:                     {args.continent}")
    print(f"Qobs source SUBIDs:            {diagnostics.source_subids}")
    print(f"Matched stations:              {diagnostics.matched_stations}")
    print(f"Source date rows:              {diagnostics.source_rows}")
    print(f"Source period:                 {diagnostics.first_date} to {diagnostics.last_date}")
    print(
        f"Date coverage across span:     "
        f"{100*diagnostics.source_date_coverage_fraction:.2f}%"
    )
    print(f"Negative values removed:       {diagnostics.negative_values_removed}")
    print(f"Constant stations excluded:    {diagnostics.stations_constant}")
    print(f"Stations retained:             {diagnostics.stations_retained}")
    print(f"Model-area proxies:            {diagnostics.area_model_proxy_stations}")
    print(
        "Valid station-month pairs:     "
        f"{diagnostics.valid_evaluation_station_month_pairs}"
    )
    print(f"Daily NetCDF:                  {daily_path}")
    print(f"Monthly NetCDF:                {monthly_path}")
    print(f"Observed signatures NetCDF:    {signature_path}")
    print(f"QC JSON:                       {report_path}")
    print("STATUS: completed; inspect QC JSON before training")
    return 0


def build_forecast(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)
    geodata_path = _geodata_path(args, config, repo_root)

    forecast_cfg = config.get("forecast", {})
    hindcast = config["project"]["hindcast_period"]
    start_year = int(hindcast["start_year"])
    end_year = int(hindcast["end_year"])

    if args.forecast_root:
        forecast_root = Path(args.forecast_root).resolve()
    else:
        value = config.get("paths", {}).get("forecast", {}).get("root")
        if value is None:
            raise KeyError(
                "No forecast root configured. Use --forecast-root or set paths.forecast.root."
            )
        forecast_root = resolve_path(value, repo_root)

    logging.info("Reading GeoData: %s", geodata_path)
    geodata = read_geodata(geodata_path)
    terminal_codes = tuple(config["hype"].get("terminal_downstream_codes", [-9999]))
    topology = RiverTopology.from_geodata(geodata.table, terminal_codes=terminal_codes)
    all_subids = geodata.table["SUBID"].to_numpy(dtype="int64")

    if args.all_subids:
        target_subids = all_subids
        target_scope = "all_model_subids"
        observations_path = None
    else:
        if args.observations:
            observations_path = Path(args.observations).resolve()
        else:
            obs_dir = resolve_path(config["paths"]["outputs"]["observations"], repo_root)
            observations_path = obs_dir / f"observations_monthly_{args.continent}.nc"
        target_subids = target_subids_from_observations(observations_path, all_subids)
        target_scope = "observed_subids"

    if args.initial_conditions:
        initial_conditions_path: Path | None = Path(args.initial_conditions).resolve()
    elif args.no_initial_conditions:
        initial_conditions_path = None
    else:
        historical_out = resolve_path(config["paths"]["outputs"]["historical"], repo_root)
        initial_conditions_path = historical_out / f"initial_conditions_{args.continent}.nc"

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else resolve_path(config["paths"]["outputs"]["forecast"], repo_root)
    )
    qc_dir = resolve_path(config["paths"]["outputs"]["qc"], repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)

    members_path = output_dir / f"forecast_members_{args.continent}.nc"
    mean_path = output_dir / f"forecast_ensemble_mean_{args.continent}.nc"
    manifest_path = output_dir / f"forecast_manifest_{args.continent}.csv"
    report_path = qc_dir / f"forecast_qc_{args.continent}.json"

    logging.info(
        "Building WW-HYPE forecast products for %d target SUBIDs from %s",
        len(target_subids),
        forecast_root,
    )
    forecast_specs = forecast_specs_from_config(forecast_cfg)
    diagnostics = build_hype_forecast_products(
        forecast_root=forecast_root,
        continent=args.continent,
        geodata=geodata,
        topology=topology,
        target_subids=target_subids,
        member_path=members_path,
        ensemble_mean_path=mean_path,
        manifest_path=manifest_path,
        initial_conditions_path=initial_conditions_path,
        start_year=start_year,
        end_year=end_year,
        member_count=int(forecast_cfg.get("selected_member_count", 25)),
        forecast_length_months=int(forecast_cfg.get("forecast_length_months", 7)),
        merged_filename=str(forecast_cfg.get("merged_filename", "time_output_merged.txt")),
        missing_value=float(forecast_cfg.get("missing_value", -9999.0)),
        ensemble_min_valid_member_fraction=float(
            forecast_cfg.get("ensemble_min_valid_member_fraction", 1.0)
        ),
        strict_manifest=(
            False if args.allow_incomplete_manifest else bool(forecast_cfg.get("strict_manifest", True))
        ),
        target_scope=target_scope,
        max_initializations=args.max_initializations,
        variable_specs=forecast_specs,
    )

    report = {
        "continent": args.continent,
        "geodata": str(geodata_path),
        "forecast_root": str(forecast_root),
        "observations": None if observations_path is None else str(observations_path),
        "initial_conditions": (
            None if initial_conditions_path is None else str(initial_conditions_path)
        ),
        "outputs": {
            "members": str(members_path),
            "ensemble_mean": str(mean_path),
            "manifest": str(manifest_path),
        },
        "qc": forecast_diagnostics_to_dict(diagnostics),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nWW-HYPE seasonal forecast processing")
    print("------------------------------------")
    print(f"Continent:                     {args.continent}")
    print(f"Target scope:                  {diagnostics.target_scope}")
    print(f"Target SUBIDs:                 {diagnostics.n_target_subids}")
    print(f"Initializations processed:     {diagnostics.n_initializations}")
    print(f"Selected members/init:         {diagnostics.n_selected_members}")
    print(f"Forecast months/init:          {diagnostics.forecast_length_months}")
    print(f"Archive members min/max:       {diagnostics.manifest.min_available_members}/"
          f"{diagnostics.manifest.max_available_members}")
    print(f"Member NetCDF:                 {members_path}")
    print(f"Ensemble-mean NetCDF:          {mean_path}")
    print(f"Manifest CSV:                  {manifest_path}")
    print(f"QC JSON:                       {report_path}")
    print("STATUS: completed; inspect QC JSON before Phase 5")
    return 0



def build_dataset(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)

    outputs = config["paths"]["outputs"]
    static_dir = resolve_path(outputs["static"], repo_root)
    historical_dir = resolve_path(outputs["historical"], repo_root)
    observations_dir = resolve_path(outputs["observations"], repo_root)
    forecast_dir = resolve_path(outputs["forecast"], repo_root)
    dataset_dir = resolve_path(outputs["dataset"], repo_root)
    qc_dir = resolve_path(outputs["qc"], repo_root)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)

    static_path = (
        Path(args.static).resolve()
        if args.static
        else static_dir / f"static_descriptors_{args.continent}.nc"
    )
    historical_path = (
        Path(args.historical_descriptors).resolve()
        if args.historical_descriptors
        else historical_dir / f"historical_descriptors_{args.continent}.nc"
    )
    historical_monthly_path = historical_dir / f"historical_monthly_{args.continent}.nc"
    observations_path = (
        Path(args.observations).resolve()
        if args.observations
        else observations_dir / f"observations_monthly_{args.continent}.nc"
    )
    ensemble_path = (
        Path(args.ensemble_mean).resolve()
        if args.ensemble_mean
        else forecast_dir / f"forecast_ensemble_mean_{args.continent}.nc"
    )
    member_path = (
        Path(args.members).resolve()
        if args.members
        else forecast_dir / f"forecast_members_{args.continent}.nc"
    )

    dataset_cfg = config.get("dataset", {})
    split_cfg = dataset_cfg.get("split", {})
    temporal_cfg = split_cfg.get("temporal", {})

    regulation_path = None
    if args.regulation:
        regulation_path = Path(args.regulation).resolve()
    else:
        value = dataset_cfg.get("regulation_path")
        if value not in (None, ""):
            regulation_path = resolve_path(value, repo_root)
        else:
            candidate = resolve_path(config["paths"]["outputs"]["regulation"], repo_root) / f"regulation_descriptors_{args.continent}.nc"
            if candidate.exists():
                regulation_path = candidate

    write_members = bool(dataset_cfg.get("write_member_level_by_default", False))
    if args.include_members:
        write_members = True
    if args.mean_only:
        write_members = False

    mean_output = dataset_dir / f"ml_ensemble_mean_{args.continent}.parquet"
    station_output = dataset_dir / f"station_features_{args.continent}.parquet"
    member_output = dataset_dir / f"ml_members_{args.continent}"
    manifest_output = dataset_dir / f"feature_manifest_{args.continent}.json"
    qc_output = qc_dir / f"dataset_qc_{args.continent}.json"

    diagnostics = build_ml_parquet_products(
        continent=args.continent,
        ensemble_mean_path=ensemble_path,
        member_path=member_path,
        observations_path=observations_path,
        static_path=static_path,
        historical_descriptors_path=historical_path,
        historical_monthly_path=historical_monthly_path,
        regulation_path=regulation_path,
        output_mean_path=mean_output,
        output_station_path=station_output,
        output_member_dir=member_output,
        feature_manifest_path=manifest_output,
        qc_path=qc_output,
        default_split_scheme=str(split_cfg.get("default_scheme", "network_holdout")),
        test_fraction=float(split_cfg.get("test_fraction", 0.20)),
        random_seed=int(split_cfg.get("random_seed", 42)),
        temporal_test_years=int(temporal_cfg.get("test_years", 5)),
        temporal_purge_months=int(temporal_cfg.get("purge_months", 6)),
        temporal_test_start=temporal_cfg.get("test_start"),
        n_cv_folds=int(split_cfg.get("n_cv_folds", 5)),
        parquet_compression=str(dataset_cfg.get("parquet_compression", "zstd")),
        write_member_level=write_members,
        initial_condition_aliases=dataset_cfg.get("initial_condition_aliases", {}),
        max_initializations=args.max_initializations,
        historical_lowflow_floor_quantile=float(
            config.get("training", {}).get("xgboost", {}).get("prediction_floor", {}).get("historical_quantile", 0.01)
        ),
    )

    print("\nHydroBC Phase-5 ML dataset")
    print("---------------------------")
    print(f"Continent:                     {diagnostics.continent}")
    print(f"Stations:                      {diagnostics.n_stations}")
    print(f"Initializations:               {diagnostics.n_initializations}")
    print(f"Leads:                         {diagnostics.n_leads}")
    print(f"Rows:                          {diagnostics.n_rows}")
    print(f"Rows with target:              {diagnostics.n_rows_with_target}")
    print(f"Metric-eligible rows:          {diagnostics.n_metric_eligible_rows}")
    print(f"Train-eligible rows:           {diagnostics.n_train_eligible_rows}")
    print(f"Test metric rows:              {diagnostics.n_test_metric_eligible_rows}")
    print(f"Default split:                 {diagnostics.default_split_scheme}")
    print(f"Temporal test start*:          {diagnostics.temporal_test_start}")
    print(f"Temporal purge start*:         {diagnostics.temporal_purge_start}")
    print("  *Diagnostic for temporal_holdout; may be non-informative in truncated smoke runs.")
    print(f"DoR available:                 {diagnostics.dor_available}")
    print(f"Ensemble-mean Parquet:         {mean_output}")
    print(f"Station feature Parquet:       {station_output}")
    if write_members:
        print(f"Member Parquet dataset:        {member_output}")
    print(f"Feature manifest:              {manifest_output}")
    print(f"QC JSON:                       {qc_output}")
    print("STATUS: completed; inspect feature manifest and QC before Phase 6")
    return 0




def build_global_dataset_cli(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)
    dataset_cfg = config.get("dataset", {})
    split_cfg = dataset_cfg.get("split", {})

    inputs: dict[str, Path] = {}
    for item in args.input:
        if "=" not in item:
            raise ValueError("Each --input must use CONTINENT=PARQUET syntax.")
        continent, value = item.split("=", 1)
        continent = continent.strip()
        if not continent:
            raise ValueError("Continent name cannot be empty in --input.")
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (repo_root / path).resolve()
        inputs[continent] = path

    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = (repo_root / output_dir).resolve()
    qc_path = output_dir / "global_dataset_qc.json"

    diagnostics = build_global_dataset(
        inputs=inputs,
        output_dir=output_dir,
        default_split_scheme=args.split_scheme
        or str(split_cfg.get("default_scheme", "network_holdout")),
        test_fraction=float(
            args.test_fraction
            if args.test_fraction is not None
            else split_cfg.get("test_fraction", 0.20)
        ),
        random_seed=int(split_cfg.get("random_seed", 42)),
        n_cv_folds=int(split_cfg.get("n_cv_folds", 5)),
        parquet_compression=str(dataset_cfg.get("parquet_compression", "zstd")),
        qc_path=qc_path,
    )

    print("\nHydroBC global pooled Phase-5 dataset")
    print("-------------------------------------")
    print(f"Continents:                    {', '.join(diagnostics.continents)}")
    print(f"Default split:                 {diagnostics.default_split_scheme}")
    print(f"Stations:                      {diagnostics.n_stations}")
    print(f"Networks:                      {diagnostics.n_networks}")
    print(f"Rows:                          {diagnostics.n_rows}")
    print(f"Rows with target:              {diagnostics.n_rows_with_target}")
    print(f"Train-eligible rows:           {diagnostics.n_train_eligible_rows}")
    print(f"Test metric rows:              {diagnostics.n_test_metric_eligible_rows}")
    print(f"Station train/test:            {diagnostics.station_train_count}/{diagnostics.station_test_count}")
    print(f"Network train/test:            {diagnostics.network_train_count}/{diagnostics.network_test_count}")
    print(f"Network overlap:               {diagnostics.network_overlap}")
    print(f"Pooled parts:                  {output_dir / 'global_mean_parts'}")
    print(f"Global feature manifest:       {output_dir / 'feature_manifest_global.json'}")
    print(f"QC JSON:                       {qc_path}")
    print("STATUS: completed; inspect per-continent counts before Phase 6")
    return 0

def build_regulation(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)
    geodata_path = _geodata_path(args, config, repo_root)
    geodata = read_geodata(geodata_path)
    terminal_codes = tuple(config["hype"].get("terminal_downstream_codes", [-9999]))
    topology = RiverTopology.from_geodata(geodata.table, terminal_codes=terminal_codes)

    reg_cfg = config.get("regulation", {})
    paths_cfg = config.get("paths", {})

    lake_value = args.lakes or reg_cfg.get("lake_table")
    if not lake_value:
        raise ValueError("A lake table is required: use --lakes or regulation.lake_table.")
    lake_path = Path(lake_value).resolve() if Path(str(lake_value)).is_absolute() else resolve_path(str(lake_value), repo_root)

    basin_value = args.basins or paths_cfg.get("basins", {}).get(args.continent)
    if not basin_value:
        raise ValueError("HYPE basin polygons are required: use --basins or paths.basins.<continent>.")
    basin_path = Path(basin_value).resolve() if Path(str(basin_value)).is_absolute() else resolve_path(str(basin_value), repo_root)

    gldas_cfg = reg_cfg.get("gldas", {})
    runoff_value = args.gldas_runoff or gldas_cfg.get("path")
    if not runoff_value:
        raise ValueError("GLDAS runoff is required: use --gldas-runoff or regulation.gldas.path.")
    runoff_path = Path(runoff_value).resolve() if Path(str(runoff_value)).is_absolute() else resolve_path(str(runoff_value), repo_root)

    hype_runoff_value = args.hype_runoff or reg_cfg.get("hype_runoff", {}).get("path")
    hype_runoff_path = None
    if hype_runoff_value:
        hype_runoff_path = Path(hype_runoff_value).resolve() if Path(str(hype_runoff_value)).is_absolute() else resolve_path(str(hype_runoff_value), repo_root)

    output_dir = resolve_path(config["paths"]["outputs"]["regulation"], repo_root)
    qc_dir = resolve_path(config["paths"]["outputs"]["qc"], repo_root)
    netcdf_path = output_dir / f"regulation_descriptors_{args.continent}.nc"
    mapping_path = output_dir / f"lake_hype_mapping_{args.continent}.parquet"
    qc_path = qc_dir / f"regulation_qc_{args.continent}.json"

    dataset, mapping, diagnostics = build_regulation_descriptors(
        geodata=geodata,
        topology=topology,
        lake_table_path=lake_path,
        basin_path=basin_path,
        gldas_runoff_path=runoff_path,
        lake_types=tuple(reg_cfg.get("lake_types", [1, 2, 3])),
        gldas_runoff_variable=gldas_cfg.get("runoff_variable"),
        gldas_conversion_factor_to_mm=gldas_cfg.get("conversion_factor_to_mm"),
        gldas_start_year=gldas_cfg.get("start_year"),
        gldas_end_year=gldas_cfg.get("end_year"),
        hype_runoff_path=hype_runoff_path,
        hype_runoff_variable=str(reg_cfg.get("hype_runoff", {}).get("variable", "CRUN_annual_mean_mm")),
        nearest_lake_distance_km=float(reg_cfg.get("mapping", {}).get("nearest_max_distance_km", 100.0)),
        projected_crs=str(reg_cfg.get("mapping", {}).get("projected_crs", "EPSG:6933")),
    )
    write_regulation_products(
        dataset, mapping, diagnostics,
        netcdf_path=netcdf_path, mapping_path=mapping_path, qc_path=qc_path
    )

    print("\nHydroBC regulation descriptors")
    print("-------------------------------")
    print(f"Continent:                     {args.continent}")
    print(f"Lakes source/kept/mapped:      {diagnostics.n_lakes_source}/{diagnostics.n_lakes_kept}/{diagnostics.n_lakes_mapped}")
    print(f"GLDAS variable:                {diagnostics.gldas_variable}")
    print(f"GLDAS period:                  {diagnostics.gldas_years}")
    print(f"Finite DoR_GLDAS:              {diagnostics.n_finite_dor_gldas}")
    print(f"DoR_GLDAS > 1:                {diagnostics.n_dor_gldas_gt_one}")
    print(f"HYPE runoff sensitivity:       {diagnostics.hype_runoff_available}")
    print(f"NetCDF:                        {netcdf_path}")
    print(f"Lake mapping:                  {mapping_path}")
    print(f"QC JSON:                       {qc_path}")
    return 0


def train_xgb(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)
    dataset_dir = resolve_path(config["paths"]["outputs"]["dataset"], repo_root)
    forecast_dir = resolve_path(config["paths"]["outputs"]["forecast"], repo_root)
    model_root = resolve_path(config["paths"]["outputs"]["models"], repo_root)
    qc_dir = resolve_path(config["paths"]["outputs"]["qc"], repo_root)
    training_cfg = dict(config.get("training", {}))

    model_mode = args.model_mode or str(training_cfg.get("default_model_mode", "global"))
    ensemble_strategy = args.ensemble_strategy or str(training_cfg.get("ensemble_strategy", {}).get("default", "mean"))
    target_mode = args.target_mode or str(training_cfg.get("target", {}).get("mode", "direct"))

    if ensemble_strategy == "mean":
        training_path = Path(args.dataset).resolve() if args.dataset else dataset_dir / f"ml_ensemble_mean_{args.continent}.parquet"
    elif ensemble_strategy == "members":
        training_path = Path(args.dataset).resolve() if args.dataset else dataset_dir / f"ml_members_{args.continent}"
    else:
        raise ValueError(f"Unknown ensemble strategy: {ensemble_strategy}")
    manifest_path = Path(args.manifest).resolve() if args.manifest else dataset_dir / f"feature_manifest_{args.continent}.json"
    output_dir = model_root / args.continent / f"{model_mode}_{ensemble_strategy}_{target_mode}"
    qc_path = qc_dir / f"training_qc_{args.continent}_{model_mode}_{ensemble_strategy}_{target_mode}.json"

    xgb_cfg = dict(training_cfg.get("xgboost", {}))
    xgb_cfg["split_scheme"] = str(config.get("dataset", {}).get("split", {}).get("default_scheme", "network_holdout"))
    run = train_xgboost_models(
        continent=args.continent,
        training_parquet=training_path,
        feature_manifest_path=manifest_path,
        model_output_dir=output_dir,
        qc_path=qc_path,
        model_mode=model_mode,
        ensemble_strategy=ensemble_strategy,
        target_mode=target_mode,
        training_cfg=xgb_cfg,
        initial_month=args.initial_month,
    )
    print("\nHydroBC Phase-6 XGBoost training")
    print("--------------------------------")
    print(f"Continent:                     {run.continent}")
    print(f"Model mode:                    {run.model_mode}")
    print(f"Ensemble strategy:             {run.ensemble_strategy}")
    print(f"Target mode:                   {run.target_mode}")
    print(f"Objective:                     {xgb_cfg.get('objective', 'reg:squarederror')}")
    print(f"Early-stopping strategy:       {xgb_cfg.get('early_stopping_strategy', 'multifold_cv')}")
    print(f"Models trained:                {', '.join(run.models_trained)}")
    print(f"Feature scaling:               {run.feature_scaling}")
    print(f"Total model fit time (s):      {run.total_fit_seconds:.2f}")
    print(f"Training wall time (s):        {run.training_wall_seconds:.2f}")
    print(f"Model directory:               {output_dir}")
    print(f"QC JSON:                       {qc_path}")
    return 0


def predict_xgb(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)
    dataset_dir = resolve_path(config["paths"]["outputs"]["dataset"], repo_root)
    forecast_dir = resolve_path(config["paths"]["outputs"]["forecast"], repo_root)
    model_root = resolve_path(config["paths"]["outputs"]["models"], repo_root)
    prediction_root = resolve_path(config["paths"]["outputs"]["predictions"], repo_root)
    training_cfg = config.get("training", {})
    model_mode = args.model_mode or str(training_cfg.get("default_model_mode", "global"))
    ensemble_strategy = args.trained_ensemble_strategy or str(training_cfg.get("ensemble_strategy", {}).get("default", "mean"))
    target_mode = args.target_mode or str(training_cfg.get("target", {}).get("mode", "direct"))
    model_dir = Path(args.model_dir).resolve() if args.model_dir else model_root / args.continent / f"{model_mode}_{ensemble_strategy}_{target_mode}"

    input_mean = Path(args.dataset).resolve() if args.dataset else dataset_dir / f"ml_ensemble_mean_{args.continent}.parquet"
    output_mean = prediction_root / f"predictions_mean_{args.continent}_{model_mode}_{ensemble_strategy}_{target_mode}.parquet"
    predict_parquet(
        input_path=input_mean, output_path=output_mean, model_dir=model_dir,
        model_mode=model_mode, target_mode=target_mode,
        prediction_floor=training_cfg.get("xgboost", {}).get("prediction_floor", {"strategy": "zero"}),
        compression=str(config.get("dataset", {}).get("parquet_compression", "zstd")),
    )
    print(f"Ensemble-mean predictions:     {output_mean}")

    if args.include_members:
        input_members = Path(args.members_dataset).resolve() if args.members_dataset else dataset_dir / f"ml_members_{args.continent}"
        member_cfg = training_cfg.get("member_correction_strategy", {})
        member_strategy = args.member_correction_strategy or str(member_cfg.get("default", "independent"))
        if member_strategy == "ensemble_mean_shift" and ensemble_strategy != "mean":
            raise ValueError(
                "member_correction_strategy='ensemble_mean_shift' is intended for models "
                "trained with ensemble_strategy='mean'."
            )
        output_members = prediction_root / (
            f"predictions_members_{args.continent}_{model_mode}_{ensemble_strategy}_{target_mode}_{member_strategy}"
        )
        if member_strategy == "independent":
            predict_parquet(
                input_path=input_members, output_path=output_members, model_dir=model_dir,
                model_mode=model_mode, target_mode=target_mode,
                prediction_floor=training_cfg.get("xgboost", {}).get("prediction_floor", {"strategy": "zero"}),
                compression=str(config.get("dataset", {}).get("parquet_compression", "zstd")),
            )
        elif member_strategy == "ensemble_mean_shift":
            members_forecast = (
                Path(args.members_forecast).resolve()
                if args.members_forecast
                else forecast_dir / f"forecast_members_{args.continent}.nc"
            )
            if args.members_dataset or input_members.exists():
                predict_members_with_mean_shift(
                    members_input_path=input_members,
                    mean_predictions_path=output_mean,
                    output_path=output_members,
                    target_mode=target_mode,
                    prediction_floor=training_cfg.get("xgboost", {}).get("prediction_floor", {"strategy": "zero"}),
                    compression=str(config.get("dataset", {}).get("parquet_compression", "zstd")),
                )
                member_source = str(input_members)
            else:
                predict_members_with_mean_shift_from_forecast(
                    forecast_member_path=members_forecast,
                    mean_predictions_path=output_mean,
                    output_path=output_members,
                    target_mode=target_mode,
                    prediction_floor=training_cfg.get("xgboost", {}).get("prediction_floor", {"strategy": "zero"}),
                    compression=str(config.get("dataset", {}).get("parquet_compression", "zstd")),
                )
                member_source = str(members_forecast)
            print(f"Member prediction source:      {member_source}")
        else:
            raise ValueError(f"Unknown member correction strategy: {member_strategy}")
        print(f"Member correction strategy:    {member_strategy}")
        print(f"Member predictions:            {output_members}")
    return 0

def evaluate(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)
    outputs = config["paths"]["outputs"]
    obs_dir = resolve_path(outputs["observations"], repo_root)
    hist_dir = resolve_path(outputs["historical"], repo_root)
    pred_dir = resolve_path(outputs["predictions"], repo_root)
    eval_dir = resolve_path(outputs.get("evaluation", "outputs/evaluation"), repo_root)
    eval_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = resolve_path(outputs["dataset"], repo_root)
    station_features_path = dataset_dir / f"station_features_{args.continent}.parquet"
    station_features = pd.read_parquet(station_features_path) if station_features_path.exists() else None
    qc_dir = resolve_path(outputs["qc"], repo_root)
    qc_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = config.get("evaluation", {})
    hist_cfg = eval_cfg.get("historical_baseline", {})
    prob_cfg = eval_cfg.get("probabilistic", {})
    training_cfg = config.get("training", {})
    model_mode = args.model_mode or str(training_cfg.get("default_model_mode", "global"))
    ensemble_strategy = args.trained_ensemble_strategy or str(
        training_cfg.get("ensemble_strategy", {}).get("default", "mean")
    )
    target_mode = args.target_mode or str(training_cfg.get("target", {}).get("mode", "direct"))
    member_cfg = training_cfg.get("member_correction_strategy", {})
    member_strategy = args.member_correction_strategy or str(member_cfg.get("default", "independent"))

    obs_daily_path = Path(args.observations_daily).resolve() if args.observations_daily else obs_dir / f"observations_daily_{args.continent}.nc"
    obs_monthly_path = Path(args.observations_monthly).resolve() if args.observations_monthly else obs_dir / f"observations_monthly_{args.continent}.nc"
    hist_monthly_path = Path(args.historical_monthly).resolve() if args.historical_monthly else hist_dir / f"historical_monthly_{args.continent}.nc"

    historical_rows = pd.DataFrame()
    if bool(hist_cfg.get("enabled", True)):
        historical_root_value = config["paths"].get("historical", {}).get(args.continent)
        if historical_root_value is None:
            raise KeyError(f"No historical directory configured for continent {args.continent!r}.")
        historical_root = resolve_path(historical_root_value, repo_root)
        cout_path = historical_root / "timeCOUT.txt"
        period = config.get("historical", {}).get("climatology_period", {})
        with xr.open_dataset(obs_daily_path) as obs_daily, xr.open_dataset(obs_monthly_path) as obs_monthly, xr.open_dataset(hist_monthly_path) as hist_monthly:
            historical_rows = historical_metric_table(
                continent=args.continent,
                observations_daily=obs_daily,
                observations_monthly=obs_monthly,
                historical_monthly=hist_monthly,
                historical_cout_path=cout_path,
                start_year=int(period.get("start_year", 1990)),
                end_year=int(period.get("end_year", 2022)),
                min_year_fraction=float(hist_cfg.get("min_year_fraction", 0.75)),
                min_valid_years=int(hist_cfg.get("min_valid_years", 5)),
                chunksize=int(config.get("historical", {}).get("reader_chunksize_days", 64)),
                missing_value=float(config.get("historical", {}).get("missing_value", -9999.0)),
            )
        if station_features is not None and not historical_rows.empty:
            meta_cols = [c for c in ("station_id", "subid", "model_longitude", "model_latitude", "Area", "network_id") if c in station_features.columns]
            meta = station_features[meta_cols].drop_duplicates(subset=["station_id", "subid"])
            historical_rows = historical_rows.merge(meta, on=["station_id", "subid"], how="left")
        historical_path = eval_dir / f"historical_metrics_{args.continent}.parquet"
        historical_rows.to_parquet(historical_path, index=False, compression=str(config.get("dataset", {}).get("parquet_compression", "zstd")))
    else:
        historical_path = None

    member_predictions = (
        Path(args.member_predictions).resolve()
        if args.member_predictions
        else pred_dir / f"predictions_members_{args.continent}_{model_mode}_{ensemble_strategy}_{target_mode}_{member_strategy}"
    )
    if not member_predictions.exists():
        raise FileNotFoundError(
            f"Phase 7 probabilistic evaluation requires member predictions: {member_predictions}. "
            "Run predict-xgb --include-members first."
        )
    with xr.open_dataset(obs_monthly_path) as obs_monthly:
        cases = forecast_verification_cases(
            member_predictions_path=member_predictions,
            observations_monthly=obs_monthly,
            low_quantile=float(prob_cfg.get("low_flow_quantile", 0.10)),
            high_quantile=float(prob_cfg.get("high_flow_quantile", 0.90)),
            minimum_members=int(prob_cfg.get("minimum_members", 20)),
            min_climatology_years=int(prob_cfg.get("min_climatology_years", 5)),
            evaluation_flag=str(prob_cfg.get("evaluation_flag", "test_metric_eligible")),
        )
    if station_features is not None and not cases.empty:
        meta_cols = [c for c in ("station_id", "subid", "model_longitude", "model_latitude", "Area") if c in station_features.columns]
        meta = station_features[meta_cols].drop_duplicates(subset=["station_id", "subid"])
        cases = cases.merge(meta, on=["station_id", "subid"], how="left")
    cases_path = eval_dir / f"forecast_verification_cases_{args.continent}_{model_mode}_{ensemble_strategy}_{target_mode}_{member_strategy}.parquet"
    cases.to_parquet(cases_path, index=False, compression=str(config.get("dataset", {}).get("parquet_compression", "zstd")))
    minimum_forecast_cases = int(eval_cfg.get("deterministic", {}).get("minimum_cases", 5))
    forecast_metrics = forecast_metric_table(
        cases,
        minimum_cases=minimum_forecast_cases,
    )
    if station_features is not None and not forecast_metrics.empty:
        meta_cols = [c for c in ("station_id", "subid", "model_longitude", "model_latitude", "Area", "network_id") if c in station_features.columns]
        meta = station_features[meta_cols].drop_duplicates(subset=["station_id", "subid"])
        forecast_metrics = forecast_metrics.merge(meta, on=["station_id", "subid"], how="left")
    metric_path = eval_dir / f"forecast_metrics_{args.continent}_{model_mode}_{ensemble_strategy}_{target_mode}_{member_strategy}.parquet"
    forecast_metrics.to_parquet(metric_path, index=False, compression=str(config.get("dataset", {}).get("parquet_compression", "zstd")))
    reliability = reliability_table(cases, n_bins=int(prob_cfg.get("reliability_bins", 10)))
    reliability_path = eval_dir / f"reliability_{args.continent}_{model_mode}_{ensemble_strategy}_{target_mode}_{member_strategy}.parquet"
    reliability.to_parquet(reliability_path, index=False, compression=str(config.get("dataset", {}).get("parquet_compression", "zstd")))

    diagnostics = EvaluationDiagnostics(
        continent=args.continent,
        n_historical_metric_rows=len(historical_rows),
        n_forecast_cases=len(cases),
        n_forecast_metric_rows=len(forecast_metrics),
        n_statistically_eligible_forecast_groups=(
            int(
                forecast_metrics.loc[forecast_metrics["statistically_eligible"].astype(bool),
                                     ["station_id", "subid", "initial_month", "lead"]]
                .drop_duplicates()
                .shape[0]
            )
            if not forecast_metrics.empty and "statistically_eligible" in forecast_metrics
            else 0
        ),
        low_flow_quantile=float(prob_cfg.get("low_flow_quantile", 0.10)),
        high_flow_quantile=float(prob_cfg.get("high_flow_quantile", 0.90)),
        minimum_members=int(prob_cfg.get("minimum_members", 20)),
        minimum_forecast_cases=minimum_forecast_cases,
        threshold_source="QC observed monthly climatology; fixed station x calendar-month quantiles",
    )
    qc_path = qc_dir / f"evaluation_qc_{args.continent}_{model_mode}_{ensemble_strategy}_{target_mode}_{member_strategy}.json"
    qc_path.write_text(json.dumps(asdict(diagnostics), indent=2), encoding="utf-8")

    print("\nHydroBC Phase-7 evaluation")
    print("--------------------------")
    print(f"Continent:                     {args.continent}")
    print(f"Member correction strategy:    {member_strategy}")
    print(f"Historical metric rows:        {len(historical_rows)}")
    print(f"Forecast verification cases:   {len(cases)}")
    print(f"Forecast metric rows:           {len(forecast_metrics)}")
    if not forecast_metrics.empty and "statistically_eligible" in forecast_metrics:
        eligible_groups = (
            forecast_metrics.loc[forecast_metrics["statistically_eligible"].astype(bool),
                                 ["station_id", "subid", "initial_month", "lead"]]
            .drop_duplicates()
            .shape[0]
        )
        print(f"Eligible forecast groups:       {eligible_groups}")
        print(f"Minimum cases/group:            {minimum_forecast_cases}")
    if historical_path is not None:
        print(f"Historical metrics:             {historical_path}")
    print(f"Verification cases:             {cases_path}")
    print(f"Forecast metrics:               {metric_path}")
    print(f"Reliability data:               {reliability_path}")
    print(f"QC JSON:                        {qc_path}")
    return 0


def map_gauges(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    repo_root = _repository_root(config_path)
    geodata_path = _geodata_path(args, config, repo_root)
    geodata = read_geodata(geodata_path)
    terminal_codes = tuple(config["hype"].get("terminal_downstream_codes", [-9999]))
    topology = RiverTopology.from_geodata(geodata.table, terminal_codes=terminal_codes)
    local_area = geodata.table["AREA"].to_numpy(dtype=float)
    model_area = topology.accumulate(local_area) / 1.0e6
    area_series = dict(zip(topology.subid.tolist(), model_area.tolist(), strict=True))

    stations_path = Path(args.stations).resolve()
    if stations_path.suffix.lower() in {".parquet", ".pq"}:
        import pandas as pd

        stations = pd.read_parquet(stations_path)
    else:
        import pandas as pd

        stations = pd.read_csv(stations_path)

    mapping_cfg = config.get("observations", {}).get("mapping", {})
    result = map_gauges_to_hype(
        stations,
        str(Path(args.basins).resolve()),
        area_series,
        config=GaugeMappingConfig(
            area_relative_tolerance=float(
                mapping_cfg.get("area_relative_tolerance", 0.20)
            ),
            candidate_count=int(mapping_cfg.get("candidate_count", 8)),
            initial_search_radius_km=float(
                mapping_cfg.get("initial_search_radius_km", 25.0)
            ),
            max_search_radius_km=float(mapping_cfg.get("max_search_radius_km", 500.0)),
            distance_scale_km=float(mapping_cfg.get("distance_scale_km", 50.0)),
            projected_crs=str(mapping_cfg.get("projected_crs", "EPSG:6933")),
        ),
    )

    if args.output:
        output_path = Path(args.output).resolve()
    else:
        obs_out = resolve_path(config["paths"]["outputs"]["observations"], repo_root)
        output_path = obs_out / f"station_mapping_{args.continent}.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        result.to_csv(output_path, index=False)
    else:
        result.to_parquet(output_path, index=False)

    print(f"Mapped stations: {len(result)}")
    print(f"Output: {output_path}")
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hydrobc",
        description="Seasonal streamflow post-processing pipeline.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    static_parser = subparsers.add_parser(
        "build-static",
        help="Build and validate WW-HYPE topology and static descriptors.",
    )
    static_parser.add_argument("--config", required=True, help="Path to YAML configuration.")
    static_parser.add_argument(
        "--continent", required=True, help="Continent key used in the configuration."
    )
    static_parser.add_argument("--geodata", help="Optional GeoData.txt override.")
    static_parser.add_argument("--output", help="Optional NetCDF output override.")
    static_parser.set_defaults(func=build_static)

    historical_parser = subparsers.add_parser(
        "build-historical",
        help="Build monthly historical variables, descriptors, signatures and initialization states.",
    )
    historical_parser.add_argument("--config", required=True, help="Path to YAML configuration.")
    historical_parser.add_argument(
        "--continent", required=True, help="Continent key used in the configuration."
    )
    historical_parser.add_argument("--geodata", help="Optional GeoData.txt override.")
    historical_parser.add_argument(
        "--historical-dir",
        help="Optional directory containing timeCPRC.txt, timeCOUT.txt, etc.",
    )
    historical_parser.set_defaults(func=build_historical)

    observations_parser = subparsers.add_parser(
        "build-observations",
        help="Build QC'd monthly observed targets and evaluation masks from pre-mapped Qobs.",
    )
    observations_parser.add_argument("--config", required=True, help="Path to YAML configuration.")
    observations_parser.add_argument(
        "--continent", required=True, help="Continent key used in the configuration."
    )
    observations_parser.add_argument("--geodata", help="Optional GeoData.txt override.")
    observations_parser.add_argument("--qobs", help="Optional pre-mapped Qobs.txt override.")
    observations_parser.add_argument(
        "--area-metadata",
        help="Optional CSV/Parquet with subid and area_obs_km2. Model area is the configured fallback.",
    )
    observations_parser.set_defaults(func=build_observations)

    forecast_parser = subparsers.add_parser(
        "build-forecast",
        help="Build member-level and ensemble-mean WW-HYPE hindcast products.",
    )
    forecast_parser.add_argument("--config", required=True, help="Path to YAML configuration.")
    forecast_parser.add_argument(
        "--continent", required=True, help="Continent key used in the configuration."
    )
    forecast_parser.add_argument("--geodata", help="Optional GeoData.txt override.")
    forecast_parser.add_argument(
        "--forecast-root",
        help="Optional root containing <continent>/<YYYY>/<MM>/<member>/time_output_merged.txt.",
    )
    forecast_parser.add_argument(
        "--observations",
        help="Optional Phase-3 monthly observation NetCDF used to select target SUBIDs.",
    )
    forecast_parser.add_argument(
        "--all-subids",
        action="store_true",
        help="Process every model SUBID instead of only observation-linked basins.",
    )
    initial_group = forecast_parser.add_mutually_exclusive_group()
    initial_group.add_argument(
        "--initial-conditions",
        help="Optional Phase-2 initial_conditions_<continent>.nc override.",
    )
    initial_group.add_argument(
        "--no-initial-conditions",
        action="store_true",
        help="Do not copy Phase-2 initialization-state variables into the ensemble-mean product.",
    )
    forecast_parser.add_argument("--output-dir", help="Optional forecast output directory override.")
    forecast_parser.add_argument(
        "--allow-incomplete-manifest",
        action="store_true",
        help="Development/debug mode: allow missing initialization folders. Production default is strict.",
    )
    forecast_parser.add_argument(
        "--max-initializations",
        type=int,
        help="Development smoke-test limit. Omit for the full hindcast period.",
    )
    forecast_parser.set_defaults(func=build_forecast)


    dataset_parser = subparsers.add_parser(
        "build-dataset",
        help="Assemble canonical Phase-5 ML Parquet tables and split assignments.",
    )
    dataset_parser.add_argument("--config", required=True, help="Path to YAML configuration.")
    dataset_parser.add_argument(
        "--continent", required=True, help="Continent key used in the configuration."
    )
    dataset_parser.add_argument("--static", help="Optional Phase-1 static NetCDF override.")
    dataset_parser.add_argument(
        "--historical-descriptors", help="Optional Phase-2 historical descriptor NetCDF override."
    )
    dataset_parser.add_argument(
        "--observations", help="Optional Phase-3 monthly observation NetCDF override."
    )
    dataset_parser.add_argument(
        "--ensemble-mean", help="Optional Phase-4 ensemble-mean forecast NetCDF override."
    )
    dataset_parser.add_argument(
        "--members", help="Optional Phase-4 member-level forecast NetCDF override."
    )
    dataset_parser.add_argument(
        "--regulation", help="Optional DoR NetCDF override when the regulation product is available."
    )
    member_group = dataset_parser.add_mutually_exclusive_group()
    member_group.add_argument(
        "--include-members",
        action="store_true",
        help="Also write the large member-level Parquet dataset partitioned by initialization year.",
    )
    member_group.add_argument(
        "--mean-only",
        action="store_true",
        help="Force ensemble-mean-only output even if member output is enabled in YAML.",
    )
    dataset_parser.add_argument(
        "--max-initializations",
        type=int,
        help="Development smoke-test limit. Omit for the complete Phase-4 forecast product.",
    )
    dataset_parser.set_defaults(func=build_dataset)


    global_dataset_parser = subparsers.add_parser(
        "build-global-dataset",
        help="Pool continent Phase-5 tables and rebuild continent-stratified spatial splits.",
    )
    global_dataset_parser.add_argument("--config", required=True, help="Path to YAML configuration.")
    global_dataset_parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Continent Phase-5 table using CONTINENT=/path/ml_ensemble_mean_<continent>.parquet. Repeat once per continent.",
    )
    global_dataset_parser.add_argument(
        "--output-dir", required=True, help="Output dataset directory for pooled global experiment."
    )
    global_dataset_parser.add_argument(
        "--split-scheme",
        choices=["station_holdout", "network_holdout"],
        help="Default outer split for train_eligible/cv_fold columns.",
    )
    global_dataset_parser.add_argument(
        "--test-fraction", type=float, help="Override dataset.split.test_fraction."
    )
    global_dataset_parser.set_defaults(func=build_global_dataset_cli)


    regulation_parser = subparsers.add_parser(
        "build-regulation",
        help="Build DoR descriptors from lake seasonal storage amplitude and annual runoff.",
    )
    regulation_parser.add_argument("--config", required=True)
    regulation_parser.add_argument("--continent", required=True)
    regulation_parser.add_argument("--geodata", help="Optional GeoData.txt override.")
    regulation_parser.add_argument("--lakes", help="Li/HydroLAKES CSV or Parquet override.")
    regulation_parser.add_argument("--basins", help="HYPE basin polygon file override.")
    regulation_parser.add_argument("--gldas-runoff", help="Annual accumulated GLDAS runoff NetCDF override.")
    regulation_parser.add_argument("--hype-runoff", help="Optional NetCDF containing CRUN_annual_mean_mm sensitivity runoff.")
    regulation_parser.set_defaults(func=build_regulation)

    train_parser = subparsers.add_parser(
        "train-xgb",
        help="Train Phase-6 global or initialization-month-specific XGBoost models.",
    )
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--continent", required=True)
    train_parser.add_argument("--dataset", help="Optional Phase-5 Parquet file/dataset override.")
    train_parser.add_argument("--manifest", help="Optional Phase-5 feature manifest override.")
    train_parser.add_argument("--model-mode", choices=["global", "by_initial_month"])
    train_parser.add_argument("--ensemble-strategy", choices=["mean", "members"])
    train_parser.add_argument("--target-mode", choices=["direct", "residual", "log_residual"])
    train_parser.add_argument("--initial-month", type=int, choices=range(1, 13), help="Train only one initialization month when using by_initial_month.")
    train_parser.set_defaults(func=train_xgb)

    predict_parser = subparsers.add_parser(
        "predict-xgb",
        help="Apply trained Phase-6 models to ensemble-mean and optionally member Parquet datasets.",
    )
    predict_parser.add_argument("--config", required=True)
    predict_parser.add_argument("--continent", required=True)
    predict_parser.add_argument("--dataset", help="Optional ensemble-mean Phase-5 Parquet override.")
    predict_parser.add_argument("--members-dataset", help="Optional member-level Phase-5 Parquet dataset override.")
    predict_parser.add_argument(
        "--members-forecast",
        help=(
            "Optional Phase-4 forecast_members_<continent>.nc override. For "
            "ensemble_mean_shift, this source is used automatically when no member-level "
            "Phase-5 Parquet dataset exists."
        ),
    )
    predict_parser.add_argument("--model-dir", help="Optional trained model directory override.")
    predict_parser.add_argument("--model-mode", choices=["global", "by_initial_month"])
    predict_parser.add_argument("--trained-ensemble-strategy", choices=["mean", "members"])
    predict_parser.add_argument("--target-mode", choices=["direct", "residual", "log_residual"])
    predict_parser.add_argument(
        "--member-correction-strategy",
        choices=["ensemble_mean_shift", "independent"],
        help="How to apply a trained model to individual ensemble members.",
    )
    predict_parser.add_argument("--include-members", action="store_true")
    predict_parser.set_defaults(func=predict_xgb)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Compute Phase-7 historical, deterministic and probabilistic forecast metrics.",
    )
    evaluate_parser.add_argument("--config", required=True)
    evaluate_parser.add_argument("--continent", required=True)
    evaluate_parser.add_argument("--observations-daily")
    evaluate_parser.add_argument("--observations-monthly")
    evaluate_parser.add_argument("--historical-monthly")
    evaluate_parser.add_argument("--member-predictions")
    evaluate_parser.add_argument("--model-mode", choices=["global", "by_initial_month"])
    evaluate_parser.add_argument("--trained-ensemble-strategy", choices=["mean", "members"])
    evaluate_parser.add_argument("--target-mode", choices=["direct", "residual", "log_residual"])
    evaluate_parser.add_argument(
        "--member-correction-strategy",
        choices=["ensemble_mean_shift", "independent"],
        help="Member correction strategy used when generating member predictions.",
    )
    evaluate_parser.set_defaults(func=evaluate)

    mapping_parser = subparsers.add_parser(
        "map-gauges",
        help="Map generic gauge metadata to HYPE basin polygons.",
    )
    mapping_parser.add_argument("--config", required=True, help="Path to YAML configuration.")
    mapping_parser.add_argument(
        "--continent", required=True, help="Continent key used in the configuration."
    )
    mapping_parser.add_argument("--geodata", help="Optional GeoData.txt override.")
    mapping_parser.add_argument(
        "--stations", required=True, help="CSV/Parquet station metadata table."
    )
    mapping_parser.add_argument(
        "--basins", required=True, help="HYPE basin polygon GeoPackage or vector file."
    )
    mapping_parser.add_argument("--output", help="Optional mapping Parquet/CSV output.")
    mapping_parser.set_defaults(func=map_gauges)
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    _configure_logging(args.log_level)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
