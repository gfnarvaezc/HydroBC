"""Manual private manifest preparation; hashes/metadata/Parquet only, never inference."""

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from hydrobc_portable import frozen_inference as frozen

FAMILIES = ("FULL_PERIOD", "PRE2006_B1")
METRICS = tuple(frozen.VALUES)
CASE_HEADER = [
    "experiment",
    "continent",
    "initial_month",
    "station_id",
    "subid",
    "init_time",
    "valid_time",
    "lead",
    "split",
    *[
        column
        for metric in METRICS
        for column in (f"ref_{metric}", f"calc_{metric}", f"absdiff_{metric}", f"pass_{metric}")
    ],
    "pass_prediction_floor_applied",
    "case_pass",
]
REGISTRY_HEADER = [
    "experiment",
    "initialization_month",
    "model_sha256",
    "model_bytes",
    "ordered_features_count",
    "ordered_features_sha256",
    "xgboost_objective",
    "selected_trial_in_original_freja_audit",
    "trial_to_exact_sidecar_match",
    "target_mode_from_frozen_sidecar",
    "model_sha_month_mapping",
]

AUDITED_REGISTRY_HEADER = (
    "experiment,month,frozen_model_sha256,frozen_model_bytes,metadata_sha256,"
    "optuna_selected_trial_sha256,selected_trial,selected_trial_params_match_metadata,"
    "selected_trial_agrees_stage1d,feature_count,feature_order_sha256,excluded_candidate,"
    "training_target,target_mode,objective,tree_count,tree_count_matches_stage1e,"
    "training_rows,selection_rule,early_stopping_strategy"
).split(",")


def original_registry(data, tokens):
    """Accept either recovered original schema; never fabricate an original row."""
    header = next(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    if header == REGISTRY_HEADER:
        rows = csv_records(data, REGISTRY_HEADER)
        for row in rows:
            for field in ("trial_to_exact_sidecar_match", "model_sha_month_mapping"):
                token = tokens[field]
                require(
                    isinstance(token, str)
                    and token
                    and token.lower() not in {"fail", "false", "no", "mismatch"}
                    and row[field] == token,
                    "REGISTRY_REVIEW_FLAG_MISMATCH",
                )
        return rows
    rows = csv_records(data, AUDITED_REGISTRY_HEADER)
    mapping = {
        "initialization_month": "month",
        "model_sha256": "frozen_model_sha256",
        "model_bytes": "frozen_model_bytes",
        "ordered_features_count": "feature_count",
        "ordered_features_sha256": "feature_order_sha256",
        "xgboost_objective": "objective",
        "selected_trial_in_original_freja_audit": "selected_trial",
        "target_mode_from_frozen_sidecar": "target_mode",
    }
    result = []
    for row in rows:
        require(
            all(
                passed(row[field])
                for field in (
                    "selected_trial_params_match_metadata",
                    "selected_trial_agrees_stage1d",
                    "tree_count_matches_stage1e",
                )
            )
            and row["excluded_candidate"] == "DoR",
            "ORIGINAL_AUDITED_REGISTRY_DID_NOT_PASS",
        )
        result.append(dict(row, **{key: row[value] for key, value in mapping.items()}))
    return result


def require(ok, code):
    if not ok:
        raise frozen.ContractError(code)


def compact_feature_hash(features):
    return hashlib.sha256(json.dumps(features, separators=(",", ":")).encode("utf-8")).hexdigest()


def csv_records(data, header):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    require(reader.fieldnames == header, "ORIGINAL_CSV_SCHEMA_MISMATCH")
    rows = list(reader)
    require(
        all(None not in r and all(v is not None for v in r.values()) for r in rows),
        "MALFORMED_CSV_ROW",
    )
    return rows


def integer(value):
    require(not isinstance(value, bool), "INVALID_INTEGER")
    text = str(value)
    require(text.isdecimal(), "NONDECIMAL_INTEGER")
    return int(text)


def passed(value):
    require(isinstance(value, str) and value.lower() in {"true", "false"}, "INVALID_PASS_TOKEN")
    return value.lower() == "true"


def case_table(data):
    rows = csv_records(data, CASE_HEADER)
    require(len(rows) == 48, "ORIGINAL_48_CASES_REQUIRED")
    frame = pd.DataFrame(rows)
    frame = frozen.normalize_keys(frame)
    require(set(frame.experiment) == set(FAMILIES), "CASE_FAMILY_COVERAGE")
    require(all(integer(v) == 1 for v in frame.initial_month), "CASE_MONTH_MISMATCH")
    require((frame.continent == "ice-greenland").all(), "CASE_REGION_MISMATCH")
    for field in ["case_pass", "pass_prediction_floor_applied", *[f"pass_{m}" for m in METRICS]]:
        require(all(passed(v) for v in frame[field]), "ORIGINAL_CASE_DID_NOT_PASS")
    for metric in METRICS:
        columns = [f"ref_{metric}", f"calc_{metric}", f"absdiff_{metric}"]
        values = frame[columns].astype(float)
        require(np.isfinite(values.to_numpy()).all(), "NONFINITE_ORIGINAL_AUDIT")
        # Stage 1F's accepted evidence was exact, not merely within tolerance.
        require(
            (values.iloc[:, 0] == values.iloc[:, 1]).all() and (values.iloc[:, 2] == 0).all(),
            "ORIGINAL_EXACT_AUDIT_MISMATCH",
        )
    require(
        np.array_equal(
            frame["ref_qbc_specific_mmday"].astype(float).to_numpy(),
            np.maximum(frame["ref_qbc_unfloored_specific_mmday"].astype(float), 0),
        ),
        "ORIGINAL_ZERO_FLOOR_INCONSISTENCY",
    )
    selected = {}
    for family, year in [("FULL_PERIOD", 1990), ("PRE2006_B1", 2006)]:
        subset = frame.loc[frame.experiment == family].copy()
        require(len(subset) == 24 and subset.station_id.nunique() == 4, "CASE_COUNTS_MISMATCH")
        require(
            subset.init_time.dt.year.eq(year).all() and subset.init_time.dt.month.eq(1).all(),
            "ORIGINAL_CASE_INITIALIZATION_MISMATCH",
        )
        require(subset.lead.between(0, 6).all(), "CASE_LEAD_MISMATCH")
        month_delta = (
            (subset.valid_time.dt.year - subset.init_time.dt.year) * 12
            + subset.valid_time.dt.month
            - subset.init_time.dt.month
        )
        require(month_delta.eq(subset.lead).all(), "ORIGINAL_CASE_DATE_LEAD_MISMATCH")
        if family == "PRE2006_B1":
            require(
                subset.valid_time.ge(pd.Timestamp("2006-01-01")).all()
                and subset.valid_time.lt(pd.Timestamp("2017-01-01")).all(),
                "B1_TEMPORAL_RESTRICTION",
            )
        lead0 = subset.loc[subset.lead == 0]
        require(
            len(lead0) == 4 and lead0.station_id.nunique() == 4 and lead0.init_time.nunique() == 1,
            "EXACT_FOUR_ORIGINAL_LEAD0_CASES_REQUIRED",
        )
        selected[family] = lead0
    return frame, selected


def check_summary(data, cases, registry, metric_map):
    summary = frozen.read_json(data)
    require(
        set(summary) == {"checks", "method"} and isinstance(summary["method"], str),
        "SUMMARY_SCHEMA_MISMATCH",
    )
    require(
        len(summary["checks"]) == 2
        and {r["experiment"] for r in summary["checks"]} == set(FAMILIES),
        "SUMMARY_FAMILY_COVERAGE",
    )
    require(
        set(metric_map) == set(METRICS) and len(set(metric_map.values())) == 3,
        "EXPLICIT_SUMMARY_METRIC_KEY_MAP_REQUIRED",
    )
    for row in summary["checks"]:
        family = row["experiment"]
        require(
            integer(row["month"]) == 1
            and row["continent"] == "ice-greenland"
            and integer(row["features"]) == 44
            and integer(row["n_cases"]) == 24,
            "SUMMARY_COUNTS_OR_SCOPE_MISMATCH",
        )
        require(
            len(cases.loc[cases.experiment == family]) == row["n_cases"],
            "SUMMARY_CSV_COUNT_MISMATCH",
        )
        original = registry[(family, 1)]
        require(
            row["model_sha256_from_stage1d"].lower() == original["model_sha256"].lower(),
            "SUMMARY_MODEL_IDENTITY_MISMATCH",
        )
        require(
            integer(row["optuna_trial"])
            == integer(original["selected_trial_in_original_freja_audit"]),
            "SUMMARY_TRIAL_MISMATCH",
        )
        require(
            row["atol"] == frozen.ATOL and row["rtol"] == frozen.RTOL,
            "ORIGINAL_SUMMARY_TOLERANCE_MISMATCH",
        )
        require(integer(row["floor_flag_failures"]) == 0, "ORIGINAL_FLOOR_FLAG_FAILURE")
        require(
            set(row["metric_checks"]) == set(metric_map.values()), "SUMMARY_METRIC_KEYS_MISMATCH"
        )
        for source_key in metric_map.values():
            result = row["metric_checks"][source_key]
            require(
                integer(result["pass"]) == 24
                and integer(result["failures"]) == 0
                and result["max_abs_diff"] == 0,
                "SUMMARY_ORIGINAL_COMPARISON_MISMATCH",
            )
        # These are descriptive original audit fields, not an invented stage tag.
        require(
            all(
                isinstance(row[k], str) and row[k]
                for k in ("status", "holdout", "temporal_subset", "xgboost_runtime")
            ),
            "SUMMARY_PROVENANCE_FIELDS_MISSING",
        )
        require(row["status"].upper() == "PASS", "SUMMARY_STATUS_NOT_PASS")
    return summary


class Reader:
    """Keep source hashes private and ensure all consumed originals remain unchanged."""

    def __init__(self, root):
        self.root = root
        self.hashes = {}

    def read(self, spec):
        data, path = frozen.artifact(self.root, spec)
        require(
            path not in self.hashes or self.hashes[path] == spec["sha256"],
            "CONFLICTING_SOURCE_HASH",
        )
        self.hashes[path] = spec["sha256"]
        return data

    def member(self, container, name, expected=None):
        name = frozen.member_name(name)
        relative = frozen.member_name(container["path"])
        path = frozen.no_links(self.root / relative)
        require(path.is_relative_to(self.root), "ARCHIVE_OUTSIDE_PRIVATE_ROOT")
        # Inspect the requested header only; production reader subsequently validates
        # all header safety, original container digest, member size and member hash.
        with tarfile.open(path, "r:*") as archive:
            entries = [e for e in archive.getmembers() if e.name == name]
            require(len(entries) == 1 and entries[0].isfile(), "MISSING_OR_AMBIGUOUS_MEMBER")
            size = entries[0].size
            require(0 < size <= frozen.MAX_BYTES, "MEMBER_SIZE_LIMIT")
            with archive.extractfile(entries[0]) as handle:
                data = handle.read(frozen.MAX_BYTES + 1)
        spec = dict(
            container, member=name, member_sha256=frozen.digest(data), member_size_bytes=size
        )
        require(
            expected is None
            or (size == expected["bytes"] and spec["member_sha256"] == expected["sha256"].lower()),
            "RECOVERY_MANIFEST_MEMBER_MISMATCH",
        )
        self.read(spec)
        return data, spec

    def verify_unchanged(self):
        for path, expected in self.hashes.items():
            frozen.no_links(path)
            with path.open("rb") as handle:
                h = hashlib.file_digest(handle, "sha256").hexdigest()
            require(h == expected, "ORIGINAL_SOURCE_CHANGED")


def keys(frame):
    # Preserve exact semantic keys; timestamps retain their full original precision.
    result = frame[list(frozen.KEYS)].copy()
    for column in ("init_time", "valid_time"):
        result[column] = result[column].map(lambda value: value.isoformat())
    return result.to_dict("records")


def inspect_parquet(data, columns):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(io.BytesIO(data))
    names = parquet.schema_arrow.names
    require(
        len(names) == len(set(names)) and set(columns).issubset(names),
        "ORIGINAL_PARQUET_SCHEMA_INCOMPATIBLE_WITH_UNCHANGED_HARNESS",
    )
    return frozen.table(data, columns)


def build(plan_path, expected_plan_hash):
    require(not os.environ.get("CI") and not os.environ.get("GITHUB_ACTIONS"), "MANUAL_LOCAL_ONLY")
    plan_path = frozen.no_links(Path(plan_path))
    require(plan_path.stat().st_size <= 2 * 1024 * 1024, "PRIVATE_PLAN_SIZE_LIMIT")
    raw_plan = plan_path.read_bytes()
    require(frozen.digest(raw_plan) == expected_plan_hash, "PRIVATE_PLAN_HASH_MISMATCH")
    plan = frozen.read_json(raw_plan)
    require(plan["schema_version"] == 1, "UNKNOWN_BUILD_PLAN_VERSION")
    reference_map = plan["reference_columns"]
    require(
        set(reference_map) == {*METRICS, frozen.FLAGS}
        and all(isinstance(v, str) and v for v in reference_map.values())
        and len(set(reference_map.values())) == 4
        and not set(reference_map.values()).intersection(frozen.KEYS),
        "EXPLICIT_DISTINCT_REFERENCE_COLUMNS_REQUIRED",
    )
    require(
        all(
            Path(plan[k]).is_absolute()
            for k in (
                "private_root",
                "output_directory",
                "repository_root",
                "inference_report_directory",
            )
        ),
        "NATIVE_ABSOLUTE_ROOTS_REQUIRED",
    )
    root = frozen.no_links(Path(plan["private_root"]))
    output = frozen.no_links(Path(plan["output_directory"]))
    checkout = frozen.no_links(Path(plan["repository_root"]))
    report = frozen.no_links(Path(plan["inference_report_directory"]))
    require(root.is_dir() and (checkout / ".git").exists(), "INVALID_ROOT_OR_CHECKOUT")
    require(
        all(not frozen.overlaps(p, checkout) for p in (root, output, report, plan_path)),
        "PRIVATE_PATHS_MUST_REMAIN_OUTSIDE_GIT",
    )
    external_metadata = plan.get("external_metadata", False)
    require(type(external_metadata) is bool, "EXPLICIT_EXTERNAL_METADATA_MODE_REQUIRED")
    require(
        not output.exists()
        and output.parent.is_dir()
        and (
            not frozen.overlaps(output, root)
            if external_metadata
            else output.is_relative_to(root) and output != root
        ),
        "FRESH_PRIVATE_METADATA_DIRECTORY_UNDER_ROOT_REQUIRED",
    )
    require(
        not frozen.overlaps(report, root) and not report.exists() and report.parent.is_dir(),
        "FRESH_FUTURE_INFERENCE_REPORT_OUTSIDE_INPUT_ROOT_REQUIRED",
    )
    reader = Reader(root)
    registry_data = reader.read(plan["registry_source"])
    registry_rows = original_registry(registry_data, plan.get("registry_verified_tokens", {}))
    registry = {(r["experiment"], integer(r["initialization_month"])): r for r in registry_rows}
    require(
        len(registry_rows) == len(registry) == 24
        and set(registry) == {(f, m) for f in FAMILIES for m in range(1, 13)},
        "ORIGINAL_24_MODEL_REGISTRY_REQUIRED",
    )
    slots = {(s["experiment"], integer(s["initialization_month"])): s for s in plan["models"]}
    require(
        len(plan["models"]) == len(slots) == 24 and set(slots) == set(registry),
        "EXACT_24_BINDINGS_REQUIRED",
    )
    model_records = []
    metadata_by_id = {}
    for identity, original in registry.items():
        require(
            integer(original["ordered_features_count"]) == 44
            and original["target_mode_from_frozen_sidecar"] == "log_residual"
            and original["xgboost_objective"] == "reg:pseudohubererror",
            "REGISTRY_SCIENTIFIC_CONTRACT",
        )
        slot = slots[identity]
        model_data = reader.read(slot["model"])
        require(
            frozen.digest(model_data) == original["model_sha256"].lower()
            and len(model_data) == integer(original["model_bytes"]),
            "ORIGINAL_MODEL_HASH_OR_SIZE_MISMATCH",
        )
        meta_data, meta_spec = reader.member(
            plan["canonical_metadata_tar"], slot["metadata_member"]
        )
        meta = frozen.read_json(meta_data)
        if "metadata_sha256" in original:
            require(
                frozen.digest(meta_data) == original["metadata_sha256"].lower(),
                "ORIGINAL_AUDITED_METADATA_IDENTITY_MISMATCH",
            )
            require(
                integer(original["tree_count"]) == integer(meta["params"]["n_estimators"])
                and original["training_target"] == meta["target"],
                "ORIGINAL_AUDITED_TRAINING_CONTRACT_MISMATCH",
            )
            trial_data, trial_spec = reader.member(
                plan["canonical_metadata_tar"], slot["selected_trial_member"]
            )
            require(
                frozen.digest(trial_data) == original["optuna_selected_trial_sha256"].lower(),
                "ORIGINAL_SELECTED_TRIAL_SOURCE_IDENTITY_MISMATCH",
            )
        features = frozen.schema(meta, meta["features"])
        require(
            compact_feature_hash(features) == original["ordered_features_sha256"].lower(),
            "ORIGINAL_ORDERED_FEATURE_HASH_MISMATCH",
        )
        rounds = integer(meta["params"]["n_estimators"])
        require(
            rounds > 0 and integer(meta["diagnostics"]["best_iteration"]) + 1 == rounds,
            "CANONICAL_METADATA_ROUNDS_MISMATCH",
        )
        trial = integer(original["selected_trial_in_original_freja_audit"])
        if identity == ("FULL_PERIOD", 7):
            require(trial == 36, "ORIGINAL_JULY_TRIAL_MISMATCH")
        record = {
            "experiment": identity[0],
            "initialization_month": identity[1],
            "selected_trial": trial,
            "boosting_rounds": rounds,
            "features": features,
            "model": slot["model"],
            "metadata": meta_spec,
        }
        if "metadata_sha256" in original:
            record["selected_trial_source"] = trial_spec
        model_records.append(record)
        metadata_by_id[identity] = record
    for role in ("model", "metadata"):
        require(
            len({(r[role]["path"], r[role].get("member")) for r in model_records}) == 24,
            "REUSED_MODEL_OR_CANONICAL_SIDECAR",
        )
    archive = plan["stage1f_archive"]
    provenance_raw, provenance_spec = reader.member(archive, "PROVENANCE_PRIVATE.json")
    provenance = frozen.read_json(provenance_raw)
    require(
        set(provenance) == {"classification", "created_utc", "scope", "files"}
        and len(provenance["files"]) == 8,
        "ORIGINAL_RECOVERY_SCHEMA_MISMATCH",
    )
    recovered = {r["archive_member"]: r for r in provenance["files"]}
    require(
        len(recovered) == 8
        and all(
            set(r) == {"archive_member", "original_path_PRIVATE", "bytes", "sha256"}
            for r in recovered.values()
        ),
        "RECOVERY_RECORDS_INCOMPLETE",
    )
    members = plan["stage1f_members"]
    require(
        set(members)
        == {
            "case_csv",
            "verification_summary",
            *[
                f"{family}_{role}"
                for family in FAMILIES
                for role in ("config", "predictors", "reference")
            ],
        }
        and set(members.values()) == set(recovered),
        "EXACT_ORIGINAL_EIGHT_MEMBER_BINDINGS_REQUIRED",
    )
    contents, source_specs = {}, {}
    for role, member in members.items():
        contents[role], source_specs[role] = reader.member(archive, member, recovered[member])
    require(
        Path(members["case_csv"]).name == "stage1f_cases_PRIVATE.csv",
        "ORIGINAL_CASE_SOURCE_IDENTITY",
    )
    cases, selected = case_table(contents["case_csv"])
    check_summary(contents["verification_summary"], cases, registry, plan["summary_metric_map"])
    experiments, aggregates = [], {}
    for family in FAMILIES:
        record = metadata_by_id[(family, 1)]
        features = record["features"]
        original_keys = keys(selected[family])
        spec = dict(
            record,
            case_keys=original_keys,
            holdout_column=plan["holdout_column"],
            holdout_value=plan["holdout_value"],
            reference_columns=plan["reference_columns"],
            cases=source_specs[f"{family}_predictors"],
            reference=source_specs[f"{family}_reference"],
        )
        columns = [*frozen.KEYS, spec["holdout_column"], *features]
        predictor_rows = inspect_parquet(contents[f"{family}_predictors"], columns)
        chosen = frozen.select_cases(predictor_rows, spec)
        mask = np.isnan(chosen[features].to_numpy(dtype=float)).astype("uint8")
        spec["missing_mask_sha256"] = frozen.digest(mask.tobytes())
        frozen.predictors(chosen, features, spec["missing_mask_sha256"])
        ref_columns = [*frozen.KEYS, spec["holdout_column"], *spec["reference_columns"].values()]
        references = frozen.select_cases(
            inspect_parquet(contents[f"{family}_reference"], ref_columns), spec
        )
        require(
            chosen[list(frozen.KEYS)].equals(references[list(frozen.KEYS)]), "PARQUET_KEY_ALIGNMENT"
        )
        require(
            set(spec["reference_columns"]) == {*METRICS, frozen.FLAGS},
            "EXACT_REFERENCE_MAP_REQUIRED",
        )
        original = frozen.normalize_keys(selected[family]).set_index(list(frozen.KEYS))
        original = original.loc[pd.MultiIndex.from_frame(references[list(frozen.KEYS)])]
        for metric in METRICS:
            values = references[spec["reference_columns"][metric]].to_numpy(dtype=float)
            expected = original[f"ref_{metric}"].to_numpy(dtype=float)
            require(
                np.isfinite(values).all()
                and np.array_equal(values.astype(np.float32).astype(float), values)
                and np.array_equal(values.astype(np.float32), expected.astype(np.float32)),
                "FROZEN_REFERENCE_DISAGREES_WITH_ORIGINAL_STAGE1F",
            )
        flags = references[spec["reference_columns"][frozen.FLAGS]].to_numpy()
        require(np.isin(flags, [0, 1]).all(), "INVALID_FROZEN_FLOOR_FLAGS")
        expected_flags = (
            original["ref_qbc_specific_mmday"].astype(float).to_numpy()
            > original["ref_qbc_unfloored_specific_mmday"].astype(float).to_numpy()
        )
        require(
            np.array_equal(flags, expected_flags.astype(np.int8)),
            "ORIGINAL_REFERENCE_FLOOR_FLAG_MISMATCH",
        )
        experiments.append(spec)
        aggregates[family] = {
            "original_verified_cases": 24,
            "selected_original_lead0_cases": 4,
            "distinct_selected_stations": 4,
            "features": 44,
            "predictor_nan_count": int(mask.sum()),
            "reference_values_match_original_audit": True,
        }
    reader.verify_unchanged()
    require(plan_path.read_bytes() == raw_plan, "PRIVATE_PLAN_CHANGED")
    crosswalk = {"source_registry_sha256": frozen.digest(registry_data), "models": model_records}
    stage_crosswalk = {
        "source_stage1f_sha256": frozen.digest(contents["case_csv"]),
        "verified_keys": {f: keys(cases.loc[cases.experiment == f]) for f in FAMILIES},
    }
    relative = Path() if external_metadata else output.relative_to(root)

    def generated_locator(name, data):
        return {
            "path": (relative / name).as_posix(),
            "sha256": frozen.digest(data),
            "size_bytes": len(data),
        }

    registry_bytes = json.dumps(crosswalk, indent=2, allow_nan=False).encode()
    stage_bytes = json.dumps(stage_crosswalk, indent=2, allow_nan=False).encode()
    control = {
        "schema_version": 1,
        "repository_root": str(checkout),
        "private_root": str(root),
        "report_directory": str(report),
        "registry_source": plan["registry_source"],
        "registry_crosswalk": generated_locator("registry_crosswalk_PRIVATE.json", registry_bytes),
        "canonical_metadata_tar": plan["canonical_metadata_tar"],
        "stage1f_source": source_specs["case_csv"],
        "stage1f_crosswalk": generated_locator("stage1f_crosswalk_PRIVATE.json", stage_bytes),
        "experiments": experiments,
    }
    if external_metadata:
        control["metadata_root"] = str(output)
    evidence = {
        "status": "MANIFEST_PREPARATION_VALIDATED_REQUIRES_SCIENTIFIC_REVIEW",
        "models_hash_size_verified": 24,
        "canonical_metadata_verified": 24,
        "original_cases_verified": 48,
        "original_recovery_members_verified": 8,
        "source_contents_unchanged": True,
        "model_predictions_executed": 0,
        "feature_hash_method": "COMPACT_JSON_ORDER_PRESERVED",
        "original_generating_expression_independently_recovered": False,
        "dependency_versions": {
            name: importlib.metadata.version(name) for name in ("numpy", "pandas", "pyarrow")
        },
        "experiments": aggregates,
    }
    control_bytes = json.dumps(control, indent=2, allow_nan=False).encode()
    receipt = {
        "control_sha256": frozen.digest(control_bytes),
        "plan_sha256": expected_plan_hash,
        "provenance": provenance_spec,
        "source_container_sha256": list(reader.hashes.values()),
        "original_feature_hash_encoding": "json.dumps(features,separators=(',',':')) UTF-8",
        "inference_report_feature_hash_encoding": "json.dumps(features) UTF-8; distinct encoding",
    }
    frozen.no_links(output)
    output.mkdir()
    for name, data in [
        ("registry_crosswalk_PRIVATE.json", registry_bytes),
        ("stage1f_crosswalk_PRIVATE.json", stage_bytes),
        ("inference_control_PRIVATE.json", control_bytes),
        ("build_receipt_PRIVATE.json", json.dumps(receipt, indent=2).encode()),
        ("shareable_preflight.json", json.dumps(evidence, indent=2).encode()),
    ]:
        with (output / name).open("xb") as handle:
            handle.write(data)
    return evidence


class PrivateParser(argparse.ArgumentParser):
    def error(self, message):
        raise frozen.ContractError("INVALID_COMMAND_ARGUMENTS")


def main(argv=None):
    parser = PrivateParser(prog="build_private_inference_manifest.py", description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    try:
        args = parser.parse_args(argv)
        report = build(args.plan, args.plan_sha256)
    except Exception as error:
        code = str(error) if isinstance(error, frozen.ContractError) else type(error).__name__
        print(json.dumps({"status": "MANIFEST_PREPARATION_STOP", "diagnostic": code}))
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
