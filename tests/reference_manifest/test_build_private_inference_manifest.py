"""Entirely invented sources; native Parquet decoding, no executable model weights."""

import csv
import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts/release_v29/build_private_inference_manifest.py"
)
SPEC = importlib.util.spec_from_file_location("manifest_builder", SCRIPT)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)
FEATURES = ["Streamflow", "lead", *[f"invented_{n}" for n in range(42)]]
# Independent literal original header; do not derive this oracle from builder constants.
HEADER = (
    "experiment,continent,initial_month,station_id,subid,init_time,valid_time,lead,split,"
    "ref_xgb_model_output,calc_xgb_model_output,absdiff_xgb_model_output,pass_xgb_model_output,"
    "ref_qbc_unfloored_specific_mmday,calc_qbc_unfloored_specific_mmday,"
    "absdiff_qbc_unfloored_specific_mmday,pass_qbc_unfloored_specific_mmday,"
    "ref_qbc_specific_mmday,calc_qbc_specific_mmday,absdiff_qbc_specific_mmday,"
    "pass_qbc_specific_mmday,pass_prediction_floor_applied,case_pass"
).split(",")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(rows, fields):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def tar_bytes(members):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return output.getvalue()


def parquet_bytes(frame):
    output = io.BytesIO()
    frame.to_parquet(output, engine="pyarrow", index=False)
    return output.getvalue()


@pytest.fixture
def sources(tmp_path, monkeypatch):
    for variable in ("CI", "GITHUB_ACTIONS"):
        monkeypatch.delenv(variable, raising=False)

    # Any accidental model loading or scientific computation must fail this test.
    def forbidden(*args, **kwargs):
        raise AssertionError("MODEL EXECUTION IS FORBIDDEN IN MANIFEST PREPARATION")

    for name in ("load_model", "prepare", "run", "scientific_outputs"):
        monkeypatch.setattr(builder.frozen, name, forbidden)
    monkeypatch.setattr(tarfile.TarFile, "extract", forbidden)
    monkeypatch.setattr(tarfile.TarFile, "extractall", forbidden)
    root = tmp_path / "private synthetic inputs with spaces"
    root.mkdir()
    plan = {
        "schema_version": 1,
        "private_root": str(root),
        "output_directory": str(root / "new metadata"),
        "repository_root": str(SCRIPT.parents[2]),
        "inference_report_directory": str(tmp_path / "future inference evidence"),
        "models": [],
        "registry_verified_tokens": {
            "trial_to_exact_sidecar_match": "SYNTHETIC_VERIFIED",
            "model_sha_month_mapping": "SYNTHETIC_VERIFIED",
        },
        "summary_metric_map": {
            metric: f"audit_{index}" for index, metric in enumerate(builder.METRICS)
        },
        "holdout_column": "split",
        "holdout_value": "test",
        "reference_columns": {
            name: f"archived_{name}" for name in [*builder.METRICS, builder.frozen.FLAGS]
        },
    }

    def store(name, data):
        (root / name).write_bytes(data)
        return {"path": name, "sha256": sha(data), "size_bytes": len(data)}

    registry, metadata, cases, members, summaries = [], {}, [], {}, []
    for family, year in [("FULL_PERIOD", 1990), ("PRE2006_B1", 2006)]:
        for month in range(1, 13):
            model = store(f"{family}_{month}.json", f"NOT A MODEL {family} {month}".encode())
            member = f"sidecars/{family}_{month}.json"
            metadata[member] = json.dumps(
                {
                    "features": FEATURES,
                    "requested_features": [*FEATURES, "DoR"],
                    "target_mode": "log_residual",
                    "params": {"objective": "reg:pseudohubererror", "n_estimators": 2},
                    "diagnostics": {
                        "objective": "reg:pseudohubererror",
                        "best_iteration": 1,
                        "excluded_all_missing_features": ["DoR"],
                    },
                }
            ).encode()
            plan["models"].append(
                {
                    "experiment": family,
                    "initialization_month": month,
                    "model": model,
                    "metadata_member": member,
                }
            )
            registry.append(
                {
                    "experiment": family,
                    "initialization_month": month,
                    "model_sha256": model["sha256"],
                    "model_bytes": model["size_bytes"],
                    "ordered_features_count": 44,
                    "ordered_features_sha256": sha(
                        json.dumps(FEATURES, separators=(",", ":")).encode()
                    ),
                    "xgboost_objective": "reg:pseudohubererror",
                    "selected_trial_in_original_freja_audit": 36
                    if (family, month) == ("FULL_PERIOD", 7)
                    else 2,
                    "trial_to_exact_sidecar_match": "SYNTHETIC_VERIFIED",
                    "target_mode_from_frozen_sidecar": "log_residual",
                    "model_sha_month_mapping": "SYNTHETIC_VERIFIED",
                }
            )
        predictors, references = [], []
        for station in range(1, 5):
            for lead in range(6):
                key = {
                    "continent": "ice-greenland",
                    "station_id": station,
                    "subid": station + 100,
                    "init_time": f"{year}-01-01",
                    "valid_time": f"{year}-{lead + 1:02}-01",
                    "lead": lead,
                }
                row = dict(
                    key,
                    experiment=family,
                    initial_month=1,
                    split="test",
                    case_pass="True",
                    pass_prediction_floor_applied="True",
                )
                # Hand-set values; no prediction, inversion, or model calculation.
                for metric, value in zip(builder.METRICS, (0.25, 1.5, 1.5), strict=True):
                    row.update(
                        {
                            f"ref_{metric}": value,
                            f"calc_{metric}": value,
                            f"absdiff_{metric}": 0,
                            f"pass_{metric}": "True",
                        }
                    )
                cases.append(row)
                predictor = dict.fromkeys(FEATURES, 2.0)
                predictor.update(key, split="test")
                if station == 1:
                    predictor[FEATURES[-1]] = np.nan
                predictors.append(predictor)
                references.append(
                    dict(
                        key,
                        split="test",
                        **{
                            plan["reference_columns"][name]: value
                            for name, value in zip(
                                [*builder.METRICS, builder.frozen.FLAGS],
                                (0.25, 1.5, 1.5, 0),
                                strict=True,
                            )
                        },
                    )
                )
        members[f"{family}/config.json"] = b'{"synthetic":true}'
        members[f"{family}/predictors.parquet"] = parquet_bytes(pd.DataFrame(predictors))
        members[f"{family}/references.parquet"] = parquet_bytes(pd.DataFrame(references))
        summaries.append(
            {
                "experiment": family,
                "month": 1,
                "continent": "ice-greenland",
                "xgboost_runtime": "synthetic-not-executed",
                "model_sha256_from_stage1d": next(
                    r["model_sha256"]
                    for r in registry
                    if r["experiment"] == family and r["initialization_month"] == 1
                ),
                "optuna_trial": "2",
                "features": 44,
                "n_cases": 24,
                "holdout": "synthetic",
                "temporal_subset": "synthetic",
                "atol": 1e-5,
                "rtol": 1e-5,
                "metric_checks": {
                    name: {"pass": 24, "max_abs_diff": 0, "failures": 0}
                    for name in plan["summary_metric_map"].values()
                },
                "floor_flag_failures": 0,
                "status": "PASS",
            }
        )
    members["STAGE1F/stage1f_cases_PRIVATE.csv"] = csv_bytes(cases, HEADER)
    members["STAGE1F/synthetic_summary.json"] = json.dumps(
        {"checks": summaries, "method": "synthetic"}
    ).encode()
    plan["stage1f_members"] = {
        "case_csv": "STAGE1F/stage1f_cases_PRIVATE.csv",
        "verification_summary": "STAGE1F/synthetic_summary.json",
        **{
            f"{family}_{role}": f"{family}/{name}"
            for family in builder.FAMILIES
            for role, name in [
                ("config", "config.json"),
                ("predictors", "predictors.parquet"),
                ("reference", "references.parquet"),
            ]
        },
    }
    plan["registry_source"] = store("registry.csv", csv_bytes(registry, builder.REGISTRY_HEADER))
    plan["canonical_metadata_tar"] = store("canonical.tar.gz", tar_bytes(metadata))

    def rebuild_archive():
        provenance = {
            "classification": "SYNTHETIC",
            "created_utc": "synthetic",
            "scope": "synthetic",
            "files": [
                {
                    "archive_member": name,
                    "original_path_PRIVATE": "never-output-this",
                    "bytes": len(data),
                    "sha256": sha(data),
                }
                for name, data in members.items()
            ],
        }
        plan["stage1f_archive"] = store(
            "stage1f.tar.gz",
            tar_bytes(
                dict(members, **{"PROVENANCE_PRIVATE.json": json.dumps(provenance).encode()})
            ),
        )

    rebuild_archive()

    def execute():
        path = tmp_path / "private_plan.json"
        data = json.dumps(plan).encode()
        path.write_bytes(data)
        return builder.build(path, sha(data))

    return plan, members, cases, summaries, rebuild_archive, execute, root


def test_complete_preparation_native_parquet_without_any_inference(sources):
    plan, _, _, _, _, execute, root = sources
    before = {p.name: sha(p.read_bytes()) for p in root.iterdir()}
    report = execute()
    assert report["original_cases_verified"] == 48
    assert report["models_hash_size_verified"] == 24
    assert report["model_predictions_executed"] == 0
    output = Path(plan["output_directory"])
    assert len(list(output.iterdir())) == 5
    control = json.loads((output / "inference_control_PRIVATE.json").read_text())
    records, _ = builder.frozen.read_registry(root, control)
    builder.frozen.validate_stage1f(root, control, control["experiments"])
    for spec in control["experiments"]:
        builder.frozen.validate_identity(spec, records[(spec["experiment"], 1)])
        assert len(spec["case_keys"]) == 4
        assert spec["features"] == FEATURES
        assert report["experiments"][spec["experiment"]]["predictor_nan_count"] == 1
    assert before == {name: sha((root / name).read_bytes()) for name in before}
    shareable = (output / "shareable_preflight.json").read_text()
    for forbidden in [
        str(root),
        "never-output-this",
        "1990-01-01",
        FEATURES[-1],
        "station_id",
        "sha256",
    ]:
        assert forbidden not in shareable
    with pytest.raises(builder.frozen.ContractError, match="FRESH_PRIVATE"):
        execute()


def test_original_header_and_hash_encoding_are_independent_oracles():
    assert builder.CASE_HEADER == HEADER
    assert builder.compact_feature_hash(["b", "a"]) == sha(b'["b","a"]')
    assert builder.compact_feature_hash(["b", "a"]) != sha(b'["a","b"]')
    assert builder.compact_feature_hash(["b", "a"]) != sha(b"b\na")


@pytest.mark.parametrize("fault", ["pass", "floor", "date", "duplicate", "subset", "schema"])
def test_original_case_constraints_are_not_invented_or_weakened(sources, fault):
    _, members, cases, _, rebuild, execute, _ = sources
    if fault == "pass":
        cases[0]["case_pass"] = "False"
    elif fault == "floor":
        cases[0]["ref_qbc_specific_mmday"] = cases[0]["calc_qbc_specific_mmday"] = 4.0
    elif fault == "date":
        cases[-1]["valid_time"] = "2017-01-01"
    elif fault == "duplicate":
        cases[1] = cases[0].copy()
    elif fault == "subset":
        cases[0]["lead"] = 6
        cases[0]["valid_time"] = "1990-07-01"
    fields = HEADER if fault != "schema" else [*HEADER, "stage"]
    members["STAGE1F/stage1f_cases_PRIVATE.csv"] = csv_bytes(cases, fields)
    rebuild()
    with pytest.raises(builder.frozen.ContractError):
        execute()


@pytest.mark.parametrize(
    "field,value",
    [
        ("n_cases", 23),
        ("floor_flag_failures", 1),
        ("optuna_trial", "9"),
        ("status", "CHECK"),
        ("model_sha256_from_stage1d", "0" * 64),
    ],
)
def test_summary_must_cross_check_original_audit(sources, field, value):
    _, members, _, summaries, rebuild, execute, _ = sources
    summaries[0][field] = value
    members["STAGE1F/synthetic_summary.json"] = json.dumps(
        {"checks": summaries, "method": "synthetic"}
    ).encode()
    rebuild()
    with pytest.raises(builder.frozen.ContractError):
        execute()


@pytest.mark.parametrize(
    "fault", ["missing", "null_key", "duplicate", "infinity", "raw_nan", "reference", "flag"]
)
def test_actual_parquet_integrity_and_reference_guards(sources, fault):
    _, members, _, _, rebuild, execute, _ = sources
    role = "references" if fault in {"reference", "flag"} else "predictors"
    member = f"FULL_PERIOD/{role}.parquet"
    frame = pd.read_parquet(io.BytesIO(members[member]))
    if fault == "missing":
        frame = frame.drop(columns=FEATURES[-1])
    elif fault == "null_key":
        frame.loc[0, "station_id"] = np.nan
    elif fault == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    elif fault in {"infinity", "raw_nan"}:
        frame.loc[0, "Streamflow"] = np.inf if fault == "infinity" else np.nan
    elif fault == "reference":
        frame.loc[0, "archived_xgb_model_output"] = 0.5
    else:
        frame.loc[0, "archived_prediction_floor_applied"] = 1
    members[member] = parquet_bytes(frame)
    rebuild()
    with pytest.raises(builder.frozen.ContractError):
        execute()


@pytest.mark.parametrize(
    "fault",
    [
        "model_hash",
        "model_size",
        "feature_hash",
        "july_trial",
        "token",
        "recovery",
        "member",
        "git_output",
        "ci",
    ],
)
def test_identity_provenance_and_local_only_guards(sources, fault, monkeypatch):
    plan, _, _, _, _, execute, root = sources
    if fault in {"model_hash", "model_size", "feature_hash", "july_trial"}:
        records = list(csv.DictReader(io.StringIO((root / "registry.csv").read_text())))
        if fault == "model_hash":
            records[0]["model_sha256"] = "0" * 64
        elif fault == "model_size":
            records[0]["model_bytes"] = "1"
        elif fault == "feature_hash":
            records[0]["ordered_features_sha256"] = sha(json.dumps(FEATURES).encode())
        else:
            records[6]["selected_trial_in_original_freja_audit"] = "35"
        data = csv_bytes(records, builder.REGISTRY_HEADER)
        (root / "registry.csv").write_bytes(data)
        plan["registry_source"].update(sha256=sha(data), size_bytes=len(data))
    elif fault == "token":
        plan["registry_verified_tokens"]["model_sha_month_mapping"] = "false"
    elif fault == "recovery":
        plan["stage1f_archive"]["sha256"] = "0" * 64
    elif fault == "member":
        plan["stage1f_members"]["case_csv"] = "../escape.csv"
    elif fault == "git_output":
        plan["output_directory"] = str(SCRIPT.parents[2] / "forbidden-output")
    else:
        monkeypatch.setenv("CI", "true")
    with pytest.raises(builder.frozen.ContractError):
        execute()


def test_cli_errors_never_disclose_private_arguments(capsys):
    assert builder.main(["--plan", "PRIVATE_SENTINEL", "--plan-sha256", "invalid"]) == 2
    output = capsys.readouterr().out
    assert "PRIVATE_SENTINEL" not in output
    assert json.loads(output)["status"] == "MANIFEST_PREPARATION_STOP"
    with pytest.raises(builder.frozen.ContractError, match="Unsafe archive member name"):
        builder.Reader(Path.cwd()).member({"path": "../not-authorized.tar.gz"}, "metadata.json")


def test_reordered_parquet_columns_preserve_metadata_feature_order(sources):
    plan, members, _, _, rebuild, execute, _ = sources
    for family in builder.FAMILIES:
        member = f"{family}/predictors.parquet"
        frame = pd.read_parquet(io.BytesIO(members[member]))
        members[member] = parquet_bytes(frame.loc[:, list(reversed(frame.columns))])
    rebuild()
    execute()
    control = json.loads(
        (Path(plan["output_directory"]) / "inference_control_PRIVATE.json").read_text()
    )
    assert all(spec["features"] == FEATURES for spec in control["experiments"])


@pytest.mark.parametrize("fault", ["feature_order", "rounds"])
def test_canonical_sidecar_checked_against_independent_registry(sources, fault):
    plan, _, _, _, _, execute, root = sources
    with tarfile.open(root / "canonical.tar.gz") as archive:
        members = {entry.name: archive.extractfile(entry).read() for entry in archive.getmembers()}
    name = next(iter(members))
    metadata = json.loads(members[name])
    if fault == "feature_order":
        metadata["features"] = list(reversed(FEATURES))
        metadata["requested_features"] = [*metadata["features"], "DoR"]
    else:
        metadata["diagnostics"]["best_iteration"] = 9
    members[name] = json.dumps(metadata).encode()
    data = tar_bytes(members)
    (root / "canonical.tar.gz").write_bytes(data)
    plan["canonical_metadata_tar"].update(sha256=sha(data), size_bytes=len(data))
    with pytest.raises(builder.frozen.ContractError):
        execute()


def test_original_recovery_digest_chain_is_checked(sources):
    plan, _, _, _, _, execute, root = sources
    with tarfile.open(root / "stage1f.tar.gz") as archive:
        members = {entry.name: archive.extractfile(entry).read() for entry in archive.getmembers()}
    # Candidate container authenticated, original provenance still names old bytes.
    members["FULL_PERIOD/config.json"] = b'{"synthetic":"changed"}'
    data = tar_bytes(members)
    (root / "stage1f.tar.gz").write_bytes(data)
    plan["stage1f_archive"].update(sha256=sha(data), size_bytes=len(data))
    with pytest.raises(builder.frozen.ContractError, match="RECOVERY_MANIFEST_MEMBER_MISMATCH"):
        execute()


def test_changed_source_is_refused_before_any_output(sources, monkeypatch):
    plan, _, _, _, _, execute, root = sources
    original = builder.Reader.verify_unchanged

    def mutate_then_verify(reader):
        with (root / "registry.csv").open("ab") as handle:
            handle.write(b"changed")
        original(reader)

    monkeypatch.setattr(builder.Reader, "verify_unchanged", mutate_then_verify)
    with pytest.raises(builder.frozen.ContractError, match="ORIGINAL_SOURCE_CHANGED"):
        execute()
    assert not Path(plan["output_directory"]).exists()
