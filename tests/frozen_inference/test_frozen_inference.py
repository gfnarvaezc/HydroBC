"""Invented metadata/cases and predictor doubles only. No archived weights or training."""

import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hydrobc_portable import frozen_inference as fi

FEATURES = ["Streamflow", "lead", *[f"synthetic_{i:02}" for i in range(42)]]


def metadata():
    return {
        "features": FEATURES.copy(),
        "requested_features": [*FEATURES, "DoR"],
        "target_mode": "log_residual",
        "params": {"objective": "reg:pseudohubererror"},
        "diagnostics": {
            "objective": "reg:pseudohubererror",
            "excluded_all_missing_features": ["DoR"],
        },
    }


def cases(year=1990):
    frame = pd.DataFrame({f: np.zeros(4) for f in FEATURES})
    frame["Streamflow"] = [0.0, 1.0, 3.0, 1.0]
    frame["continent"] = "ice-greenland"
    frame["station_id"] = [1, 2, 3, 4]
    frame["subid"] = [101, 102, 103, 104]
    frame["init_time"] = frame["valid_time"] = f"{year}-01-01"
    frame["split_station"] = "test"
    return frame


def specification(frame, experiment="FULL_PERIOD"):
    return {
        "experiment": experiment,
        "case_keys": frame[fi.KEYS].to_dict("records"),
        "holdout_column": "split_station",
        "holdout_value": "test",
    }


def mask(frame):
    return fi.digest(np.isnan(frame[FEATURES].to_numpy(float)).astype("uint8").tobytes())


def test_recovered_schema_contract():
    assert fi.schema(metadata(), FEATURES) == FEATURES


@pytest.mark.parametrize(
    "change", ["order", "missing", "duplicate", "requested", "excluded", "target", "objective"]
)
def test_metadata_mismatch_refused(change):
    value = metadata()
    if change == "order":
        value["features"] = list(reversed(FEATURES))
    elif change == "missing":
        value["features"].pop()
    elif change == "duplicate":
        value["features"][-1] = FEATURES[0]
    elif change == "requested":
        value["requested_features"].remove("DoR")
    elif change == "excluded":
        value["diagnostics"]["excluded_all_missing_features"] = []
    elif change == "target":
        value["target_mode"] = "residual"
    else:
        value["params"]["objective"] = "reg:squarederror"
    with pytest.raises(fi.ContractError):
        fi.schema(value, FEATURES)


def test_predictor_order_is_the_original_metadata_order():
    frame = cases().loc[:, list(reversed(cases().columns))]
    assert list(fi.predictors(frame, FEATURES, mask(frame))) == FEATURES


@pytest.mark.parametrize("change", ["missing", "infinity", "raw_nan", "negative", "mask", "text"])
def test_predictor_errors_are_not_silently_imputed(change):
    frame = cases()
    approved_mask = mask(frame)
    if change == "missing":
        frame = frame.drop(columns=FEATURES[-1])
    elif change == "infinity":
        frame.loc[0, FEATURES[-1]] = np.inf
    elif change == "raw_nan":
        frame.loc[0, "Streamflow"] = np.nan
        approved_mask = mask(frame)
    elif change == "negative":
        frame.loc[0, "Streamflow"] = -1
    elif change == "mask":
        frame.loc[0, FEATURES[-1]] = np.nan
    else:
        frame[FEATURES[-1]] = "bad"
    with pytest.raises(fi.ContractError):
        fi.predictors(frame, FEATURES, approved_mask)


def test_original_approved_nan_is_preserved():
    frame = cases()
    frame.loc[2, FEATURES[-1]] = np.nan
    actual = fi.predictors(frame, FEATURES, mask(frame))
    assert np.isnan(actual.loc[2, FEATURES[-1]])


@pytest.mark.parametrize(
    "change",
    ["duplicate", "missing", "station", "lead", "date", "holdout", "null", "fractional", "b1_year"],
)
def test_case_scope_and_key_errors(change):
    frame = cases()
    spec = specification(frame)
    if change == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif change == "missing":
        frame = frame.iloc[:3]
    elif change == "station":
        spec["case_keys"] = spec["case_keys"][:3]
    elif change == "lead":
        frame["lead"] = 1
        spec = specification(frame)
    elif change == "date":
        frame["valid_time"] = "1990-02-01"
        spec = specification(frame)
    elif change == "holdout":
        frame["split_station"] = "train"
    elif change == "null":
        frame.loc[0, "subid"] = np.nan
    elif change == "fractional":
        frame["lead"] = 0.5
    else:
        spec["experiment"] = "PRE2006_B1"
    with pytest.raises(fi.ContractError):
        fi.select_cases(frame, spec)


def test_selection_uses_keys_and_fixed_order_not_reference_position():
    frame = cases(2006)
    spec = specification(frame, "PRE2006_B1")
    actual = fi.select_cases(frame.iloc[::-1], spec)
    assert actual.station_id.tolist() == [1, 2, 3, 4]


def test_log_inversion_and_floor_have_hand_calculated_expected_values():
    # (1 + raw) * exp(output) - 1 gives [0, 3, 1, -1/2].
    outputs = fi.scientific_outputs(
        np.array([0, 1, 3, 1], dtype=np.float32), [0, np.log(2), -np.log(2), -np.log(4)]
    )
    np.testing.assert_allclose(outputs[fi.VALUES[1]], [0, 3, 1, -0.5], atol=3e-7, rtol=1e-7)
    np.testing.assert_allclose(outputs[fi.VALUES[2]], [0, 3, 1, 0], atol=3e-7, rtol=1e-7)
    np.testing.assert_array_equal(outputs[fi.FLAGS], [0, 0, 0, 1])


def test_nonfinite_model_output_is_a_failure():
    with pytest.raises(fi.ContractError):
        fi.scientific_outputs(np.array([1.0]), [np.nan])


@pytest.mark.parametrize(
    "difference,expected", [(0.0, "PASS"), (1e-6, "REVIEW_REQUIRED"), (0.1, "FAIL")]
)
def test_exact_tolerance_and_failure_are_distinct(difference, expected):
    outputs = {name: np.ones(4) for name in fi.VALUES}
    outputs[fi.FLAGS] = np.zeros(4)
    reference = pd.DataFrame({name: np.ones(4) for name in fi.VALUES})
    reference[fi.FLAGS] = 0
    reference.loc[0, fi.VALUES[0]] += difference
    result = fi.compare(outputs, reference, {n: n for n in [*fi.VALUES, fi.FLAGS]})
    assert result["status"] == expected


def test_floor_flags_require_exact_agreement():
    outputs = {name: np.zeros(4) for name in [*fi.VALUES, fi.FLAGS]}
    reference = pd.DataFrame(outputs)
    reference.loc[0, fi.FLAGS] = 1
    assert fi.compare(outputs, reference, {n: n for n in outputs})["status"] == "FAIL"


def test_nonzero_error_against_zero_reference_has_serializable_failure_evidence():
    outputs = {name: np.full(4, 100.0) for name in fi.VALUES}
    outputs[fi.FLAGS] = np.zeros(4)
    reference = pd.DataFrame({name: np.zeros(4) for name in outputs})
    result = fi.compare(outputs, reference, {n: n for n in outputs})
    assert result["status"] == "FAIL"
    numeric = result["comparisons"][fi.VALUES[0]]
    assert numeric["max_relative_error"] is None
    assert numeric["zero_reference_disagreements"] == 4
    json.dumps(result, allow_nan=False)


def test_nonfinite_reference_is_not_masked_out():
    outputs = {name: np.zeros(4) for name in [*fi.VALUES, fi.FLAGS]}
    reference = pd.DataFrame(outputs)
    reference.loc[0, fi.VALUES[0]] = np.nan
    with pytest.raises(fi.ContractError):
        fi.compare(outputs, reference, {n: n for n in outputs})


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/drive", "a\\b", "a/../b"])
def test_archive_traversal_refused(name):
    with pytest.raises(fi.ContractError):
        fi.member_name(name)


@pytest.mark.parametrize("kind", ["file", "tar", "zip"])
def test_hash_bound_artifact_reads_without_extraction(tmp_path, kind):
    data = b'{"synthetic": true}'
    path = tmp_path / "invented"
    if kind == "file":
        path.write_bytes(data)
    elif kind == "tar":
        with tarfile.open(path, "w:gz") as archive:
            info = tarfile.TarInfo("toy.json")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    else:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("toy.json", data)
    spec = {"path": path.name, "sha256": fi.digest(path.read_bytes()), "size_bytes": len(data)}
    if kind != "file":
        spec.update(member="toy.json", member_size_bytes=len(data), member_sha256=fi.digest(data))
    assert fi.artifact(tmp_path, spec)[0] == data
    assert list(tmp_path.iterdir()) == [path]
    spec["sha256"] = "0" * 64
    with pytest.raises(fi.ContractError, match="SHA-256"):
        fi.artifact(tmp_path, spec)


def test_link_member_is_refused_even_if_not_requested(tmp_path):
    path = tmp_path / "toy.tar"
    with tarfile.open(path, "w") as archive:
        link = tarfile.TarInfo("link")
        link.type = tarfile.SYMTYPE
        link.linkname = "outside"
        archive.addfile(link)
    spec = {
        "path": path.name,
        "sha256": fi.digest(path.read_bytes()),
        "member": "link",
        "member_size_bytes": 1,
        "member_sha256": "0" * 64,
    }
    with pytest.raises(fi.ContractError, match="Nonregular"):
        fi.artifact(tmp_path, spec)


def test_duplicate_json_is_refused():
    with pytest.raises(fi.ContractError):
        fi.read_json('{"a":1,"a":2}')


@pytest.mark.parametrize("change", ["order", "rounds", "objective", "none"])
def test_booster_contract_before_predict(monkeypatch, change):
    names = list(reversed(FEATURES)) if change == "order" else FEATURES
    if change == "none":
        names = None
    booster = SimpleNamespace(
        feature_names=names,
        num_features=lambda: 44,
        num_boosted_rounds=lambda: 2 if change == "rounds" else 1,
        save_config=lambda: json.dumps(
            {
                "learner": {
                    "objective": {
                        "name": "other" if change == "objective" else "reg:pseudohubererror"
                    }
                }
            }
        ),
    )
    model = SimpleNamespace(load_model=lambda data: None, get_booster=lambda: booster)
    monkeypatch.setitem(sys.modules, "xgboost", SimpleNamespace(XGBRegressor=lambda: model))
    with pytest.raises(fi.ContractError):
        fi.load_model(b"invented, never trained", FEATURES, 1)


def control_fixture(tmp_path):
    root = tmp_path / "private synthetic"
    root.mkdir()
    manifest = {
        "schema_version": 1,
        "private_root": str(root),
        "repository_root": str(Path(__file__).resolve().parents[2]),
        "report_directory": str(tmp_path / "new report"),
        "experiments": [],
    }
    audit = root / "synthetic-audit.toy"
    audit.write_bytes(b"invented audit inputs for control-flow doubles")
    for role in (
        "registry_source",
        "registry_crosswalk",
        "canonical_metadata_tar",
        "stage1f_source",
        "stage1f_crosswalk",
    ):
        manifest[role] = {
            "path": audit.name,
            "size_bytes": audit.stat().st_size,
            "sha256": fi.digest(audit.read_bytes()),
        }
    for experiment, year in [("FULL_PERIOD", 1990), ("PRE2006_B1", 2006)]:
        frame = cases(year)
        ref = frame[fi.KEYS + ["split_station"]].copy()
        for name in [*fi.VALUES, fi.FLAGS]:
            # Zero model residual -> raw specific discharge, independently specified.
            ref[name] = [0.0, 1.0, 3.0, 1.0] if name in fi.VALUES[1:] else 0.0
        spec = specification(frame, experiment)
        spec.update(
            features=FEATURES,
            boosting_rounds=1,
            selected_trial=0,  # Invented binding, never a real January trial selection.
            initialization_month=1,
            missing_mask_sha256=mask(frame),
            reference_columns={n: n for n in [*fi.VALUES, fi.FLAGS]},
        )
        for role, data in [
            ("model", b"synthetic model double"),
            ("metadata", json.dumps(metadata()).encode()),
            ("cases", frame.to_json(orient="records").encode()),
            ("reference", ref.to_json(orient="records").encode()),
        ]:
            path = root / f"{experiment}-{role}.toy"
            path.write_bytes(data)
            spec[role] = {"path": path.name, "size_bytes": len(data), "sha256": fi.digest(data)}
        manifest["experiments"].append(spec)
    path = tmp_path / "control.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, manifest


def install_doubles(monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(
        fi,
        "table",
        lambda data, columns: pd.DataFrame(fi.read_json(data)).loc[:, list(dict.fromkeys(columns))],
    )
    monkeypatch.setattr(
        fi,
        "load_model",
        lambda *args: SimpleNamespace(
            predict=lambda matrix: np.zeros(len(matrix), dtype=np.float32)
        ),
    )
    monkeypatch.setattr(fi.importlib.metadata, "version", lambda name: "synthetic-double")
    monkeypatch.setattr(
        fi,
        "read_registry",
        lambda root, control: (
            {(s["experiment"], s["initialization_month"]): s for s in control["experiments"]},
            {root / control["registry_source"]["path"]},
        ),
    )
    monkeypatch.setattr(fi, "validate_stage1f", lambda *args: set())


def test_synthetic_control_flow_and_no_overwrite(tmp_path, monkeypatch):
    path, manifest = control_fixture(tmp_path)
    install_doubles(monkeypatch)
    before = {p: p.read_bytes() for p in Path(manifest["private_root"]).iterdir()}
    report = fi.run(path, fi.digest(path.read_bytes()), approved=True)
    assert report["status"] == "PASS"
    assert [r["cases"] for r in report["experiments"]] == [4, 4]
    assert all(p.read_bytes() == data for p, data in before.items())
    saved = Path(manifest["report_directory"]) / "summary.json"
    summary = saved.read_bytes()
    assert str(tmp_path).encode() not in summary
    assert b'"station_id"' not in summary
    with pytest.raises(fi.ContractError, match="fresh"):
        fi.run(path, fi.digest(path.read_bytes()), approved=True)
    assert saved.read_bytes() == summary


def test_invalid_second_bundle_blocks_all_prediction(tmp_path, monkeypatch):
    path, manifest = control_fixture(tmp_path)
    install_doubles(monkeypatch)
    called = []
    monkeypatch.setattr(fi, "scientific_outputs", lambda *args: called.append(True))
    manifest["experiments"][1]["metadata"]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(fi.ContractError):
        fi.run(path, fi.digest(path.read_bytes()), approved=True)
    assert not called
    assert not Path(manifest["report_directory"]).exists()


def test_ci_and_unapproved_run_block_before_any_file_access(monkeypatch):
    with pytest.raises(fi.ContractError):
        fi.run("does-not-exist", "0" * 64)
    monkeypatch.setenv("CI", "true")
    with pytest.raises(fi.ContractError):
        fi.run("does-not-exist", "0" * 64, approved=True)


def test_private_paths_inside_checkout_refused(tmp_path, monkeypatch):
    path, manifest = control_fixture(tmp_path)
    install_doubles(monkeypatch)
    manifest["report_directory"] = str(Path(__file__).resolve().parents[2] / "outputs/new")
    path.write_text(json.dumps(manifest))
    with pytest.raises(fi.ContractError, match="outside"):
        fi.run(path, fi.digest(path.read_bytes()), approved=True)


def test_input_mutation_during_inference_is_detected(tmp_path, monkeypatch):
    path, manifest = control_fixture(tmp_path)
    install_doubles(monkeypatch)
    original = fi.scientific_outputs

    def mutate(*args):
        first = manifest["experiments"][0]["cases"]["path"]
        (Path(manifest["private_root"]) / first).write_bytes(b"modified invented input")
        return original(*args)

    monkeypatch.setattr(fi, "scientific_outputs", mutate)
    with pytest.raises(fi.ContractError, match="integrity"):
        fi.run(path, fi.digest(path.read_bytes()), approved=True)
    assert not Path(manifest["report_directory"]).exists()


def test_boolean_keys_and_duplicate_columns_are_refused():
    frame = cases()
    frame["station_id"] = True
    with pytest.raises(fi.ContractError):
        fi.normalize_keys(frame)
    duplicated = pd.concat([cases(), cases()[["station_id"]]], axis=1)
    with pytest.raises(fi.ContractError, match="Duplicate table columns"):
        fi.normalize_keys(duplicated)


def test_control_hash_and_relative_roots_are_refused(tmp_path, monkeypatch):
    path, manifest = control_fixture(tmp_path)
    install_doubles(monkeypatch)
    with pytest.raises(fi.ContractError, match="Control manifest SHA"):
        fi.run(path, "0" * 64, approved=True)
    manifest["private_root"] = "relative synthetic path"
    path.write_text(json.dumps(manifest))
    with pytest.raises(fi.ContractError, match="absolute"):
        fi.run(path, fi.digest(path.read_bytes()), approved=True)


def test_archive_member_hash_is_independent_of_container_hash(tmp_path):
    path = tmp_path / "toy.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("toy", b"invented")
    spec = {
        "path": path.name,
        "sha256": fi.digest(path.read_bytes()),
        "member": "toy",
        "member_sha256": "0" * 64,
        "member_size_bytes": 8,
    }
    with pytest.raises(fi.ContractError, match="Member SHA"):
        fi.artifact(tmp_path, spec)
