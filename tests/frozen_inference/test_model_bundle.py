"""Native deployment checks reuse the existing hand-specified synthetic tree."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hydrobc_portable import frozen_inference as fi
from hydrobc_portable import model_bundle as deployment

SPEC = importlib.util.spec_from_file_location(
    "bundle_native_fixture", Path(__file__).with_name("test_native_integration.py")
)
native = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = native
SPEC.loader.exec_module(native)


@pytest.fixture
def deployment_bundle(tmp_path, monkeypatch):
    def no_training(*args, **kwargs):
        raise AssertionError("Frozen deployment never fits or updates")

    monkeypatch.setattr(native.xgb, "train", no_training)
    monkeypatch.setattr(native.xgb.XGBRegressor, "fit", no_training)
    monkeypatch.setattr(native.xgb.Booster, "update", no_training)
    metadata = native.metadata()
    metadata["params"]["n_estimators"] = 1
    metadata["diagnostics"]["best_iteration"] = 0
    card = {
        "schema_version": 1,
        "experiment": "FULL_PERIOD",
        "initialization_month": 1,
        "synthetic": True,
        "input_units": "mm/day",
        "target_mode": "log_residual",
        "boosting_rounds": 1,
        "ordered_features_sha256": deployment.compact_feature_hash(native.FEATURES),
    }
    for role, data in [
        ("model", native.model_bytes()),
        ("metadata", json.dumps(metadata).encode()),
    ]:
        (tmp_path / f"{role}.json").write_bytes(data)
        card[role] = {"path": f"{role}.json", "sha256": fi.digest(data), "size_bytes": len(data)}

    def save():
        data = json.dumps(card).encode()
        (tmp_path / "bundle.json").write_bytes(data)
        return fi.digest(data)

    return tmp_path, card, save


def test_native_bundle_uses_independent_analytic_outputs(deployment_bundle):
    root, _, save = deployment_bundle
    model = deployment.load_bundle(root, save())
    frame = native.frame()
    mask = fi.digest(frame[native.FEATURES].isna().to_numpy("uint8").tobytes())
    result = model.predict(frame, missing_mask_sha256=mask)
    np.testing.assert_array_equal(result.xgb_model_output, [0, -1, 0, -1])
    np.testing.assert_array_equal(
        result.qbc_unfloored_specific_mmday,
        np.array([0, -0.26424111765711533, 3, -0.26424111765711533], dtype=np.float32),
    )
    np.testing.assert_array_equal(result.qbc_specific_mmday, [0, 0, 3, 0])
    np.testing.assert_array_equal(result.prediction_floor_applied, [0, 1, 0, 1])
    np.testing.assert_array_equal(result.Streamflow, [0, 1, 3, 1])
    assert result.qbc_specific_mmday.dtype == np.float32


@pytest.mark.parametrize("fault", ["hash", "month", "feature_order", "rounds", "units"])
def test_deployment_identity_failures(deployment_bundle, fault):
    root, card, save = deployment_bundle
    if fault == "hash":
        card["model"]["sha256"] = "0" * 64
    elif fault == "month":
        card["initialization_month"] = 13
    elif fault == "feature_order":
        card["ordered_features_sha256"] = deployment.compact_feature_hash(
            list(reversed(native.FEATURES))
        )
    elif fault == "rounds":
        card["boosting_rounds"] = 2
    else:
        card["input_units"] = "mm/month"
    with pytest.raises(fi.ContractError):
        deployment.load_bundle(root, save())


def test_deployment_requires_explicit_original_missing_mask(deployment_bundle):
    root, _, save = deployment_bundle
    model = deployment.load_bundle(root, save())
    with pytest.raises(fi.ContractError, match="missing-value mask"):
        model.predict(native.frame())


def test_b1_temporal_guard_is_preserved(deployment_bundle):
    root, card, save = deployment_bundle
    card["experiment"] = "PRE2006_B1"
    model = deployment.load_bundle(root, save())
    frame = native.frame(2017)
    with pytest.raises(fi.ContractError, match="temporal holdout"):
        model.predict(frame)


def test_output_connects_to_original_member_shift_with_unfloored_mean(deployment_bundle):
    from hydrobc.training import apply_ensemble_mean_shift_frame

    root, _, save = deployment_bundle
    model = deployment.load_bundle(root, save())
    frame = native.frame()
    mask = fi.digest(frame[native.FEATURES].isna().to_numpy("uint8").tobytes())
    mean = model.predict(frame, missing_mask_sha256=mask).iloc[[1]].copy()
    keys = ["station_id", "subid", "init_time", "valid_time", "lead"]
    members = mean[keys].loc[mean.index.repeat(2)].reset_index(drop=True)
    members["Streamflow"] = np.array([0.5, 1.5], dtype=np.float32)
    lookup = mean[keys].copy()
    lookup["ensemble_mean_model_output"] = mean.xgb_model_output
    lookup["member_correction_mmday"] = mean.qbc_unfloored_specific_mmday - mean.Streamflow
    output = apply_ensemble_mean_shift_frame(members, lookup, target_mode="log_residual")
    # Hand result: add 2/e-2 to each member, then floor separately; float32 tolerance.
    np.testing.assert_allclose(
        output.qbc_specific_mmday, [0, 0.23575888234288467], atol=1e-7, rtol=0
    )
    np.testing.assert_array_equal(output.prediction_floor_applied, [1, 0])


def test_installed_cli_native_parquet_and_fresh_output(deployment_bundle):
    root, _, save = deployment_bundle
    source = root / "synthetic inputs.parquet"
    frame = native.frame()
    frame.to_parquet(source, index=False)
    input_hash = fi.digest(source.read_bytes())
    mask = fi.digest(frame[native.FEATURES].isna().to_numpy("uint8").tobytes())
    destination = root / "new isolated predictions"
    command = [
        sys.executable,
        "-I",
        "-m",
        "hydrobc_portable.model_bundle",
        "--bundle",
        str(root),
        "--bundle-sha256",
        save(),
        "--input",
        str(source),
        "--input-sha256",
        input_hash,
        "--missing-mask-sha256",
        mask,
        "--output-directory",
        str(destination),
    ]
    # The output must also be separate from the model bundle input directory.
    destination = root.parent / "new isolated predictions"
    command[-1] = str(destination)
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["cases"] == 4
    output = native.pd.read_parquet(destination / "predictions_PRIVATE.parquet")
    np.testing.assert_array_equal(output.qbc_specific_mmday, [0, 0, 3, 0])
    np.testing.assert_array_equal(output.prediction_floor_applied, [0, 1, 0, 1])
    assert fi.digest(source.read_bytes()) == input_hash
    refused = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
    assert refused.returncode == 2
