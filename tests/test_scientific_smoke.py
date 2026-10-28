"""Known-answer checks using invented arrays only; no models or research data."""

import numpy as np
import pandas as pd
import pytest
from hydrobc.evaluation import deterministic_metrics
from hydrobc.training import (
    _prediction_from_model_output,
    _training_label,
    apply_prediction_floor,
)


def test_deterministic_metrics_perfect_forecast():
    scores = deterministic_metrics(np.array([1, 2, 3]), np.array([1, 2, 3]))
    for name in ("KGE", "KGE2012", "NSE", "correlation", "variability_ratio", "bias_ratio"):
        assert scores[name] == pytest.approx(1.0)
    for name in ("RMSE", "MAE", "PBIAS", "NRMSE_std"):
        assert scores[name] == pytest.approx(0.0)


def test_deterministic_metrics_known_additive_bias():
    # Errors are all +1; observed squared deviations sum to 2.
    scores = deterministic_metrics(np.array([1, 2, 3]), np.array([2, 3, 4]))
    expected = {
        "RMSE": 1.0,
        "MAE": 1.0,
        "NSE": -0.5,
        "PBIAS": 50.0,
        "KGE": 0.5,
        "KGE2012": 1.0 - np.sqrt(13.0) / 6.0,
        "correlation": 1.0,
        "variability_ratio": 1.0,
        "bias_ratio": 1.5,
        "NRMSE_std": np.sqrt(1.5),
    }
    for name, value in expected.items():
        assert scores[name] == pytest.approx(value)


def test_deterministic_metrics_use_only_finite_pairs():
    scores = deterministic_metrics(
        np.array([1, 2, 3, np.nan, 100]), np.array([2, 3, 4, 100, np.inf])
    )
    assert scores["RMSE"] == pytest.approx(1.0)
    assert scores["NSE"] == pytest.approx(-0.5)
    assert scores["PBIAS"] == pytest.approx(50.0)


@pytest.mark.parametrize("observed", [[np.nan, np.nan], [0.0, 0.0]])
def test_deterministic_metrics_undefined_skill(observed):
    scores = deterministic_metrics(np.array(observed), np.array([0.0, 0.0]))
    for name in ("KGE", "KGE2012", "NSE", "correlation"):
        assert np.isnan(scores[name])


@pytest.mark.parametrize(
    ("model_output", "expected"),
    [(0.0, [0.0, 3.0, 8.0]), (np.log(2.0), [1.0, 7.0, 17.0])],
)
def test_log_residual_inversion_known_answers(model_output, expected):
    # A log(2) residual doubles (1 + raw), rather than discharge itself.
    corrected = _prediction_from_model_output(
        np.array([0.0, 3.0, 8.0]), np.full(3, model_output), "log_residual"
    )
    np.testing.assert_allclose(corrected, expected, rtol=1e-6, atol=1e-6)
    assert corrected.dtype == np.float32


def test_log_residual_training_label_round_trip():
    frame = pd.DataFrame({"Streamflow": [0.0, 3.0, 8.0], "synthetic_target": [1.0, 7.0, 17.0]})
    labels = _training_label(frame, "synthetic_target", "log_residual")
    np.testing.assert_allclose(labels, np.log(2.0), rtol=1e-6)
    corrected = _prediction_from_model_output(frame["Streamflow"], labels, "log_residual")
    np.testing.assert_allclose(corrected, frame["synthetic_target"], rtol=1e-6)


def test_log_residual_inversion_rejects_negative_raw_discharge():
    with pytest.raises(ValueError, match="non-negative raw streamflow"):
        _prediction_from_model_output(np.array([-1.0]), np.array([0.0]), "log_residual")


def test_zero_floor_after_log_residual_inversion():
    # raw=3 and residual=-log(8) gives -0.5 before the physical floor.
    corrected = _prediction_from_model_output(
        np.array([3.0, 0.0, 3.0, np.nan]),
        np.array([-np.log(8.0), 0.0, 0.0, 0.0]),
        "log_residual",
    )
    original = corrected.copy()
    floored, floor, applied = apply_prediction_floor(
        corrected, pd.DataFrame(index=range(4)), strategy="zero"
    )
    np.testing.assert_allclose(original, [-0.5, 0.0, 3.0, np.nan], atol=1e-6)
    np.testing.assert_allclose(floored, [0.0, 0.0, 3.0, np.nan])
    np.testing.assert_array_equal(floor, np.zeros(4))
    np.testing.assert_array_equal(applied, [1, 0, 0, 0])
    np.testing.assert_array_equal(corrected, original)
