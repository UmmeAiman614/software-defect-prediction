"""Tests for CSV validation and invalid-input handling."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.prediction import PredictionValidationError, validate_prediction_data  # noqa: E402
from src.utils import TARGET_COLUMN  # noqa: E402

FEATURES = ["loc", "v(g)", "ev(g)", "n", "branchCount"]


def test_valid_data_passes():
    frame = pd.DataFrame({f: [1, 2, 3] for f in FEATURES})
    features, warnings = validate_prediction_data(frame, FEATURES)
    assert list(features.columns) == FEATURES
    assert warnings == []


def test_missing_column_message():
    frame = pd.DataFrame({f: [1] for f in FEATURES[:-1]})
    with pytest.raises(PredictionValidationError, match="Missing required metric"):
        validate_prediction_data(frame, FEATURES)


def test_target_column_rejected():
    frame = pd.DataFrame({f: [1] for f in FEATURES})
    frame[TARGET_COLUMN] = ["true"]
    with pytest.raises(PredictionValidationError, match="target label"):
        validate_prediction_data(frame, FEATURES)


def test_empty_dataframe_rejected():
    with pytest.raises(PredictionValidationError, match="no data rows"):
        validate_prediction_data(pd.DataFrame(), FEATURES)


def test_non_numeric_values_rejected():
    frame = pd.DataFrame({f: [1] for f in FEATURES})
    frame["loc"] = frame["loc"].astype(object)  # allow text in pandas 3.x
    frame.loc[0, "loc"] = "not_a_number"
    with pytest.raises(PredictionValidationError, match="Non-numeric"):
        validate_prediction_data(frame, FEATURES)


def test_missing_values_strict_and_lenient():
    frame = pd.DataFrame({f: [1.0] for f in FEATURES})
    frame.loc[0, "n"] = None
    with pytest.raises(PredictionValidationError, match="missing metric"):
        validate_prediction_data(frame, FEATURES, strict_missing=True)
    features, warnings = validate_prediction_data(frame, FEATURES, strict_missing=False)
    assert features.isna().sum().sum() == 1
    assert any("Median imputation" in warning for warning in warnings)


def test_infinite_values_rejected():
    frame = pd.DataFrame({f: [1.0] for f in FEATURES})
    frame.loc[0, "n"] = float("inf")
    with pytest.raises(PredictionValidationError, match="Infinite"):
        validate_prediction_data(frame, FEATURES)


def test_negative_values_pass_with_warning():
    frame = pd.DataFrame({f: [1.0] for f in FEATURES})
    frame.loc[0, "loc"] = -5.0
    features, warnings = validate_prediction_data(frame, FEATURES)
    assert features.loc[0, "loc"] == -5.0
    assert any("Negative metric value" in warning for warning in warnings)
