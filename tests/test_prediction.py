"""Tests for saved-model loading, single/batch prediction and latency targets."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_raw_data  # noqa: E402
from src.preprocessing import clean_dataset  # noqa: E402
from src.prediction import (  # noqa: E402
    MODEL_FILES,
    PredictionValidationError,
    load_feature_names,
    load_model,
    predict_batch,
    predict_single,
)
from src.utils import MODELS_DIR, POSITIVE_LABEL  # noqa: E402

MODELS_READY = all(path.exists() for path in MODEL_FILES.values()) and (
    MODELS_DIR / "model_metadata.json"
).exists()

pytestmark = pytest.mark.skipif(
    not MODELS_READY,
    reason="Trained model artifacts are not present yet; run python -m src.train",
)


def test_models_load_from_disk():
    for name in MODEL_FILES:
        model = load_model(name)
        assert hasattr(model, "predict_proba")
        assert hasattr(model, "named_steps")
        assert "preprocessor" in model.named_steps
        assert "model" in model.named_steps


def test_feature_names_match_training():
    features = load_feature_names()
    assert len(features) == 21
    assert "defects" not in features


def _sample_rows(n: int = 25) -> pd.DataFrame:
    cleaned, _ = clean_dataset(load_raw_data())
    return cleaned.drop(columns=["defects"]).head(n)


def test_batch_predictions_match_offline_model():
    model = load_model("random_forest")
    features = load_feature_names()
    sample = _sample_rows(20)

    expected = model.predict_proba(sample[features])[:, 1]
    results, warnings = predict_batch(model, sample, features)
    assert len(results) == 20
    assert warnings == []
    assert (results["buggy_probability"].to_numpy() - expected).__abs__().max() < 1e-6
    assert set(results["prediction"]) <= {POSITIVE_LABEL, "Non-Buggy"}
    assert {"risk_level", "testing_priority", "recommended_action"} <= set(results.columns)


def test_single_prediction_matches_batch():
    model = load_model("random_forest")
    features = load_feature_names()
    row = _sample_rows(1).iloc[0].to_dict()

    single = predict_single(model, row, features)
    batch, _ = predict_batch(model, pd.DataFrame([row]), features)
    assert single["buggy_probability"] == batch.iloc[0]["buggy_probability"]
    assert single["prediction"] == batch.iloc[0]["prediction"]


def test_single_prediction_latency():
    model = load_model("random_forest")
    features = load_feature_names()
    row = _sample_rows(1).iloc[0].to_dict()
    start = time.perf_counter()
    predict_single(model, row, features)
    elapsed = time.perf_counter() - start
    assert elapsed <= 3.0, f"Single prediction took {elapsed:.3f}s (limit 3s)"


def test_batch_1000_rows_latency():
    model = load_model("random_forest")
    features = load_feature_names()
    base = _sample_rows(20)
    large = pd.concat([base] * 50, ignore_index=True)
    start = time.perf_counter()
    results, _ = predict_batch(model, large, features)
    elapsed = time.perf_counter() - start
    assert len(results) == 1000
    assert elapsed <= 10.0, f"Batch of 1000 took {elapsed:.3f}s (limit 10s)"


def test_unknown_model_raises():
    with pytest.raises(PredictionValidationError, match="Unknown model"):
        load_model("not_a_model")


def test_ten_valid_csv_variants_processed():
    """Acceptance criterion: 10/10 valid prepared CSVs process without errors."""
    model = load_model("random_forest")
    features = load_feature_names()
    base = _sample_rows(20)

    processed = 0
    for index in range(10):
        variant = base.copy()
        if index % 2 == 0:
            variant = variant.iloc[: 5 + index]  # different row counts
        if index % 3 == 0:
            variant = variant[list(reversed(features))]  # reordered columns
        if index % 4 == 0:
            variant.insert(0, "module_id", [f"M{index}-{i}" for i in range(len(variant))])
        results, _ = predict_batch(model, variant, features)
        assert len(results) == len(variant)
        assert results["buggy_probability"].between(0, 1).all()
        processed += 1
    assert processed == 10


def test_downloadable_sample_matches_offline_model():
    """The bundled sample CSV must score exactly like direct model input."""
    from src.csv_utils import SAMPLE_PREDICTION_PATH

    sample = pd.read_csv(SAMPLE_PREDICTION_PATH)
    features = load_feature_names()
    assert set(features).issubset(sample.columns)
    assert "defects" not in sample.columns

    model = load_model("random_forest")
    expected = model.predict_proba(sample[features])[:, 1]
    results, warnings = predict_batch(model, sample, features)
    assert warnings == []
    assert len(results) == len(sample)
    assert (results["buggy_probability"].to_numpy() - expected).__abs__().max() < 1e-6


RANDOM_TEST_DIR = Path(__file__).resolve().parent.parent / "demo_data" / "random_tests"
VALID_RANDOM_FILES = [
    "random_mixed_25.csv",
    "random_mixed_100.csv",
    "random_high_complexity_15.csv",
    "random_low_complexity_15.csv",
    "random_edge_values_8.csv",
    "random_reordered_30.csv",
    "negative_values_warning.csv",
]
INVALID_RANDOM_FILES = {
    "invalid_missing_column.csv": "Missing required metric column",
    "invalid_non_numeric.csv": "Non-numeric metric value",
    "invalid_with_target.csv": "target label",
    "invalid_empty.csv": "no data rows",
}


@pytest.mark.parametrize("filename", VALID_RANDOM_FILES)
def test_random_smoke_test_files_predict_without_error(filename: str):
    frame = pd.read_csv(RANDOM_TEST_DIR / filename)
    model = load_model("random_forest")
    features = load_feature_names()

    results, warnings = predict_batch(
        model, frame, features, strict_missing=True, thresholds=None
    )

    assert len(results) == len(frame)
    assert results["buggy_probability"].between(0, 1).all()
    assert {"risk_level", "testing_priority", "recommended_action"} <= set(results.columns)
    if filename == "negative_values_warning.csv":
        assert warnings and "Negative metric" in warnings[0]
    else:
        assert warnings == []


@pytest.mark.parametrize(
    "filename, message", sorted(INVALID_RANDOM_FILES.items())
)
def test_random_invalid_files_fail_with_clear_message(filename: str, message: str):
    frame = pd.read_csv(RANDOM_TEST_DIR / filename)
    model = load_model("random_forest")
    features = load_feature_names()

    with pytest.raises(PredictionValidationError, match=message):
        predict_batch(model, frame, features, strict_missing=True)
