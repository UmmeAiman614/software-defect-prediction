"""Tests for the one-shot evaluation helpers and saved analysis artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import (  # noqa: E402
    build_risk_capture_analysis,
    compute_majority_baseline,
)
from src.utils import EVALUATION_RESULTS_PATH  # noqa: E402


def test_majority_baseline_uses_training_majority_and_ignores_buggy_class():
    y_train = np.array([0] * 8 + [1] * 2)
    y_test = np.array([0] * 6 + [1] * 2)

    metrics = compute_majority_baseline(y_train, y_test)

    assert metrics["predicted_class"] == "Non-Buggy"
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    # Constant scores carry no ranking information; sklearn reports chance.
    assert metrics["roc_auc"] == pytest.approx(0.5)
    assert metrics["confusion_matrix"] == [[6, 0], [2, 0]]
    assert "trivial" in metrics["note"].lower()


def test_majority_baseline_can_predict_buggy_when_buggy_is_majority():
    metrics = compute_majority_baseline(
        np.array([1, 1, 1, 0]), np.array([1, 1, 0, 0])
    )

    assert metrics["predicted_class"] == "Buggy"
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(1.0)


def test_risk_capture_compares_each_group_with_random_selection():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_prob = np.array([0.90, 0.70, 0.50, 0.20, 0.65, 0.40, 0.35, 0.10, 0.05, 0.00])

    analysis = build_risk_capture_analysis(y_true, y_prob)

    assert analysis["test_modules"] == 10
    assert analysis["test_buggy_modules"] == 4
    assert analysis["prevalence"] == pytest.approx(0.4)
    assert analysis["thresholds"] == {"medium_low": 0.30, "high_boundary": 0.60}

    high = analysis["groups"]["High"]
    assert high["modules"] == 3
    assert high["buggy_modules"] == 2
    assert high["capture_rate"] == pytest.approx(0.5)
    assert high["random_capture_rate"] == pytest.approx(0.3)
    assert high["random_expected_buggy"] == pytest.approx(1.2)
    assert high["precision"] == pytest.approx(2 / 3, rel=1e-5)
    assert high["lift_vs_random"] == pytest.approx((2 / 3) / 0.4, rel=1e-5)

    medium = analysis["groups"]["Medium"]
    assert medium["modules"] == 3
    assert medium["buggy_modules"] == 1
    assert medium["capture_rate"] == pytest.approx(0.25)
    assert medium["random_capture_rate"] == pytest.approx(0.3)

    high_medium = analysis["groups"]["High + Medium"]
    assert high_medium["modules"] == 6
    assert high_medium["buggy_modules"] == 3
    assert high_medium["capture_rate"] == pytest.approx(0.75)
    assert high_medium["random_capture_rate"] == pytest.approx(0.6)

    low = analysis["groups"]["Low"]
    assert low["modules"] == 4
    assert low["buggy_modules"] == 1
    assert low["capture_rate"] == pytest.approx(0.25)
    assert low["random_capture_rate"] == pytest.approx(0.4)


def test_risk_capture_handles_empty_or_mismatched_inputs():
    with pytest.raises(ValueError, match="same length"):
        build_risk_capture_analysis([0, 1], [0.2])
    with pytest.raises(ValueError, match="empty"):
        build_risk_capture_analysis([], [])


@pytest.mark.skipif(
    not EVALUATION_RESULTS_PATH.exists(),
    reason="Saved evaluation artifacts are not present; run python -m src.train",
)
def test_saved_evaluation_includes_baseline_and_capture_analysis():
    results = json.loads(EVALUATION_RESULTS_PATH.read_text(encoding="utf-8"))

    baseline = results["majority_baseline"]
    assert baseline["included"] is True
    assert baseline["predicted_class"] in {"Buggy", "Non-Buggy"}
    assert 0.0 <= baseline["accuracy"] <= 1.0

    capture = results["risk_capture_analysis"]
    assert capture["test_modules"] == results["test_set_rows"]
    assert set(capture["groups"]) == {"High", "Medium", "High + Medium", "Low"}
    assert capture["groups"]["High + Medium"]["modules"] >= capture["groups"]["High"]["modules"]
