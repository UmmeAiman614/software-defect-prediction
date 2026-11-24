"""Tests for the configurable risk engine (Phase 8)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.risk_analysis import (  # noqa: E402
    HIGH,
    LOW,
    MEDIUM,
    MEDIUM_WARNING,
    annotate_predictions,
    classify_risk,
    get_recommendation,
    prioritise_modules,
    risk_distribution,
)


@pytest.mark.parametrize(
    "probability,expected",
    [
        (0.0, LOW),
        (0.299, LOW),
        (0.30, MEDIUM),
        (0.45, MEDIUM),
        (0.60, MEDIUM),
        (0.601, HIGH),
        (1.0, HIGH),
    ],
)
def test_risk_boundaries(probability, expected):
    assert classify_risk(probability) == expected


def test_custom_thresholds():
    thresholds = {"medium_low": 0.20, "high_boundary": 0.80}
    assert classify_risk(0.25, thresholds) == MEDIUM
    assert classify_risk(0.90, thresholds) == HIGH
    assert classify_risk(0.10, thresholds) == LOW


def test_invalid_thresholds_and_probability():
    with pytest.raises(ValueError, match="smaller"):
        classify_risk(0.5, {"medium_low": 0.7, "high_boundary": 0.2})
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        classify_risk(1.5)


def test_medium_warning_present():
    recommendation = get_recommendation(MEDIUM)
    assert MEDIUM_WARNING in recommendation["explanation"]


def test_low_risk_does_not_claim_guarantee():
    recommendation = get_recommendation(LOW)
    assert "does NOT guarantee" in recommendation["explanation"]


def test_annotate_and_prioritise():
    frame = pd.DataFrame(
        {
            "module": ["a", "b", "c"],
            "prediction": ["Buggy", "Non-Buggy", "Buggy"],
            "buggy_probability": [0.10, 0.45, 0.95],
        }
    )
    annotated = annotate_predictions(frame)
    assert list(annotated["risk_level"]) == [LOW, MEDIUM, HIGH]
    ordered = prioritise_modules(annotated)
    assert ordered["buggy_probability"].is_monotonic_decreasing
    distribution = risk_distribution(annotated)
    assert distribution[HIGH]["count"] == 1
    assert distribution[MEDIUM]["count"] == 1
    assert distribution[LOW]["count"] == 1
