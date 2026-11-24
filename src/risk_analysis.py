"""Risk classification and testing-priority recommendations.

Risk levels are derived strictly from the predicted Buggy-class probability.
Thresholds are configurable; any tuning must be performed on validation/CV
data only and never on the final held-out test set.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .utils import DEFAULT_RISK_THRESHOLDS, POSITIVE_LABEL

LOW = "Low Risk"
MEDIUM = "Medium Risk"
HIGH = "High Risk"

MEDIUM_WARNING = "Model unsure – manual review recommended."

RECOMMENDATIONS: dict[str, dict[str, str]] = {
    HIGH: {
        "priority": "1 - Highest",
        "action": (
            "Detailed testing and code review. Schedule this module first; "
            "inspect complex branches and Halstead metrics, and add targeted unit tests."
        ),
        "explanation": (
            "The model estimates a high probability of defects. "
            "This is a model estimate, not a guarantee that defects exist."
        ),
    },
    MEDIUM: {
        "priority": "2 - Medium",
        "action": "Additional manual review by a developer or QA engineer before release.",
        "explanation": (
            f"{MEDIUM_WARNING} The probability sits in an uncertain range where "
            "the model cannot clearly separate buggy from non-buggy modules."
        ),
    },
    LOW: {
        "priority": "3 - Lower relative",
        "action": (
            "Routine testing only; lower relative priority compared with higher-risk modules."
        ),
        "explanation": (
            "The model estimates a low defect probability. This does NOT guarantee "
            "the module is bug-free."
        ),
    },
}


def classify_risk(probability: float, thresholds: dict[str, float] | None = None) -> str:
    """Map a Buggy-class probability to Low / Medium / High risk.

    Boundaries: Low < medium_low <= Medium <= high_boundary < High.
    """
    thresholds = thresholds or DEFAULT_RISK_THRESHOLDS
    low_boundary = float(thresholds["medium_low"])
    high_boundary = float(thresholds["high_boundary"])
    if low_boundary >= high_boundary:
        raise ValueError("medium_low threshold must be smaller than high_boundary.")
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"Probability must be in [0, 1], got {probability}.")
    if probability < low_boundary:
        return LOW
    if probability <= high_boundary:
        return MEDIUM
    return HIGH


def get_recommendation(risk_level: str) -> dict[str, str]:
    """Return priority, action and explanation for a risk level."""
    try:
        return dict(RECOMMENDATIONS[risk_level])
    except KeyError as exc:
        raise ValueError(f"Unknown risk level: {risk_level}") from exc


def annotate_predictions(
    predictions: pd.DataFrame,
    *,
    probability_column: str = "buggy_probability",
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Add risk level, testing priority, action and explanation columns."""
    if probability_column not in predictions.columns:
        raise ValueError(f"Missing probability column '{probability_column}'.")

    result = predictions.copy()
    risk_levels = result[probability_column].apply(
        lambda p: classify_risk(p, thresholds)
    )
    recommendations = risk_levels.apply(get_recommendation)

    result["risk_level"] = risk_levels
    result["testing_priority"] = recommendations.apply(lambda r: r["priority"])
    result["recommended_action"] = recommendations.apply(lambda r: r["action"])
    result["risk_explanation"] = recommendations.apply(lambda r: r["explanation"])
    result["priority_rank"] = result[probability_column].rank(
        method="first", ascending=False
    ).astype(int)
    return result


def risk_distribution(annotated: pd.DataFrame) -> dict[str, Any]:
    """Summarise risk counts and percentages."""
    counts = annotated["risk_level"].value_counts()
    total = int(len(annotated))
    return {
        level: {
            "count": int(counts.get(level, 0)),
            "percentage": round(100 * counts.get(level, 0) / total, 2) if total else 0.0,
        }
        for level in (HIGH, MEDIUM, LOW)
    }


def prioritise_modules(annotated: pd.DataFrame) -> pd.DataFrame:
    """Sort modules by descending Buggy probability (highest testing attention first)."""
    return annotated.sort_values(
        "buggy_probability", ascending=False
    ).reset_index(drop=True)
