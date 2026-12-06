"""Final one-shot evaluation of both saved models on the held-out test set."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .theme import ACCENT, BEIGE, BROWN, NAVY, TEAL, TEXT, WHITE
from .utils import (
    EVALUATION_DIR,
    EVALUATION_RESULTS_PATH,
    ERROR_ANALYSIS_PATH,
    FIGURES_DIR,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    ensure_directories,
    save_json,
)


def _serialisable_report(report: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy scalars in a classification report to native Python floats."""
    cleaned: dict[str, Any] = {}
    for key, value in report.items():
        if isinstance(value, dict):
            cleaned[key] = {
                sub_key: (round(float(sub_value), 6) if sub_key != "support"
                          else int(sub_value))
                for sub_key, sub_value in value.items()
            }
        else:
            cleaned[key] = float(value) if not isinstance(value, str) else value
    return cleaned


def compute_metrics(y_true, y_pred, y_prob) -> dict[str, Any]:
    """Compute all required classification metrics; Buggy is the positive class."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=[NEGATIVE_LABEL, POSITIVE_LABEL],
        output_dict=True,
        zero_division=0,
    )
    try:
        # sklearn returns 0.5 when every module receives the same score
        # (no ranking information); it raises only if y_true has one class.
        roc_auc = round(float(roc_auc_score(y_true, y_prob)), 6)
    except ValueError:
        roc_auc = None
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": _serialisable_report(report),
    }


def compute_majority_baseline(y_train, y_test) -> dict[str, Any]:
    """Trivial baseline: always predict the majority class learned from training data."""
    train = np.asarray(y_train)
    test = np.asarray(y_test)
    majority = 0 if int((train == 0).sum()) >= int((train == 1).sum()) else 1
    y_pred = np.full_like(test, majority)
    y_prob = np.full(len(test), float(majority), dtype="float64")
    metrics = compute_metrics(test, y_pred, y_prob)
    predicted_label = NEGATIVE_LABEL if majority == 0 else POSITIVE_LABEL
    if majority == 0:
        note = (
            "Trivial majority-class baseline: always predicts Non-Buggy. "
            "It can look accurate on imbalanced data but finds zero Buggy modules."
        )
    else:
        note = (
            "Trivial majority-class baseline: always predicts Buggy. "
            "It can look accurate when Buggy is the majority, but it makes no "
            "distinction between individual modules."
        )
    metrics["note"] = note
    metrics["predicted_class"] = predicted_label
    return metrics


def build_risk_capture_analysis(y_true, y_prob, thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """Measure how many Buggy modules the risk groups capture vs random selection."""
    from .utils import DEFAULT_RISK_THRESHOLDS

    thresholds = thresholds or DEFAULT_RISK_THRESHOLDS
    y = np.asarray(y_true).astype(int).ravel()
    probabilities = np.asarray(y_prob, dtype=float).ravel()
    if y.shape != probabilities.shape:
        raise ValueError("y_true and y_prob must have the same length.")
    if len(y) == 0:
        raise ValueError("Cannot analyse an empty test set.")

    low_boundary = float(thresholds["medium_low"])
    high_boundary = float(thresholds["high_boundary"])
    total = int(len(y))
    total_buggy = int(y.sum())
    prevalence = total_buggy / total

    masks = {
        "High": probabilities > high_boundary,
        "Medium": (probabilities >= low_boundary) & (probabilities <= high_boundary),
        "High + Medium": probabilities >= low_boundary,
        "Low": probabilities < low_boundary,
    }

    groups: dict[str, dict[str, Any]] = {}
    for name, mask in masks.items():
        selected = int(mask.sum())
        buggy = int(y[mask].sum())
        precision = buggy / selected if selected else 0.0
        groups[name] = {
            "modules": selected,
            "buggy_modules": buggy,
            "capture_rate": round(buggy / total_buggy, 6) if total_buggy else 0.0,
            "random_capture_rate": round(selected / total, 6),
            "random_expected_buggy": round(selected * prevalence, 2),
            "precision": round(precision, 6),
            "lift_vs_random": round(precision / prevalence, 6) if prevalence else None,
        }

    return {
        "test_modules": total,
        "test_buggy_modules": total_buggy,
        "prevalence": round(prevalence, 6),
        "thresholds": {
            "medium_low": low_boundary,
            "high_boundary": high_boundary,
        },
        "groups": groups,
        "definition": (
            "Capture rate = Buggy modules in the group / all Buggy test modules. "
            "Random capture = group size / test size, the share expected from selecting "
            "the same number of modules at random. Lift = group precision / prevalence."
        ),
        "note": (
            "Descriptive analysis of the one-shot held-out predictions. The risk "
            "thresholds were fixed before evaluation and were not tuned on test labels."
        ),
    }


def _style_axis(ax) -> None:
    """Apply the shared light chart style without importing Streamlit."""
    ax.figure.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#D8D2CB")
    ax.grid(axis="y", color="#E6E1DA", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.title.set_color(NAVY)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _plot_confusion_matrix(matrix: list[list[int]], title: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        np.array(matrix),
        annot=True,
        fmt="d",
        cmap=sns.light_palette(NAVY, as_cmap=True),
        xticklabels=[NEGATIVE_LABEL, POSITIVE_LABEL],
        yticklabels=[NEGATIVE_LABEL, POSITIVE_LABEL],
        ax=ax,
        cbar_kws={"label": "Modules"},
        annot_kws={"fontsize": 13, "fontweight": "bold"},
        linewidths=1,
        linecolor=WHITE,
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title)
    ax.tick_params(colors=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename)
    plt.close(fig)


def _plot_comparison(comparison: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    comparison[metrics].plot(
        kind="bar",
        ax=ax,
        color=[NAVY, ACCENT, BEIGE, TEAL, BROWN],
        width=0.78,
        edgecolor=WHITE,
    )
    _style_axis(ax)
    ax.set_title("Model comparison - held-out test set")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(len(comparison)))
    ax.set_xticklabels(
        [str(name).replace("_", " ").title() for name in comparison["model"]],
        rotation=0,
        color=TEXT,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png")
    plt.close(fig)


def _plot_feature_importance(model, feature_names: list[str]) -> pd.DataFrame:
    forest = model.named_steps["model"]
    importances = forest.feature_importances_
    series = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    series.head(15).plot(kind="barh", ax=ax, color=NAVY, edgecolor=WHITE)
    _style_axis(ax)
    ax.grid(axis="x", color="#E6E1DA", linewidth=0.8, alpha=0.85)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_title("Random Forest - Top 15 Feature Importances (mean decrease in impurity)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png")
    plt.close(fig)
    return series.reset_index(name="importance").rename(columns={"index": "feature"})


def _plot_roc_curves(models, X_test, y_test) -> None:
    """Save a real ROC curve for each model using the held-out test set."""
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    colours = [NAVY, ACCENT]
    for (name, model), colour in zip(models.items(), colours):
        probabilities = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        auc_value = roc_auc_score(y_test, probabilities)
        ax.plot(
            fpr,
            tpr,
            label=f"{name.replace('_', ' ').title()} (AUC = {auc_value:.3f})",
            color=colour,
            linewidth=2.4,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color=BEIGE, linewidth=1.5, label="Chance")
    _style_axis(ax)
    ax.grid(axis="both", color="#E6E1DA", linewidth=0.8, alpha=0.85)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC Curves - Held-Out Test Set")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve.png")
    plt.close(fig)


def build_error_analysis(
    X_test: pd.DataFrame,
    y_true,
    y_pred,
    y_prob,
    *,
    max_rows: int = 10,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return up to *max_rows* genuinely misclassified test modules."""
    errors = X_test.copy()
    errors.insert(0, "module_id", [f"TEST-{i + 1:04d}" for i in range(len(errors))])
    errors["actual_class"] = np.where(np.asarray(y_true) == 1, POSITIVE_LABEL, NEGATIVE_LABEL)
    errors["predicted_class"] = np.where(np.asarray(y_pred) == 1, POSITIVE_LABEL, NEGATIVE_LABEL)
    errors["buggy_probability"] = np.round(np.asarray(y_prob), 6)
    errors = errors.loc[errors["actual_class"] != errors["predicted_class"]].copy()

    def _error_group(row) -> str:
        """Group errors by direction + probability band, without causal claims."""
        if row["actual_class"] == POSITIVE_LABEL:
            if row["buggy_probability"] < 0.30:
                return "False negative - low probability"
            return "False negative - near threshold"
        if row["buggy_probability"] >= 0.80:
            return "False positive - high confidence"
        return "False positive - moderate confidence"

    errors["error_group"] = errors.apply(_error_group, axis=1)

    total_errors = int(len(errors))
    group_counts = {
        str(name): int(count)
        for name, count in errors["error_group"].value_counts().sort_index().items()
    }
    errors = errors.sort_values("buggy_probability", ascending=False).head(max_rows)

    summary = {
        "total_misclassified_test_modules": total_errors,
        "reported_examples": int(len(errors)),
        "false_positives": int(
            ((np.asarray(y_true) == 0) & (np.asarray(y_pred) == 1)).sum()
        ),
        "false_negatives": int(
            ((np.asarray(y_true) == 1) & (np.asarray(y_pred) == 0)).sum()
        ),
        "error_groups": group_counts,
        "note": (
            "Examples are the most confident mistakes actually made by the "
            "Random Forest on the held-out test set; none are fabricated. "
            "Groups describe error direction and confidence, not proven causes."
        ),
    }
    return errors, summary


def evaluate_models(
    models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test,
    *,
    metadata: dict[str, Any] | None = None,
    y_train=None,
) -> dict[str, Any]:
    """Evaluate saved models once on the test set and save all reports."""
    ensure_directories()
    results: dict[str, Any] = {}

    for name, model in models.items():
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        results[name] = compute_metrics(y_test, predictions, probabilities)
        _plot_confusion_matrix(
            results[name]["confusion_matrix"],
            f"{name.replace('_', ' ').title()} - Confusion Matrix",
            f"confusion_matrix_{name}.png",
        )

    majority_baseline: dict[str, Any] = {"included": False}
    if y_train is not None:
        majority_metrics = compute_majority_baseline(y_train, y_test)
        majority_baseline = {"included": True, **majority_metrics}

    comparison = pd.DataFrame(
        [
            {"model": name, **{k: v for k, v in result.items()
                               if k not in ("confusion_matrix", "classification_report")}}
            for name, result in results.items()
        ]
    )
    comparison.to_csv(EVALUATION_DIR / "model_comparison.csv", index=False)
    _plot_comparison(comparison)
    _plot_roc_curves(models, X_test, y_test)

    best_name = max(models, key=lambda n: results[n]["f1"])
    best_model = models[best_name]
    feature_importance = _plot_feature_importance(best_model, list(X_test.columns))
    feature_importance.to_csv(EVALUATION_DIR / "feature_importance.csv", index=False)

    best_probabilities = best_model.predict_proba(X_test)[:, 1]
    best_predictions = best_model.predict(X_test)
    errors, error_summary = build_error_analysis(
        X_test, y_test, best_predictions, best_probabilities, max_rows=10
    )
    errors.to_csv(ERROR_ANALYSIS_PATH, index=False)

    risk_capture = build_risk_capture_analysis(y_test, best_probabilities)

    # Overfitting analysis: training-fold CV vs held-out test metrics.
    overfitting: dict[str, Any] = {}
    if metadata:
        for name in models:
            cv_f1 = metadata.get(name, {}).get("cv", {}).get("test_f1", {}).get("mean")
            test_f1 = results[name]["f1"]
            overfitting[name] = {
                "cv_f1_mean": cv_f1,
                "test_f1": test_f1,
                "difference_test_minus_cv": (
                    round(test_f1 - cv_f1, 6) if cv_f1 is not None else None
                ),
            }

    output = {
        "models": results,
        "comparison": comparison.to_dict(orient="records"),
        "best_model_by_buggy_f1": best_name,
        "feature_importance": feature_importance.to_dict(orient="records"),
        "error_analysis_summary": error_summary,
        "risk_capture_analysis": risk_capture,
        "majority_baseline": majority_baseline,
        "overfitting_analysis": overfitting,
        "test_set_rows": int(len(X_test)),
        "evaluation_protocol": (
            "Metrics are computed once on a stratified 20% hold-out that was "
            "never used for training, hyperparameter tuning or threshold selection. "
            "The majority-class baseline is a trivial reference, and the risk-capture "
            "analysis is descriptive, not used for tuning."
        ),
    }
    save_json(output, EVALUATION_RESULTS_PATH)
    print(f"[evaluate] Saved evaluation results to {EVALUATION_RESULTS_PATH}")
    print(comparison.to_string(index=False))
    return output
