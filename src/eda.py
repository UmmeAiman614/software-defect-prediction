"""Exploratory data analysis and real visualisation generation."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless-safe; the Streamlit app creates its own charts

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .utils import (
    FIGURES_DIR,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    TARGET_COLUMN,
    ensure_directories,
    save_json,
)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 120, "figure.autolayout": True})


def _class_name(value: int) -> str:
    return POSITIVE_LABEL if int(value) == 1 else NEGATIVE_LABEL


def generate_descriptive_statistics(frame: pd.DataFrame) -> dict[str, Any]:
    """Return a JSON-serialisable statistical summary of the cleaned dataset."""
    features = [c for c in frame.columns if c != TARGET_COLUMN]
    describe = frame[features].describe().T
    describe["skew"] = frame[features].skew()
    describe["kurtosis"] = frame[features].kurtosis()

    counts = frame[TARGET_COLUMN].value_counts()
    positive = int(counts.get(1, 0))
    negative = int(counts.get(0, 0))
    total = positive + negative

    return {
        "description": describe.round(4).to_dict(orient="index"),
        "class_distribution": {
            POSITIVE_LABEL: positive,
            NEGATIVE_LABEL: negative,
        },
        "class_percentages": {
            POSITIVE_LABEL: round(100 * positive / total, 2) if total else 0,
            NEGATIVE_LABEL: round(100 * negative / total, 2) if total else 0,
        },
        "imbalance_ratio_negative_to_positive": (
            round(negative / positive, 3) if positive else None
        ),
    }


def detect_outliers_iqr(frame: pd.DataFrame) -> dict[str, Any]:
    """Count IQR-based outliers per feature (inspection only, no removal)."""
    features = [c for c in frame.columns if c != TARGET_COLUMN]
    result: dict[str, Any] = {}
    for column in features:
        series = frame[column].dropna()
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < low) | (series > high)).sum())
        result[column] = {
            "outlier_count": count,
            "outlier_percentage": round(100 * count / len(series), 2) if len(series) else 0,
            "lower_bound": round(float(low), 4),
            "upper_bound": round(float(high), 4),
        }
    return result


def generate_eda_artifacts(frame: pd.DataFrame, output_dir=FIGURES_DIR) -> dict[str, Any]:
    """Create all EDA figures and JSON summaries from the real cleaned data."""
    ensure_directories()
    from pathlib import Path

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = [c for c in frame.columns if c != TARGET_COLUMN]
    labelled = frame.copy()
    labelled["class"] = labelled[TARGET_COLUMN].map(_class_name)

    paths: dict[str, str] = {}

    # 1. Class distribution -------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = labelled["class"].value_counts()
    colors = ["#e74c3c" if POSITIVE_LABEL in counts.index else "#3498db", "#3498db"]
    order = [c for c in (POSITIVE_LABEL, NEGATIVE_LABEL) if c in counts.index]
    sns.barplot(
        x=order,
        y=[counts[c] for c in order],
        hue=order,
        ax=ax,
        palette=colors[: len(order)],
        legend=False,
    )
    for index, value in enumerate(counts.reindex(order)):
        ax.text(index, value + 15, f"{int(value)}\n({100 * value / counts.sum():.1f}%)",
                ha="center", va="bottom", fontsize=10)
    ax.set_title("Buggy vs Non-Buggy Module Distribution (NASA KC1)")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of modules")
    ax.set_ylim(0, max(counts.values) * 1.18)
    fig.tight_layout()
    path = output_dir / "class_distribution.png"
    fig.savefig(path)
    plt.close(fig)
    paths["class_distribution"] = str(path)

    # 2. Correlation heatmap ------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 11))
    correlation = frame[features].corr(numeric_only=True)
    sns.heatmap(
        correlation,
        ax=ax,
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        annot=False,
    )
    ax.set_title("Feature Correlation Heatmap (NASA KC1)")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    path = output_dir / "correlation_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    paths["correlation_heatmap"] = str(path)

    # Highly correlated feature pairs (|r| >= 0.9) excluding the diagonal.
    high_pairs = []
    for i, first in enumerate(features):
        for second in features[i + 1 :]:
            value = correlation.loc[first, second]
            if pd.notna(value) and abs(value) >= 0.90:
                high_pairs.append(
                    {"feature_a": first, "feature_b": second, "pearson_r": round(float(value), 4)}
                )

    # 3. Important feature distributions -----------------------------------
    # These Halstead/size metrics are well known in defect-prediction literature.
    key_features = [f for f in ("loc", "v", "e", "t", "branchCount", "lOCode") if f in features]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, column in zip(axes.flat, key_features):
        for label, colour in ((NEGATIVE_LABEL, "#3498db"), (POSITIVE_LABEL, "#e74c3c")):
            values = labelled.loc[labelled["class"] == label, column].dropna()
            ax.hist(values, bins=30, alpha=0.6, label=label, color=colour, density=True)
        ax.set_title(column)
        ax.set_xlabel(column)
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)
    fig.suptitle("Key Software-Metric Distributions by Class", fontsize=14)
    fig.tight_layout()
    path = output_dir / "feature_distributions.png"
    fig.savefig(path)
    plt.close(fig)
    paths["feature_distributions"] = str(path)

    # 4. Class-wise box plots ----------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, column in zip(axes.flat, key_features):
        sns.boxplot(
            data=labelled,
            x="class",
            y=column,
            ax=ax,
            order=[NEGATIVE_LABEL, POSITIVE_LABEL],
            showfliers=False,
        )
        ax.set_title(f"{column} by class")
        ax.set_xlabel("")
    fig.suptitle("Class-Wise Software-Metric Comparisons (outliers hidden)", fontsize=14)
    fig.tight_layout()
    path = output_dir / "class_comparisons.png"
    fig.savefig(path)
    plt.close(fig)
    paths["class_comparisons"] = str(path)

    # 5. Outlier counts ------------------------------------------------------
    outliers = detect_outliers_iqr(frame)
    result = {
        "descriptive_statistics": generate_descriptive_statistics(frame),
        "highly_correlated_pairs": high_pairs,
        "iqr_outliers": outliers,
        "figures": paths,
    }
    save_json(result, FIGURES_DIR.parent / "evaluation" / "eda_summary.json")
    return result
