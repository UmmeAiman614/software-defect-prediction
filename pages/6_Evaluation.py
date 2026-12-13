"""Page 6 - Actual evaluation metrics, confusion matrices, ROC and error analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.theme import ACCENT, NAVY, TEAL, TEXT, WHITE  # noqa: E402
from src.ui import (  # noqa: E402
    apply_chart_style,
    apply_theme,
    callout,
    page_guide,
    page_header,
    render_sidebar,
    section_header,
    style_axes,
)
from src.utils import (  # noqa: E402
    ERROR_ANALYSIS_PATH,
    EVALUATION_RESULTS_PATH,
    FIGURES_DIR,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    load_json,
)

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")
apply_theme()
apply_chart_style()
require_ready()
render_sidebar()

page_header(
    "Model Evaluation",
    "See the real test results: scores, mistakes, ROC curves and how the model behaves on unseen modules.",
    icon="📈",
)

page_guide(
    "This page is the honest report card. It shows how the Random Forest and "
    "Decision Tree performed on data they never saw during training.",
    [
        "Start with the headline scores",
        "Look at the confusion matrices and mistakes",
        "Read the interpretation at the bottom",
    ],
)

if not EVALUATION_RESULTS_PATH.exists():
    st.error("Evaluation results missing. Run `python -m src.train` first.")
    st.stop()

results = load_json(EVALUATION_RESULTS_PATH)
rf = results["models"]["random_forest"]
dt = results["models"]["decision_tree"]

st.info(results["evaluation_protocol"])

section_header(
    "Headline results",
    "Random Forest is the final model. Delta shows the difference from the Decision Tree baseline.",
)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Test modules", f"{int(results['test_set_rows']):,}")
c2.metric("RF accuracy", f"{rf['accuracy']:.3f}")
c3.metric(
    "RF Buggy recall",
    f"{rf['recall']:.3f}",
    delta=f"{rf['recall'] - dt['recall']:+.3f} vs DT",
)
c4.metric(
    "RF Buggy F1",
    f"{rf['f1']:.3f}",
    delta=f"{rf['f1'] - dt['f1']:+.3f} vs DT",
)

with st.expander("Metric definitions", expanded=False):
    st.markdown(
        """
        - **Accuracy** — overall correct classifications. It can be misleading when
          the classes are imbalanced.
        - **Precision (Buggy)** — of modules predicted Buggy, the proportion that
          really were Buggy.
        - **Recall (Buggy)** — of modules that really were Buggy, the proportion the
          model found. Missed defects are false negatives.
        - **F1 (Buggy)** — harmonic mean of Buggy precision and recall.
        - **ROC AUC** — probability that a random Buggy module is ranked above a
          random Non-Buggy module. 0.5 is chance.
        """
    )

section_header(
    "1. Metrics (Buggy = positive class)",
    "These values are copied directly from the saved evaluation artifact.",
)
rows = []
for name, metrics in results["models"].items():
    rows.append(
        {
            "Model": name.replace("_", " ").title(),
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1": metrics["f1"],
            "ROC AUC": metrics["roc_auc"],
        }
    )
metrics_table = pd.DataFrame(rows)
st.dataframe(metrics_table.round(4), width="stretch", hide_index=True)
st.caption(
    "Accuracy alone is misleading on an imbalanced dataset. Recall and F1 for "
    "the Buggy class are emphasised."
)

baseline = results.get("majority_baseline", {})
if baseline.get("included"):
    with st.container(border=True):
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Accuracy (misleading)", f"{baseline['accuracy']:.3f}")
        b2.metric("Buggy recall", f"{baseline['recall']:.3f}")
        b3.metric("Buggy F1", f"{baseline['f1']:.3f}")
        b4.metric("ROC AUC", f"{baseline['roc_auc']:.3f}")
        callout(
            "Trivial majority-class baseline",
            (
                f"Always predicting {baseline['predicted_class']} reaches high "
                f"accuracy ({baseline['accuracy']:.3f}) but finds zero Buggy "
                f"modules (recall {baseline['recall']:.3f}, F1 "
                f"{baseline['f1']:.3f}). Its ROC AUC ({baseline['roc_auc']:.3f}) "
                "reflects a constant score with no ranking information. This is a "
                "reality check for class imbalance, not a candidate model."
            ),
            tone="warning",
            icon="⚠️",
        )

section_header(
    "2. Confusion matrices",
    "Rows are actual classes; columns are predicted classes. Values are module counts.",
)
matrix_columns = st.columns(2)
for column, (name, metrics) in zip(matrix_columns, results["models"].items()):
    matrix = np.asarray(metrics["confusion_matrix"])
    with column:
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap=sns.light_palette(NAVY, as_cmap=True),
            xticklabels=[NEGATIVE_LABEL, POSITIVE_LABEL],
            yticklabels=[NEGATIVE_LABEL, POSITIVE_LABEL],
            cbar=False,
            linewidths=1,
            linecolor=WHITE,
            annot_kws={"fontsize": 14, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(name.replace("_", " ").title())
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.tick_params(colors=TEXT)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        tn, fp, fn, tp = matrix.ravel()
        st.caption(
            f"TN={tn} · FP={fp} · FN={fn} · TP={tp}. "
            f"False negatives (missed Buggy modules) = {fn}."
        )
        with st.expander(f"Classification report — {name.replace('_', ' ').title()}"):
            st.json(metrics["classification_report"])

section_header(
    "3. ROC curves",
    "The curve shows the trade-off between true-positive and false-positive rates across thresholds.",
)
roc_path = FIGURES_DIR / "roc_curve.png"
if roc_path.exists():
    st.image(str(roc_path), width="stretch")
    st.caption(
        "AUC values are computed from the same held-out test probabilities used "
        "for the metric table. The dashed diagonal is random chance."
    )
else:
    st.info(
        "The ROC curve artifact is not available yet. Re-run `python -m src.train` "
        "to regenerate the saved figures; no metric is affected."
    )

section_header(
    "4. Error analysis (real misclassifications)",
    "Examples are the most confident mistakes actually made by the Random Forest on the test set.",
)
summary = results["error_analysis_summary"]
ecol1, ecol2, ecol3 = st.columns(3)
ecol1.metric("Misclassified modules", f"{summary['total_misclassified_test_modules']:,}")
ecol2.metric("False negatives (missed Buggy)", f"{summary['false_negatives']:,}")
ecol3.metric("False positives", f"{summary['false_positives']:,}")
if ERROR_ANALYSIS_PATH.exists():
    errors = pd.read_csv(ERROR_ANALYSIS_PATH)
    st.dataframe(errors, width="stretch", hide_index=True)
    st.caption(
        f"Showing {summary['reported_examples']} of "
        f"{summary['total_misclassified_test_modules']} genuinely misclassified "
        "test modules (sorted by confidence)."
    )
else:
    st.info("The saved error-analysis CSV is not available in this checkout.")

error_groups = summary.get("error_groups", {})
if error_groups:
    st.markdown(
        "**Error groups by direction and confidence** (descriptive, not proven causes):"
    )
    st.dataframe(
        pd.DataFrame(
            [{"Error group": name, "Modules": count} for name, count in error_groups.items()]
        ),
        width="stretch",
        hide_index=True,
    )

capture = results.get("risk_capture_analysis", {})
if capture.get("groups"):
    section_header(
        "5. Risk-group capture vs random selection",
        "How many real Buggy modules fall into each predicted risk group, compared "
        "with selecting the same number of modules at random.",
    )
    capture_rows = []
    for group_name in ("High", "Medium", "High + Medium", "Low"):
        group = capture["groups"].get(group_name)
        if not group:
            continue
        capture_rows.append(
            {
                "Risk group": group_name,
                "Modules": group["modules"],
                "Buggy modules": group["buggy_modules"],
                "Buggy capture %": round(100 * group["capture_rate"], 1),
                "Random capture %": round(100 * group["random_capture_rate"], 1),
                "Random expected Buggy": group["random_expected_buggy"],
                "Lift vs random": group["lift_vs_random"],
            }
        )
    capture_table = pd.DataFrame(capture_rows)
    high_group = capture["groups"].get("High")
    medium_group = capture["groups"].get("Medium")
    combined_group = capture["groups"].get("High + Medium")

    with st.container(border=True):
        if high_group and combined_group:
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("High-risk capture", f"{100 * high_group['capture_rate']:.1f}%")
            h2.metric("High-risk lift", f"{high_group['lift_vs_random']:.2f}×")
            h3.metric(
                "High + Medium capture",
                f"{100 * combined_group['capture_rate']:.1f}%",
            )
            h4.metric(
                "High + Medium lift",
                f"{combined_group['lift_vs_random']:.2f}×",
            )

        chart_col, table_col = st.columns([1.15, 1])
        with chart_col:
            chart_frame = capture_table.set_index("Risk group")[
                ["Buggy capture %", "Random capture %"]
            ]
            fig, ax = plt.subplots(figsize=(7.2, 4.2))
            positions = np.arange(len(chart_frame))
            bar_width = 0.36
            model_bars = ax.bar(
                positions - bar_width / 2,
                chart_frame["Buggy capture %"],
                bar_width,
                color=NAVY,
                edgecolor=WHITE,
                label="Model-selected group",
            )
            random_bars = ax.bar(
                positions + bar_width / 2,
                chart_frame["Random capture %"],
                bar_width,
                color=TEAL,
                edgecolor=WHITE,
                label="Random selection of same size",
            )
            for bars in (model_bars, random_bars):
                for bar in bars:
                    height = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        height + 1.2,
                        f"{height:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color=TEXT,
                    )
            style_axes(ax)
            ax.set_xticks(positions)
            ax.set_xticklabels(chart_frame.index, color=TEXT)
            ax.set_ylabel("% of all Buggy modules captured")
            ax.set_title("Defect capture by predicted risk group")
            ax.set_ylim(0, min(100, float(chart_frame.to_numpy().max()) * 1.28))
            ax.legend(loc="upper left", frameon=False, fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with table_col:
            st.dataframe(
                capture_table[
                    [
                        "Risk group",
                        "Modules",
                        "Buggy modules",
                        "Buggy capture %",
                        "Random capture %",
                        "Lift vs random",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

        if high_group and medium_group and combined_group:
            callout(
                "What the capture analysis says",
                (
                    f"High risk contained {high_group['modules']} modules and "
                    f"captured {high_group['buggy_modules']} of "
                    f"{capture['test_buggy_modules']} Buggy modules "
                    f"({100 * high_group['capture_rate']:.1f}%), versus "
                    f"{100 * high_group['random_capture_rate']:.1f}% expected at "
                    f"random (lift {high_group['lift_vs_random']:.2f}×). Medium risk "
                    f"alone captured {100 * medium_group['capture_rate']:.1f}% "
                    f"versus {100 * medium_group['random_capture_rate']:.1f}% at "
                    f"random (lift {medium_group['lift_vs_random']:.2f}×), so it was "
                    "not better than random in this test set. High + Medium together "
                    f"captured {100 * combined_group['capture_rate']:.1f}% versus "
                    f"{100 * combined_group['random_capture_rate']:.1f}% at random "
                    f"(lift {combined_group['lift_vs_random']:.2f}×). The useful "
                    "prioritisation signal is concentrated in the High group, while "
                    "Medium remains an explicit manual-review band."
                ),
                tone="info",
                icon="🔍",
            )

        st.caption(
            f"{capture['test_buggy_modules']} of {capture['test_modules']} test "
            f"modules are Buggy (prevalence = {100 * capture['prevalence']:.1f}%). "
            "Capture = Buggy modules in the group ÷ all Buggy test modules. Random "
            "capture = group size ÷ test size, the share expected from choosing the "
            "same number of modules at random. Lift = group precision ÷ prevalence; "
            "1.0 means no better than random. "
            f"Thresholds were fixed before evaluation: Low < "
            f"{capture['thresholds']['medium_low']:.2f}, Medium "
            f"{capture['thresholds']['medium_low']:.2f}–"
            f"{capture['thresholds']['high_boundary']:.2f}, High > "
            f"{capture['thresholds']['high_boundary']:.2f}. This is descriptive "
            "validation only; no threshold was tuned on test labels."
        )

section_header("6. Honest interpretation")
rf = results["models"]["random_forest"]
dt = results["models"]["decision_tree"]
st.markdown(
    f"""
    - Random Forest Buggy **F1 = {rf['f1']:.3f}**, **Recall = {rf['recall']:.3f}**,
      **ROC AUC = {rf['roc_auc']:.3f}**.
    - Decision Tree Buggy **F1 = {dt['f1']:.3f}**, **Recall = {dt['recall']:.3f}**,
      **ROC AUC = {dt['roc_auc']:.3f}**.
    - The Random Forest improves on the baseline, but absolute performance is
      modest. False negatives: **{summary['false_negatives']}** missed Buggy modules;
      false positives: **{summary['false_positives']}**.
    - Likely reasons include severe class imbalance, overlapping metric
      distributions, noisy historical labels and a limited single-project dataset.
    - Results must **not** be tuned by editing these numbers. The final test set
      was used once, after model selection and threshold planning.
    """
)

with st.expander("Saved model comparison figure"):
    comparison_path = FIGURES_DIR / "model_comparison.png"
    if comparison_path.exists():
        st.image(str(comparison_path), width="stretch")
    else:
        st.caption("Model comparison figure is not available. Run training to regenerate it.")

with st.expander("Saved Random Forest feature-importance figure"):
    importance_path = FIGURES_DIR / "feature_importance.png"
    if importance_path.exists():
        st.image(str(importance_path), width="stretch")
        st.caption(
            "The full ranked table, readable descriptions and interpretation "
            "caveats are on the Feature Importance page. Importance is not causation."
        )
    else:
        st.caption("Feature-importance figure is not available. Run training to regenerate it.")
