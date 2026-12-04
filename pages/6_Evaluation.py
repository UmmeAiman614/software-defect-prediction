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
from src.theme import ACCENT, NAVY, TEXT, WHITE  # noqa: E402
from src.ui import (  # noqa: E402
    apply_chart_style,
    apply_theme,
    page_header,
    render_sidebar,
    section_header,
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
    "Review the actual one-shot test-set results: metric table, confusion matrices, "
    "ROC curves, classification reports and genuine misclassification examples. "
    "No number on this page is fabricated or edited for presentation.",
    icon="📈",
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

section_header("5. Honest interpretation")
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
