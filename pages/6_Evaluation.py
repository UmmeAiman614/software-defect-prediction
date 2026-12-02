"""Page 6 - Actual evaluation metrics, confusion matrices and error analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.utils import EVALUATION_RESULTS_PATH, ERROR_ANALYSIS_PATH, FIGURES_DIR, load_json  # noqa: E402

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")
require_ready()
st.title("📈 Model Evaluation")

if not EVALUATION_RESULTS_PATH.exists():
    st.error("Evaluation results missing. Run `python -m src.train` first.")
    st.stop()

results = load_json(EVALUATION_RESULTS_PATH)

st.info(results["evaluation_protocol"])
st.metric("Held-out test modules", results["test_set_rows"])

st.subheader("1. Metrics (Buggy = positive class)")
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
st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)

st.caption(
    "Accuracy alone is misleading on an imbalanced dataset. Recall and F1 for "
    "the Buggy class are emphasised."
)

st.subheader("2. Confusion Matrices")
for name in results["models"]:
    image = FIGURES_DIR / f"confusion_matrix_{name}.png"
    if image.exists():
        st.image(str(image), caption=name.replace("_", " ").title(), width="stretch")
    with st.expander(f"Classification report - {name.replace('_', ' ').title()}"):
        report = results["models"][name]["classification_report"]
        st.json(report)

st.subheader("3. Random Forest Feature Importance")
image = FIGURES_DIR / "feature_importance.png"
if image.exists():
    st.image(str(image), width="stretch")
st.caption(
    "Impurity-based importance does **not** establish causation; correlated "
    "metrics can split importance between features."
)

st.subheader("4. Error Analysis (real misclassifications)")
summary = results["error_analysis_summary"]
st.json(summary)
if ERROR_ANALYSIS_PATH.exists():
    errors = pd.read_csv(ERROR_ANALYSIS_PATH)
    st.dataframe(errors, width="stretch")
    st.caption(
        f"Showing {summary['reported_examples']} of "
        f"{summary['total_misclassified_test_modules']} genuinely misclassified "
        "test modules (sorted by confidence)."
    )

st.subheader("5. Honest Interpretation")
rf = results["models"]["random_forest"]
dt = results["models"]["decision_tree"]
st.markdown(
    f"""
    - Random Forest Buggy **F1 = {rf['f1']:.3f}**, **Recall = {rf['recall']:.3f}**;
      Decision Tree F1 = {dt['f1']:.3f}, Recall = {dt['recall']:.3f}.
    - False negatives (missed buggy modules): **{summary['false_negatives']}**;
      false positives: **{summary['false_positives']}**.
    - Possible reasons if targets are not met: severe class imbalance (~15% Buggy),
      overlapping metric distributions, noisy historical labels, and a limited
      single-project dataset.
    - Results must **not** be tuned by editing these numbers.
    """
)
