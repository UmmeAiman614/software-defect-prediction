"""Page 3 - Training details and model comparison (no retraining at startup)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.evaluate import EVALUATION_RESULTS_PATH  # noqa: E402
from src.theme import ACCENT, BEIGE, BROWN, NAVY, TEAL, WHITE  # noqa: E402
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
from src.utils import MODEL_METADATA_PATH, load_json  # noqa: E402

st.set_page_config(page_title="Training & Model Comparison", page_icon="🤖", layout="wide")
apply_theme()
apply_chart_style()
require_ready()
render_sidebar()

page_header(
    "Training & Model Comparison",
    "See how the two models were trained, tuned and compared. All results are loaded from saved files.",
    icon="🤖",
)

page_guide(
    "This page is for understanding how the model was built. It does not train "
    "anything while you use the app, so it is safe to browse.",
    [
        "Check the run-at-a-glance numbers",
        "Compare the Decision Tree with the Random Forest",
        "Read the honest interpretation at the bottom",
    ],
)

if not MODEL_METADATA_PATH.exists() or not EVALUATION_RESULTS_PATH.exists():
    st.error(
        "Trained models or evaluation results are missing. Run the offline pipeline first:\n\n"
        "```bash\npython -m src.train\n```\n\n"
        "This page displays saved artifacts; it never retrains on startup."
    )
    st.stop()

metadata = load_json(MODEL_METADATA_PATH)
results = load_json(EVALUATION_RESULTS_PATH)
dataset = metadata.get("dataset", {})
rf = metadata["random_forest"]
rf_test = results["models"]["random_forest"]
dt_test = results["models"]["decision_tree"]

st.info(
    "**Protocol:** stratified 80/20 split (seed 42) · 5-fold Stratified CV on "
    "training data only · `class_weight=\"balanced\"` · final test set used once."
)

section_header(
    "Run at a glance",
    "Train/test sizes and the actual Random Forest test performance.",
)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Train rows", f"{int(dataset.get('train_rows', 0)):,}")
c2.metric("Test rows", f"{int(dataset.get('test_rows', 0)):,}")
c3.metric("Features", f"{int(dataset.get('n_features', 0)):,}")
c4.metric(
    "RF test F1",
    f"{rf_test['f1']:.3f}",
    delta=f"{rf_test['f1'] - dt_test['f1']:+.3f} vs DT",
)

with st.expander("Metric definitions — how to read this page", expanded=False):
    st.markdown(
        """
        - **Accuracy** — share of all modules classified correctly. It can look high
          even when the minority Buggy class is missed, so it is not the main metric.
        - **Precision (Buggy)** — of modules predicted Buggy, how many really were Buggy.
        - **Recall (Buggy)** — of modules that really were Buggy, how many were found.
        - **F1 (Buggy)** — harmonic mean of Buggy precision and recall; the primary
          selection metric because the project cares about finding defects.
        - **ROC AUC** — ranking quality across all probability thresholds. 0.5 is
          chance; 1.0 is perfect ranking.
        - **CV mean** — average across the five stratified training folds. The final
          test set is never used to choose hyperparameters or risk thresholds.
        """
    )

section_header(
    "Cross-validation results",
    "5-fold stratified CV on the training data only. These are not test-set scores.",
)
cv_rows = []
for name in ("decision_tree", "random_forest"):
    cv = metadata[name]["cv"]
    cv_rows.append(
        {
            "Model": name.replace("_", " ").title(),
            "CV Accuracy": cv["test_accuracy"]["mean"],
            "CV Precision": cv["test_precision"]["mean"],
            "CV Recall": cv["test_recall"]["mean"],
            "CV F1": cv["test_f1"]["mean"],
            "CV AUC": cv["test_roc_auc"]["mean"],
            "CV F1 std": cv["test_f1"]["std"],
        }
    )
cv_table = pd.DataFrame(cv_rows)
st.dataframe(cv_table.round(4), width="stretch", hide_index=True)
st.caption(
    "A lower CV F1 for Random Forest would indicate instability; here the saved "
    "metadata is displayed exactly as produced by the training pipeline."
)

section_header(
    "Random Forest hyperparameter tuning",
    "The best parameters were selected by 5-fold CV F1 on training data.",
)
parameter_table = pd.DataFrame([rf["best_parameters"]])
parameter_table.insert(0, "Model", "Random Forest")
st.dataframe(parameter_table, width="stretch", hide_index=True)
st.markdown(
    """
    **Why these parameters?**

    - `class_weight="balanced"` — handles the minority Buggy class without resampling.
    - `n_estimators` (200/400) — enough trees to stabilise predicted probabilities.
    - `max_depth` (None/20) — optionally limits depth to reduce overfitting.
    - `min_samples_leaf` (1/3) — regularises tiny, noisy leaves.
    - `max_features` (`sqrt`/0.5) — decorrelates trees, a standard Random Forest practice.
    """
)
with st.expander(f"All {rf['n_candidates']} CV candidates (sorted by F1)"):
    candidate_table = pd.DataFrame(rf["all_candidates"])
    if "parameters" in candidate_table.columns:
        parameter_columns = candidate_table["parameters"].apply(pd.Series)
        for column in parameter_columns.columns:
            parameter_columns[column] = parameter_columns[column].astype(str)
        candidate_table = pd.concat(
            [parameter_columns, candidate_table.drop(columns=["parameters"])],
            axis=1,
        )
    st.dataframe(candidate_table.round(4), width="stretch", hide_index=True)

section_header(
    "Held-out test-set comparison",
    "These are the actual one-shot test results for both models. No result was edited or re-tuned.",
)
comparison = pd.DataFrame(results["comparison"]).rename(
    columns={
        "model": "Model",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "roc_auc": "ROC AUC",
    }
)
comparison["Model"] = comparison["Model"].str.replace("_", " ").str.title()
st.dataframe(comparison.round(4), width="stretch", hide_index=True)

chart_frame = comparison.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
]
fig, ax = plt.subplots(figsize=(9, 4.4))
chart_frame.plot(
    kind="bar",
    ax=ax,
    color=[NAVY, ACCENT, BEIGE, TEAL, BROWN],
    width=0.78,
    edgecolor=WHITE,
)
style_axes(ax)
ax.set_title("Model comparison — held-out test set")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.set_xticklabels(chart_frame.index, rotation=0)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, fontsize=8, frameon=False)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

baseline = results.get("majority_baseline", {})
if baseline.get("included"):
    section_header(
        "Trivial baseline: always predict Non-Buggy",
        "A sanity check showing why accuracy alone is not enough on this imbalanced dataset.",
    )
    with st.container(border=True):
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Accuracy (misleading)", f"{baseline['accuracy']:.3f}")
        b2.metric("Buggy recall", f"{baseline['recall']:.3f}")
        b3.metric("Buggy F1", f"{baseline['f1']:.3f}")
        b4.metric("ROC AUC", f"{baseline['roc_auc']:.3f}")

        baseline_table = pd.DataFrame(
            [
                {
                    "Model": "Majority Class (trivial)",
                    "Accuracy": baseline["accuracy"],
                    "Precision": baseline["precision"],
                    "Recall": baseline["recall"],
                    "F1": baseline["f1"],
                    "ROC AUC": baseline["roc_auc"],
                }
            ]
        )
        st.dataframe(baseline_table.round(4), width="stretch", hide_index=True)
        callout(
            "Accuracy is not enough here",
            (
                f"This reference always predicts {baseline['predicted_class']}, "
                f"so it reaches accuracy {baseline['accuracy']:.3f} but finds "
                f"zero Buggy modules (recall {baseline['recall']:.3f}). "
                "It has no learned hyperparameters, which is why it has no CV "
                "result. It is shown only to expose the class-imbalance trap and "
                "was never a candidate final model."
            ),
            tone="warning",
            icon="⚠️",
        )

section_header("Best model", "Selected by Buggy-class F1 on the held-out test set.")
best = results["best_model_by_buggy_f1"]
best_metrics = results["models"][best]
st.success(
    f"**Best by Buggy F1:** {best.replace('_', ' ').title()} "
    f"(Accuracy {best_metrics['accuracy']:.3f} · Precision {best_metrics['precision']:.3f} "
    f"· Recall {best_metrics['recall']:.3f} · F1 {best_metrics['f1']:.3f} "
    f"· ROC AUC {best_metrics['roc_auc']:.3f})."
)

section_header(
    "Overfitting analysis",
    "Compare CV F1 with held-out test F1. A large positive gap would suggest instability.",
)
over = results.get("overfitting_analysis", {})
if over:
    over_table = pd.DataFrame(over).T.rename(
        columns={
            "cv_f1_mean": "CV F1 mean",
            "test_f1": "Test F1",
            "difference_test_minus_cv": "Test − CV",
        }
    )
    st.dataframe(over_table.round(4), width="stretch")
    st.caption(
        "A modest negative gap is expected because the test set is unseen. "
        "The values are unchanged from the saved evaluation results."
    )
else:
    st.info("Overfitting analysis is not available in the saved evaluation results.")

section_header(
    "Proposed targets vs actual results",
    "These were proposed targets, not guaranteed outcomes. Values are untouched test measurements.",
)
targets = pd.DataFrame(
    [
        {
            "Target": "RF F1 ≥ 0.40",
            "Actual": f"{rf_test['f1']:.3f}",
            "Met": "✅" if rf_test["f1"] >= 0.40 else "❌",
        },
        {
            "Target": "RF Recall ≥ 0.50",
            "Actual": f"{rf_test['recall']:.3f}",
            "Met": "✅" if rf_test["recall"] >= 0.50 else "❌",
        },
        {
            "Target": "RF F1 > DT F1",
            "Actual": f"{rf_test['f1']:.3f} vs {dt_test['f1']:.3f}",
            "Met": "✅" if rf_test["f1"] > dt_test["f1"] else "❌",
        },
    ]
)
st.dataframe(targets, width="stretch", hide_index=True)
st.caption(
    "The Random Forest improves on the baseline but still has modest absolute "
    "performance. Class overlap, label noise and a single-project dataset are "
    "documented limitations — not reasons to edit the results."
)
