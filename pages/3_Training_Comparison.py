"""Page 3 - Training details and model comparison (no retraining at startup)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.evaluate import EVALUATION_RESULTS_PATH  # noqa: E402
from src.utils import MODEL_METADATA_PATH, load_json  # noqa: E402

st.set_page_config(page_title="Training & Model Comparison", page_icon="🤖", layout="wide")
require_ready()
st.title("🤖 Training & Model Comparison")

if not MODEL_METADATA_PATH.exists() or not EVALUATION_RESULTS_PATH.exists():
    st.error(
        "Trained models or evaluation results are missing. Run the offline pipeline first:\n\n"
        "```bash\npython -m src.train\n```\n\n"
        "This page displays saved artifacts; it never retrains on startup."
    )
    st.stop()

metadata = load_json(MODEL_METADATA_PATH)
results = load_json(EVALUATION_RESULTS_PATH)

st.info(
    "**Protocol:** stratified 80/20 split (seed 42) · 5-fold Stratified CV on "
    "training data only · `class_weight=\"balanced\"` · final test set used once."
)

dataset = metadata.get("dataset", {})
c1, c2, c3, c4 = st.columns(4)
c1.metric("Train rows", dataset.get("train_rows", "—"))
c2.metric("Test rows", dataset.get("test_rows", "—"))
c3.metric("Features", dataset.get("n_features", "—"))
c4.metric("RF best CV F1", f"{metadata['random_forest']['best_cv_f1']:.4f}")

st.subheader("1. Cross-Validation Results (training data only)")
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
st.dataframe(pd.DataFrame(cv_rows).round(4), width="stretch", hide_index=True)

st.subheader("2. Random Forest Hyperparameter Tuning")
rf = metadata["random_forest"]
st.markdown(f"**Best parameters (selected by CV F1):** `{rf['best_parameters']}`")
st.markdown(
    """
    **Why these parameters?**

    - `class_weight="balanced"` - handles the ~15% Buggy class without resampling.
    - `n_estimators` (200/400) - enough trees to stabilise predicted probabilities.
    - `max_depth` (None/20) - optionally limits depth to reduce overfitting.
    - `min_samples_leaf` (1/3) - regularises tiny, noisy leaves.
    - `max_features` (`sqrt`/0.5) - decorrelates trees, a standard RF practice.
    """
)
with st.expander(f"All {rf['n_candidates']} CV candidates (sorted by F1)"):
    st.dataframe(pd.DataFrame(rf["all_candidates"]).round(4), width="stretch", hide_index=True)

st.subheader("3. Held-Out Test-Set Comparison")
comparison = pd.DataFrame(results["comparison"])
st.dataframe(comparison.round(4), width="stretch", hide_index=True)

st.subheader("4. Best Model")
best = results["best_model_by_buggy_f1"]
best_metrics = results["models"][best]
st.success(
    f"**Best by Buggy F1:** {best.replace('_', ' ').title()} "
    f"(Accuracy {best_metrics['accuracy']:.3f} · Precision {best_metrics['precision']:.3f} "
    f"· Recall {best_metrics['recall']:.3f} · F1 {best_metrics['f1']:.3f})."
)

st.subheader("5. Overfitting Analysis")
over = results.get("overfitting_analysis", {})
if over:
    st.dataframe(pd.DataFrame(over).T.round(4), width="stretch")
    st.caption(
        "A large positive gap (CV F1 well above test F1) suggests instability; "
        "a small gap suggests good generalisation."
    )

st.subheader("6. Targets vs Actual (Random Forest Buggy class)")
rf_metrics = results["models"]["random_forest"]
targets = pd.DataFrame(
    [
        {"Target": "F1 ≥ 0.40", "Actual": f"{rf_metrics['f1']:.3f}",
         "Met": "✅" if rf_metrics["f1"] >= 0.40 else "❌"},
        {"Target": "Recall ≥ 0.50", "Actual": f"{rf_metrics['recall']:.3f}",
         "Met": "✅" if rf_metrics["recall"] >= 0.50 else "❌"},
        {"Target": "RF F1 > DT F1", "Actual": f"{rf_metrics['f1']:.3f} vs {results['models']['decision_tree']['f1']:.3f}",
         "Met": "✅" if rf_metrics["f1"] > results["models"]["decision_tree"]["f1"] else "❌"},
    ]
)
st.dataframe(targets, width="stretch", hide_index=True)
st.caption("These were proposed targets, not guaranteed results. Values are untouched test-set measurements.")
