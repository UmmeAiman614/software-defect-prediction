"""Streamlit entry point - AI Software Defect Prediction & Risk Analysis System."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.app_setup import require_ready  # noqa: E402
from src.utils import (  # noqa: E402
    DEFAULT_RISK_THRESHOLDS,
    MODELS_DIR,
    RAW_DATASET_PATH,
    load_json,
)

st.set_page_config(
    page_title="AI Software Defect Prediction & Risk Analysis",
    page_icon="🐞",
    layout="wide",
    initial_sidebar_state="expanded",
)
require_ready()

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.6rem; }
        .big-title { font-size: 2.1rem; font-weight: 700; }
        .metric-card {
            background: #f4f7fb; border-radius: 10px; padding: 14px;
            border-left: 4px solid #2980b9;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_quick_stats() -> dict:
    """Read real dataset/model statistics from disk (never invent numbers)."""
    stats: dict = {}
    if RAW_DATASET_PATH.exists():
        raw = pd.read_csv(RAW_DATASET_PATH)
        stats["raw_rows"] = int(len(raw))
        stats["n_features"] = int(raw.shape[1] - 1)
        stats["buggy_raw"] = int(
            raw["defects"].astype(str).str.lower().isin(["true", "1"]).sum()
        )
    metadata_path = MODELS_DIR / "model_metadata.json"
    if metadata_path.exists():
        metadata = load_json(metadata_path)
        stats["dataset"] = metadata.get("dataset", {})
        stats["rf_cv_f1"] = metadata.get("random_forest", {}).get("best_cv_f1")
        stats["dt_cv_f1"] = (
            metadata.get("decision_tree", {})
            .get("cv", {})
            .get("test_f1", {})
            .get("mean")
        )
    return stats


def main() -> None:
    st.markdown(
        '<div class="big-title">🐞 AI Software Defect Prediction &amp; Risk Analysis System</div>',
        unsafe_allow_html=True,
    )
    st.caption("CS-451 Artificial Intelligence · Final Semester Project · IIUI")
    st.divider()

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.header("Project Objective")
        st.write(
            """
            This system predicts whether a software **module** is likely to be
            **Buggy** or **Non-Buggy** from historical software metrics (NASA KC1
            from the PROMISE repository). It estimates the probability of a defect,
            assigns a **Low / Medium / High** risk level, and recommends which
            modules should be tested first.

            **This is a historical defect-prediction tool based on software
            metrics. It is not a vulnerability scanner and does not scan source
            code.** Its estimates support - rather than replace - real testing.
            """
        )

        st.header("How the System Works")
        st.markdown(
            """
            1. **Collect** real NASA KC1 measurements (21 software metrics + label).
            2. **Clean & explore** the data; inspect imbalance, duplicates and outliers.
            3. **Train** a Decision Tree baseline and a tuned Random Forest using a
               stratified 80/20 split and 5-fold CV on training data only.
            4. **Evaluate** both models once on the untouched test set.
            5. **Analyse risk** from predicted Buggy probability and prioritise testing.
            """
        )

        st.header("Model Information")
        info = pd.DataFrame(
            [
                {
                    "Model": "Decision Tree",
                    "Role": "Baseline",
                    "Class imbalance": 'class_weight="balanced"',
                    "Tuning": "Fixed parameters",
                },
                {
                    "Model": "Random Forest",
                    "Role": "Improved / final",
                    "Class imbalance": 'class_weight="balanced"',
                    "Tuning": "5-fold stratified GridSearchCV (F1)",
                },
            ]
        )
        st.dataframe(info, width="stretch", hide_index=True)
        st.caption(
            "Fixed random seed = 42. Final test set is never used for tuning or "
            "risk-threshold selection."
        )

    with right:
        st.header("Quick Statistics (real data)")
        stats = _load_quick_stats()
        if not stats:
            st.warning(
                "Dataset or model metadata not found yet. Run "
                "`python -m src.train` to generate artifacts."
            )
        else:
            dataset_info = stats.get("dataset", {})
            col1, col2 = st.columns(2)
            col1.metric("Raw rows", stats.get("raw_rows", dataset_info.get("rows_raw", "—")))
            col2.metric("Features", stats.get("n_features", dataset_info.get("n_features", "—")))
            col1.metric("Buggy (raw)", stats.get("buggy_raw", "—"))
            col2.metric("Clean rows", dataset_info.get("rows_cleaned", "—"))
            col1.metric("DT CV F1", f"{stats['dt_cv_f1']:.3f}" if stats.get("dt_cv_f1") else "—")
            col2.metric("RF CV F1", f"{stats['rf_cv_f1']:.3f}" if stats.get("rf_cv_f1") else "—")
            counts = dataset_info.get("class_counts", {})
            if counts:
                st.caption(
                    f"Clean classes: {counts.get('Buggy', 0)} Buggy · "
                    f"{counts.get('Non-Buggy', 0)} Non-Buggy"
                )

        st.header("Risk Thresholds")
        st.write(
            f"- **Low:** probability < {DEFAULT_RISK_THRESHOLDS['medium_low']:.2f}\n"
            f"- **Medium:** {DEFAULT_RISK_THRESHOLDS['medium_low']:.2f} – "
            f"{DEFAULT_RISK_THRESHOLDS['high_boundary']:.2f} "
            "(model unsure – manual review recommended)\n"
            f"- **High:** probability > {DEFAULT_RISK_THRESHOLDS['high_boundary']:.2f}"
        )
        st.info(
            "Risk scores are model estimates, not guarantees. Adjust thresholds "
            "on the Risk Analysis page if you have validation data."
        )

    st.divider()
    st.subheader("Navigate")
    st.markdown(
        """
        Use the **sidebar** to open the eight analysis pages:

        | Page | Purpose |
        |---|---|
        | Dataset Upload | Upload and validate a new CSV |
        | Dataset Analysis | Preview, statistics and charts |
        | Training & Model Comparison | CV results and model comparison |
        | Bug Prediction | Single or batch predictions |
        | Risk Analysis | Risk distribution and explanations |
        | Evaluation | Metrics, confusion matrices, errors |
        | Feature Importance | Influential metrics |
        | Testing Priority | Ranked testing queue + CSV export |
        """
    )


if __name__ == "__main__":
    main()
