"""Streamlit entry point - AI Software Defect Prediction & Risk Analysis System."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.app_setup import require_ready  # noqa: E402
from src.ui import apply_theme, hero, render_sidebar, section_header, workflow_step  # noqa: E402
from src.utils import (  # noqa: E402
    DEFAULT_RISK_THRESHOLDS,
    EVALUATION_DIR,
    EVALUATION_RESULTS_PATH,
    MODELS_DIR,
    RAW_DATASET_PATH,
    TARGET_COLUMN,
    load_json,
)

st.set_page_config(
    page_title="AI Software Defect Prediction & Risk Analysis",
    page_icon="🐞",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
require_ready()
render_sidebar()


def _load_quick_stats() -> dict:
    """Read real dataset/model statistics from disk (never invent numbers)."""
    stats: dict = {}
    if RAW_DATASET_PATH.exists():
        raw = pd.read_csv(RAW_DATASET_PATH)
        stats["raw_rows"] = int(len(raw))
        stats["raw_columns"] = int(raw.shape[1])
        stats["n_features"] = int(raw.shape[1] - 1)
        if TARGET_COLUMN in raw.columns:
            target = raw[TARGET_COLUMN].astype(str).str.strip().str.lower()
            stats["buggy_raw"] = int(target.isin(["true", "1", "yes", "y"]).sum())
            stats["non_buggy_raw"] = int(target.isin(["false", "0", "no", "n"]).sum())

    metadata_path = MODELS_DIR / "model_metadata.json"
    if metadata_path.exists():
        metadata = load_json(metadata_path)
        stats["metadata"] = metadata
        stats["dataset"] = metadata.get("dataset", {})
        stats["rf_cv_f1"] = metadata.get("random_forest", {}).get("best_cv_f1")
        stats["dt_cv_f1"] = (
            metadata.get("decision_tree", {})
            .get("cv", {})
            .get("test_f1", {})
            .get("mean")
        )

    cleaning_path = EVALUATION_DIR / "cleaning_report.json"
    if cleaning_path.exists():
        stats["cleaning"] = load_json(cleaning_path)

    if EVALUATION_RESULTS_PATH.exists():
        stats["results"] = load_json(EVALUATION_RESULTS_PATH)

    return stats


def _fmt_int(value) -> str:
    """Format an integer-like value, or return an em dash when unavailable."""
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"


def _fmt_metric(value, digits: int = 3) -> str:
    """Format a real metric value, or return an em dash when unavailable."""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def main() -> None:
    stats = _load_quick_stats()
    dataset = stats.get("dataset", {})
    results = stats.get("results", {})
    class_counts = dataset.get("class_counts", {})
    evaluation_models = results.get("models", {})

    hero(
        "AI Software Defect Prediction & Risk Analysis",
        "A reproducible decision-support system that predicts whether a software "
        "module is likely to be Buggy or Non-Buggy from 21 NASA KC1 software "
        "metrics, explains the risk, and helps prioritise testing effort.",
        eyebrow="CS-451 Artificial Intelligence · Final Semester Project · IIUI",
        badges=[
            "NASA KC1 / PROMISE",
            "21 software metrics",
            "Decision Tree baseline",
            "Random Forest final",
            "9 Streamlit pages",
        ],
    )

    section_header(
        "Project snapshot",
        "Every value below is read from the verified dataset or saved model artifacts — nothing is hardcoded.",
    )
    if not stats.get("dataset"):
        st.warning(
            "Dataset or model metadata is not available yet. Run `python -m src.train` "
            "to generate the real artifacts."
        )
    else:
        row1 = st.columns(4)
        row1[0].metric("Raw modules", _fmt_int(stats.get("raw_rows")))
        row1[1].metric("Clean modules", _fmt_int(dataset.get("rows_cleaned")))
        row1[2].metric("Software metrics", _fmt_int(stats.get("n_features")))
        row1[3].metric("Held-out test modules", _fmt_int(dataset.get("test_rows")))

        row2 = st.columns(4)
        row2[0].metric("Buggy modules (clean)", _fmt_int(class_counts.get("Buggy")))
        row2[1].metric("Non-Buggy modules (clean)", _fmt_int(class_counts.get("Non-Buggy")))
        row2[2].metric("RF best CV F1", _fmt_metric(stats.get("rf_cv_f1")))
        rf_metrics = evaluation_models.get("random_forest", {})
        row2[3].metric("RF held-out F1", _fmt_metric(rf_metrics.get("f1")))
        st.caption(
            "The raw dataset is preserved unchanged. Exact duplicate rows are removed "
            "only in memory during preprocessing, as documented in `data/README.md`."
        )

    left, right = st.columns([1.55, 1], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Project objective")
            st.markdown(
                "This system predicts whether a software **module** is likely to be "
                "**Buggy** or **Non-Buggy** from historical software metrics, estimates "
                "the probability of a defect, assigns a **Low / Medium / High** risk "
                "level, and recommends which modules should be tested first.\n\n"
                "**It is not a vulnerability scanner and does not scan source code.** "
                "Its estimates support — rather than replace — real testing, code review "
                "and quality assurance."
            )

        section_header("How the system works")
        steps = [
            ("Collect", "Load the verified NASA KC1 CSV and confirm its SHA-256."),
            ("Clean & explore", "Inspect duplicates, missing values, imbalance and outliers."),
            ("Train", "Fit a Decision Tree baseline and a tuned Random Forest with 5-fold CV."),
            ("Evaluate once", "Measure both models on the untouched stratified 20% test set."),
            ("Prioritise", "Convert Buggy probabilities into risk levels and a testing queue."),
        ]
        step_columns = st.columns(5)
        for index, (column, (title, body)) in enumerate(zip(step_columns, steps), start=1):
            with column:
                workflow_step(index, title, body)

    with right:
        with st.container(border=True):
            st.markdown("#### What this app is")
            st.markdown(
                "✅ A historical defect-prediction and testing-priority tool\n\n"
                "✅ A transparent comparison of two real models\n\n"
                "✅ A reproducible pipeline with verified data\n\n"
                "#### What it is not\n\n"
                "❌ A guarantee that a module is bug-free\n\n"
                "❌ A source-code vulnerability scanner\n\n"
                "❌ Proof that any metric causes defects"
            )

        with st.container(border=True):
            st.markdown("#### Risk thresholds")
            st.markdown(
                f"- **Low risk:** probability < {DEFAULT_RISK_THRESHOLDS['medium_low']:.2f}\n"
                f"- **Medium risk:** {DEFAULT_RISK_THRESHOLDS['medium_low']:.2f} – "
                f"{DEFAULT_RISK_THRESHOLDS['high_boundary']:.2f} — "
                "*Model unsure – manual review recommended.*\n"
                f"- **High risk:** probability > {DEFAULT_RISK_THRESHOLDS['high_boundary']:.2f}"
            )
            st.caption(
                "Thresholds are configurable on the Risk Analysis and Testing Priority "
                "pages. Any tuning must use validation/CV data — never the final test set."
            )

    section_header(
        "Dataset information",
        "The primary dataset is the NASA KC1 CSV from the PROMISE repository.",
    )
    raw_rows = stats.get("raw_rows")
    cleaning = stats.get("cleaning", {})
    dataset_table = pd.DataFrame(
        [
            {"Item": "Source", "Value": "NASA KC1 via the PROMISE repository"},
            {"Item": "Target column", "Value": "defects (true → Buggy, false → Non-Buggy)"},
            {"Item": "Raw rows", "Value": _fmt_int(raw_rows)},
            {"Item": "Raw columns", "Value": (
                f"{_fmt_int(stats.get('raw_columns'))} (21 metrics + target)"
                if raw_rows
                else "—"
            )},
            {"Item": "Raw Buggy rows", "Value": _fmt_int(stats.get("buggy_raw"))},
            {"Item": "Exact duplicates removed", "Value": _fmt_int(cleaning.get("dropped_duplicate_rows"))},
            {"Item": "Clean rows used for modelling", "Value": _fmt_int(dataset.get("rows_cleaned"))},
            {"Item": "Clean class balance", "Value": (
                f"{_fmt_int(class_counts.get('Buggy'))} Buggy · "
                f"{_fmt_int(class_counts.get('Non-Buggy'))} Non-Buggy"
            )},
            {"Item": "Train / test split", "Value": (
                f"{_fmt_int(dataset.get('train_rows'))} / {_fmt_int(dataset.get('test_rows'))}"
            )},
        ]
    )
    st.dataframe(dataset_table, width="stretch", hide_index=True)
    st.caption(
        "Source: https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository — "
        "the downloaded file is SHA-256 verified before use. The clean dataset is "
        "not a different source; it is the same CSV after documented in-memory cleaning."
    )

    section_header(
        "Model summary",
        "The Random Forest is the final model; the Decision Tree is the baseline. "
        "Metrics below are actual held-out test-set results.",
    )
    rf = evaluation_models.get("random_forest", {})
    dt = evaluation_models.get("decision_tree", {})
    model_table = pd.DataFrame(
        [
            {
                "Model": "Decision Tree",
                "Role": "Baseline",
                "Imbalance handling": 'class_weight="balanced"',
                "Tuning": "Fixed parameters",
                "CV F1": _fmt_metric(stats.get("dt_cv_f1")),
                "Test F1": _fmt_metric(dt.get("f1")),
                "Test recall": _fmt_metric(dt.get("recall")),
                "ROC AUC": _fmt_metric(dt.get("roc_auc")),
            },
            {
                "Model": "Random Forest",
                "Role": "Improved / final",
                "Imbalance handling": 'class_weight="balanced"',
                "Tuning": "5-fold stratified GridSearchCV (F1)",
                "CV F1": _fmt_metric(stats.get("rf_cv_f1")),
                "Test F1": _fmt_metric(rf.get("f1")),
                "Test recall": _fmt_metric(rf.get("recall")),
                "ROC AUC": _fmt_metric(rf.get("roc_auc")),
            },
        ]
    )
    st.dataframe(model_table, width="stretch", hide_index=True)
    st.caption(
        "Fixed random seed = 42. Hyperparameters and risk thresholds are selected "
        "without using the final held-out test set. Results are reported honestly, "
        "including modest performance caused by class overlap and label noise."
    )

    section_header("Explore the nine pages")
    page_table = pd.DataFrame(
        [
            {"Page": "Home", "Purpose": "Project overview, dataset facts, workflow and key statistics"},
            {"Page": "Dataset Upload", "Purpose": "Upload and validate a metrics CSV; download a sample"},
            {"Page": "Dataset Analysis", "Purpose": "Preview, missing values, duplicates, charts and outliers"},
            {"Page": "Training & Model Comparison", "Purpose": "CV results, tuning details and model comparison"},
            {"Page": "Bug Prediction", "Purpose": "Single-module or batch predictions with explanations"},
            {"Page": "Risk Analysis", "Purpose": "Risk distribution and sorted High / Medium / Low groups"},
            {"Page": "Evaluation", "Purpose": "Test metrics, confusion matrices, ROC curve and errors"},
            {"Page": "Feature Importance", "Purpose": "Readable importance rankings and interpretation caveats"},
            {"Page": "Testing Priority", "Purpose": "Ranked testing queue with CSV exports"},
        ]
    )
    st.dataframe(page_table, width="stretch", hide_index=True)
    st.caption(
        "Use the sidebar to open any page. All pages use the same verified dataset "
        "and saved model pipelines; no page retrains the models on startup."
    )


if __name__ == "__main__":
    main()
