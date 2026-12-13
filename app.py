"""Streamlit entry point - AI Software Defect Prediction & Risk Analysis System."""

from __future__ import annotations

import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.app_setup import require_ready  # noqa: E402
from src.ui import (  # noqa: E402
    apply_theme,
    hero,
    nav_link,
    render_sidebar,
    section_header,
    workflow_step,
)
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


def _task_card(icon: str, title: str, body: str, page: str, label: str) -> None:
    """Render one large, simple action card with a link to another page."""
    with st.container(border=True):
        st.markdown(f"#### {icon} {title}")
        st.markdown(f'<div class="ui-soft-note">{body}</div>', unsafe_allow_html=True)
        nav_link(page, label=label, icon="➡️")


def main() -> None:
    stats = _load_quick_stats()
    dataset = stats.get("dataset", {})
    results = stats.get("results", {})
    class_counts = dataset.get("class_counts", {})
    evaluation_models = results.get("models", {})

    hero(
        "Software Defect Prediction",
        "Check whether a software module is likely to contain bugs, see its risk "
        "level, and decide which modules to test first. Start with one of the "
        "three cards below.",
        eyebrow="CS-451 Artificial Intelligence · Final Semester Project · IIUI",
        badges=[
            "NASA KC1 data",
            "Random Forest final model",
            "Simple 3-step workflow",
        ],
    )

    section_header(
        "Start here",
        "Pick the task that matches what you want to do. Each card opens the right page.",
    )
    task_columns = st.columns(3)
    with task_columns[0]:
        _task_card(
            "🔮",
            "Predict bugs",
            "Upload a CSV of software metrics and get a Buggy / Non-Buggy "
            "prediction for every module.",
            "pages/4_Bug_Prediction.py",
            "Open Bug Prediction",
        )
    with task_columns[1]:
        _task_card(
            "⚠️",
            "See risk levels",
            "Group modules into Low, Medium and High risk so testers know what "
            "needs attention first.",
            "pages/5_Risk_Analysis.py",
            "Open Risk Analysis",
        )
    with task_columns[2]:
        _task_card(
            "📖",
            "New here?",
            "A short step-by-step guide explains every page, the file format "
            "and common fixes.",
            "pages/9_User_Guide.py",
            "Open the User Guide",
        )

    section_header(
        "Project at a glance",
        "Every number below is read from the verified dataset or saved model files.",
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

    section_header(
        "How it works",
        "The model estimates risk from historical software metrics. It does not scan source code.",
    )
    steps = [
        ("Upload", "Choose a CSV with the 21 metric columns."),
        ("Predict", "The saved Random Forest scores every module."),
        ("Understand", "Read the probability, risk level and reason."),
        ("Prioritise", "Download a testing list sorted by risk."),
    ]
    step_columns = st.columns(4)
    for index, (column, (title, body)) in enumerate(zip(step_columns, steps), start=1):
        with column:
            workflow_step(index, title, body)

    with st.expander("Project details (for the report and viva)", expanded=False):
        st.markdown(
            "#### Project objective\n\n"
            "This system predicts whether a software **module** is likely to be "
            "**Buggy** or **Non-Buggy** from historical software metrics, estimates "
            "the probability of a defect, assigns a **Low / Medium / High** risk "
            "level, and recommends which modules should be tested first.\n\n"
            "**It is not a vulnerability scanner and does not scan source code.** "
            "Its estimates support — rather than replace — real testing, code review "
            "and quality assurance."
        )

        st.markdown("#### Dataset information")
        cleaning = stats.get("cleaning", {})
        dataset_table = pd.DataFrame(
            [
                {"Item": "Source", "Value": "NASA KC1 via the PROMISE repository"},
                {"Item": "Target column", "Value": "defects (true → Buggy, false → Non-Buggy)"},
                {"Item": "Raw rows", "Value": _fmt_int(stats.get("raw_rows"))},
                {"Item": "Raw columns", "Value": (
                    f"{_fmt_int(stats.get('raw_columns'))} (21 metrics + target)"
                    if stats.get("raw_rows")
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
            "the downloaded file is SHA-256 verified before use."
        )

        st.markdown("#### Model summary")
        rf = evaluation_models.get("random_forest", {})
        dt = evaluation_models.get("decision_tree", {})
        model_table = pd.DataFrame(
            [
                {
                    "Model": "Decision Tree",
                    "Role": "Baseline",
                    "Tuning": "Fixed parameters",
                    "CV F1": _fmt_metric(stats.get("dt_cv_f1")),
                    "Test F1": _fmt_metric(dt.get("f1")),
                    "Test recall": _fmt_metric(dt.get("recall")),
                    "ROC AUC": _fmt_metric(dt.get("roc_auc")),
                },
                {
                    "Model": "Random Forest",
                    "Role": "Improved / final",
                    "Tuning": "5-fold GridSearchCV (F1)",
                    "CV F1": _fmt_metric(stats.get("rf_cv_f1")),
                    "Test F1": _fmt_metric(rf.get("f1")),
                    "Test recall": _fmt_metric(rf.get("recall")),
                    "ROC AUC": _fmt_metric(rf.get("roc_auc")),
                },
            ]
        )
        st.dataframe(model_table, width="stretch", hide_index=True)
        st.caption(
            "Fixed random seed = 42. The held-out test set was used once, after "
            "model selection and threshold planning."
        )

        st.markdown("#### Risk thresholds")
        st.markdown(
            f"- **Low risk:** probability < {DEFAULT_RISK_THRESHOLDS['medium_low']:.2f}\n"
            f"- **Medium risk:** {DEFAULT_RISK_THRESHOLDS['medium_low']:.2f} – "
            f"{DEFAULT_RISK_THRESHOLDS['high_boundary']:.2f} — *model unsure; review manually*\n"
            f"- **High risk:** probability > {DEFAULT_RISK_THRESHOLDS['high_boundary']:.2f}"
        )

        st.markdown("#### What each page is for")
        page_table = pd.DataFrame(
            [
                {"Page": "Home", "Purpose": "Start here: pick a task and see key project numbers"},
                {"Page": "Dataset Upload", "Purpose": "Upload and check a metrics CSV"},
                {"Page": "Dataset Analysis", "Purpose": "Inspect rows, missing values and charts"},
                {"Page": "Training & Model Comparison", "Purpose": "See how the two models were trained"},
                {"Page": "Bug Prediction", "Purpose": "Predict one module or a whole file"},
                {"Page": "Risk Analysis", "Purpose": "Sort modules into Low / Medium / High risk"},
                {"Page": "Evaluation", "Purpose": "See real test results and mistakes"},
                {"Page": "Feature Importance", "Purpose": "See which metrics the model used most"},
                {"Page": "Testing Priority", "Purpose": "Download a ranked testing queue"},
                {"Page": "User Guide", "Purpose": "Step-by-step instructions and troubleshooting"},
            ]
        )
        st.dataframe(page_table, width="stretch", hide_index=True)
        st.caption(
            "All pages reuse the same verified dataset and saved model pipelines. "
            "No page retrains the models on startup."
        )


if __name__ == "__main__":
    main()
