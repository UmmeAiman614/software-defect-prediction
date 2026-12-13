"""Page 9 - Plain-language user guide and troubleshooting."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.csv_utils import sample_prediction_csv_bytes  # noqa: E402
from src.prediction import load_feature_names  # noqa: E402
from src.ui import (  # noqa: E402
    apply_theme,
    callout,
    nav_link,
    page_guide,
    page_header,
    render_sidebar,
    section_header,
)
from src.utils import DEFAULT_RISK_THRESHOLDS  # noqa: E402

st.set_page_config(page_title="User Guide", page_icon="📖", layout="wide")
apply_theme()
require_ready()
render_sidebar()

page_header(
    "User Guide",
    "Everything you need to use the app in a few minutes: what each page does, "
    "how to upload a file, and how to fix common errors.",
    icon="📖",
)

page_guide(
    "This guide is for first-time users. Follow the three steps below, then use "
    "the page directory when you want to explore a specific part of the project.",
    [
        "Choose a file or use the bundled sample",
        "Read the prediction and risk level",
        "Download the testing priority list",
    ],
)

section_header("Start in 3 steps", "No installation or account is needed in the deployed app.")
step_columns = st.columns(3)
with step_columns[0]:
    with st.container(border=True):
        st.markdown("#### 1. Open a data page")
        st.markdown(
            "Upload a CSV on **Bug Prediction**, or use the sample file. "
            "If you only want to explore the project data, open **Dataset Analysis**."
        )
        nav_link("pages/4_Bug_Prediction.py", label="Bug Prediction", icon="🔮")
        nav_link("pages/1_Dataset_Upload.py", label="Dataset Upload", icon="📤")
with step_columns[1]:
    with st.container(border=True):
        st.markdown("#### 2. Read the result")
        st.markdown(
            "Each module gets a **Buggy probability**, a **prediction**, and a "
            "**risk level**. High risk means test it first. Low risk is not a "
            "guarantee that the module is bug-free."
        )
        nav_link("pages/5_Risk_Analysis.py", label="Risk Analysis", icon="⚠️")
        nav_link("pages/6_Evaluation.py", label="Evaluation", icon="📈")
with step_columns[2]:
    with st.container(border=True):
        st.markdown("#### 3. Take action")
        st.markdown(
            "Open **Testing Priority** to see the ranked queue, then download it "
            "as a CSV for your report or test plan."
        )
        nav_link("pages/8_Testing_Priority.py", label="Testing Priority", icon="📋")

section_header(
    "What each page does",
    "The sidebar lists every page. This table explains them in plain words.",
)
directory = pd.DataFrame(
    [
        {"Page": "🏠 Home", "What it is for": "Start here and choose a task."},
        {"Page": "📤 Dataset Upload", "What it is for": "Upload a CSV and check that it is valid."},
        {"Page": "📊 Dataset Analysis", "What it is for": "Look at the data: rows, missing values, charts."},
        {"Page": "🤖 Training & Model Comparison", "What it is for": "See how the two models were built and compared."},
        {"Page": "🔮 Bug Prediction", "What it is for": "Predict one module by hand or a whole CSV file."},
        {"Page": "⚠️ Risk Analysis", "What it is for": "Sort modules into Low, Medium and High risk."},
        {"Page": "📈 Evaluation", "What it is for": "See the real test results and where the model made mistakes."},
        {"Page": "🧬 Feature Importance", "What it is for": "See which software metrics the model used most."},
        {"Page": "📋 Testing Priority", "What it is for": "Get a ranked list of modules to test first."},
        {"Page": "📖 User Guide", "What it is for": "This page: instructions and common fixes."},
    ]
)
st.dataframe(directory, width="stretch", hide_index=True)

section_header(
    "Uploading your own file",
    "A prediction CSV must contain the same 21 metric columns used during training.",
)
try:
    features = load_feature_names()
    st.markdown("The required column names are:")
    st.code(", ".join(features))
except Exception as exc:  # metadata should exist after require_ready
    st.warning(f"Could not load the feature list: {exc}")

sample_bytes = sample_prediction_csv_bytes()
if sample_bytes is not None:
    st.download_button(
        "⬇️ Download the sample CSV",
        data=sample_bytes,
        file_name="sample_prediction_modules.csv",
        mime="text/csv",
        help="A genuine KC1-derived example with module identifiers and all 21 metric columns.",
    )

callout(
    "Good file, bad file",
    (
        "Good: 21 numeric metric columns, one module per row. Extra identifier "
        "columns such as module_id are allowed. Bad: a missing metric column, "
        "text inside a numeric column, an empty file, or the defects answer "
        "column included in the upload."
    ),
    tone="info",
    icon="✅",
)

with st.expander("Where can I get test files to try?", expanded=False):
    st.markdown(
        "The repository includes ready-made smoke-test files in "
        "`demo_data/random_tests/`. They are test inputs, not evaluation data."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {"File": "random_mixed_25.csv", "What it checks": "Normal mixed batch — accepted"},
                {"File": "random_mixed_100.csv", "What it checks": "Larger batch — accepted"},
                {"File": "random_high_complexity_15.csv", "What it checks": "High-complexity modules — accepted"},
                {"File": "random_low_complexity_15.csv", "What it checks": "Low-complexity modules — accepted"},
                {"File": "random_edge_values_8.csv", "What it checks": "Edge values — accepted"},
                {"File": "random_reordered_30.csv", "What it checks": "Shuffled columns — accepted"},
                {"File": "negative_values_warning.csv", "What it checks": "Shows a warning but still predicts"},
                {"File": "invalid_missing_column.csv", "What it checks": "Clear error: missing column"},
                {"File": "invalid_non_numeric.csv", "What it checks": "Clear error: text in a numeric column"},
                {"File": "invalid_with_target.csv", "What it checks": "Clear error: answer column included"},
                {"File": "invalid_empty.csv", "What it checks": "Clear error: no data rows"},
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption("Full expected behaviour is documented in `demo_data/random_tests/README.md`.")

section_header(
    "Understanding the result",
    "Two different ideas appear on the results pages.",
)
understanding = pd.DataFrame(
    [
        {
            "Word": "Prediction",
            "Simple meaning": "The model's best guess: Buggy or Non-Buggy.",
        },
        {
            "Word": "Buggy probability",
            "Simple meaning": "How confident the model is that the module is Buggy (0 to 1).",
        },
        {
            "Word": "Risk level",
            "Simple meaning": (
                f"Low below {DEFAULT_RISK_THRESHOLDS['medium_low']:.2f}, "
                f"Medium from {DEFAULT_RISK_THRESHOLDS['medium_low']:.2f} to "
                f"{DEFAULT_RISK_THRESHOLDS['high_boundary']:.2f}, "
                f"High above {DEFAULT_RISK_THRESHOLDS['high_boundary']:.2f}."
            ),
        },
        {
            "Word": "Testing priority",
            "Simple meaning": "Which modules to test first, based on the risk level.",
        },
    ]
)
st.dataframe(understanding, width="stretch", hide_index=True)

callout(
    "The most important limitation",
    (
        "These are estimates from historical data. A High risk result does not "
        "prove a bug exists, and a Low risk result does not prove the module is "
        "safe. Always combine the result with code review, tests and human judgement."
    ),
    tone="warning",
    icon="⚠️",
)

section_header(
    "Common problems and quick fixes",
    "If something goes wrong, check this table first.",
)
troubleshooting = pd.DataFrame(
    [
        {
            "Problem": "“Missing required metric column(s)”",
            "Fix": "Add the named column. Compare your header with the sample CSV.",
        },
        {
            "Problem": "“Non-numeric metric value(s)”",
            "Fix": "Remove text, commas or blank cells from the metric columns.",
        },
        {
            "Problem": "“target label”",
            "Fix": "Remove the defects column. Predictions must not receive the answer.",
        },
        {
            "Problem": "“no data rows”",
            "Fix": "The file has only a header. Add at least one module row.",
        },
        {
            "Problem": "Negative metric warning",
            "Fix": "NASA KC1 metrics are normally non-negative. Check the value; the row is still scored.",
        },
        {
            "Problem": "Page says models are missing",
            "Fix": "Run `python -m src.train` once, then reload the app.",
        },
    ]
)
st.dataframe(troubleshooting, width="stretch", hide_index=True)

section_header(
    "Want the technical details?",
    "The full report material is still available, just kept out of the way.",
)
link_columns = st.columns(3)
with link_columns[0]:
    nav_link("pages/3_Training_Comparison.py", label="How the models were trained", icon="🤖")
with link_columns[1]:
    nav_link("pages/7_Feature_Importance.py", label="Which metrics mattered most", icon="🧬")
with link_columns[2]:
    nav_link("pages/6_Evaluation.py", label="Real test results and mistakes", icon="📈")

st.caption(
    "This project uses the NASA KC1 dataset from the PROMISE repository. "
    "No result on any page is invented or hand-edited."
)
