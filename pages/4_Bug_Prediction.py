"""Page 4 - Single-module and batch defect prediction using saved pipelines."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.csv_utils import read_uploaded_file, sample_prediction_csv_bytes  # noqa: E402
from src.prediction import (  # noqa: E402
    load_feature_names,
    load_model,
    predict_batch,
    predict_single,
)
from src.risk_analysis import HIGH, LOW, MEDIUM, MEDIUM_WARNING, prioritise_modules  # noqa: E402
from src.ui import (  # noqa: E402
    apply_theme,
    empty_state,
    page_guide,
    page_header,
    render_sidebar,
    section_header,
)
from src.utils import DEFAULT_RISK_THRESHOLDS, MODEL_METADATA_PATH  # noqa: E402

st.set_page_config(page_title="Bug Prediction", page_icon="🔮", layout="wide")
apply_theme()
require_ready()
render_sidebar()

page_header(
    "Bug Prediction",
    "Predict whether software modules are likely to contain bugs. Upload a file for many modules, or enter one module by hand.",
    icon="🔮",
)

page_guide(
    "This is the main prediction page. The model gives a probability, a label "
    "and a risk level for every module. It does not prove that a bug exists.",
    [
        "Upload a CSV (easiest) or open the manual tab",
        "Read the prediction and Buggy probability",
        "Download the results as a CSV",
    ],
)

if not MODEL_METADATA_PATH.exists():
    st.error("Models not trained yet. Run `python -m src.train` first.")
    st.stop()


@st.cache_resource(show_spinner=False)
def get_model(name: str):
    return load_model(name)


features = None
try:
    features = load_feature_names()
except Exception as exc:
    st.error(f"Could not load the expected feature list: {exc}")
    st.info("Run `python -m src.train` to regenerate the saved model artifacts.")
    st.stop()

MODEL_LABELS = {
    "random_forest": "Random Forest (recommended)",
    "decision_tree": "Decision Tree (baseline)",
}
model_name = st.selectbox(
    "Prediction model",
    list(MODEL_LABELS),
    index=0,
    format_func=MODEL_LABELS.get,
    help="Random Forest is the final model. Decision Tree is the baseline for comparison.",
)
try:
    model = get_model(model_name)
except Exception as exc:
    st.error(f"Could not load the selected model: {exc}")
    st.info("Run `python -m src.train` to regenerate the saved model artifacts.")
    st.stop()

with st.sidebar:
    with st.expander("Advanced: risk thresholds", expanded=False):
        st.caption("Defaults are recommended. Validation-only tuning; the test set is never used here.")
        medium_low = st.number_input(
            "Medium lower bound",
            0.0,
            1.0,
            DEFAULT_RISK_THRESHOLDS["medium_low"],
            0.05,
            help="Probability at or above this value becomes Medium risk.",
        )
        high_boundary = st.number_input(
            "High boundary (strictly above)",
            0.0,
            1.0,
            DEFAULT_RISK_THRESHOLDS["high_boundary"],
            0.05,
            help="Probability strictly above this value becomes High risk.",
        )
if medium_low >= high_boundary:
    st.sidebar.error("Lower bound must be below high boundary.")
    st.stop()
thresholds = {"medium_low": medium_low, "high_boundary": high_boundary}

sample_bytes = sample_prediction_csv_bytes()
if sample_bytes is not None:
    st.download_button(
        "⬇️ Download a sample prediction CSV",
        data=sample_bytes,
        file_name="sample_prediction_modules.csv",
        mime="text/csv",
        help="Genuine KC1-derived rows with module_id and all 21 metric columns.",
    )

with st.expander("Advanced option: missing values", expanded=False):
    strict_missing = st.checkbox(
        "Reject missing metric values strictly",
        value=True,
        help="Turn this off to let the saved pipeline median-impute missing values.",
    )

tab1, tab2 = st.tabs(["📦 Batch prediction (CSV)", "✍️ Single module (manual)"])

with tab1:
    section_header(
        "Upload a metrics file",
        "The file must contain all 21 feature columns. Identifier columns such as "
        "module_id are allowed and are used for display only.",
    )
    uploaded = st.file_uploader("Upload metrics CSV", type=["csv"], key="prediction_upload")
    if uploaded is None:
        empty_state(
            "No prediction file uploaded",
            "Upload a CSV with the 21 KC1 metric columns, or download the sample "
            "file above to see the expected format.",
            icon="📦",
        )
    else:
        try:
            frame = read_uploaded_file(uploaded)
            start = time.perf_counter()
            results, warnings = predict_batch(
                model,
                frame,
                features,
                strict_missing=strict_missing,
                thresholds=thresholds,
            )
            elapsed = time.perf_counter() - start

            buggy_count = int((results["prediction"] == "Buggy").sum())
            summary = st.columns(4)
            summary[0].metric("Modules scored", f"{len(results):,}")
            summary[1].metric("Predicted Buggy", f"{buggy_count:,}")
            summary[2].metric("High risk", f"{int((results['risk_level'] == HIGH).sum()):,}")
            summary[3].metric("Mean Buggy probability", f"{results['buggy_probability'].mean():.3f}")

            st.success(f"✅ Scored {len(results):,} modules in {elapsed:.3f} s.")
            for warning in warnings:
                st.warning(warning)

            section_header("Predictions", "Results are shown in upload order.")
            display = results.copy()
            display["buggy_probability"] = display["buggy_probability"].map(
                lambda value: f"{float(value):.3f}"
            )
            st.dataframe(display, width="stretch", hide_index=True)

            ranked = prioritise_modules(results)
            with st.expander("Top 5 highest-priority modules", expanded=True):
                st.dataframe(
                    ranked[
                        [
                            "priority_rank",
                            "module",
                            "prediction",
                            "buggy_probability",
                            "risk_level",
                            "recommended_action",
                        ]
                    ].head(5),
                    width="stretch",
                    hide_index=True,
                )

            st.download_button(
                "⬇️ Download predictions CSV",
                results.to_csv(index=False).encode("utf-8"),
                file_name="bug_predictions.csv",
                mime="text/csv",
            )
            st.session_state["latest_predictions"] = results
        except Exception as exc:
            st.error(f"**Could not process file:** {exc}")
            st.info(
                "Ensure the CSV has the required metric columns, numeric values, "
                "and no target column. See Dataset Upload for validation details."
            )

with tab2:
    section_header(
        "Enter one module",
        "Values default to zero so you can enter only the metrics you know. "
        "A prediction is a model estimate, not a guarantee.",
    )
    cols = st.columns(3)
    values: dict[str, float] = {}
    for index, feature in enumerate(features):
        with cols[index % 3]:
            values[feature] = st.number_input(
                feature,
                min_value=0.0,
                value=0.0,
                format="%g",
                key=f"manual_{feature}",
            )
    if st.button("Predict this module", type="primary"):
        try:
            start = time.perf_counter()
            result = predict_single(model, values, features, thresholds=thresholds)
            elapsed = time.perf_counter() - start
            probability = float(result["buggy_probability"])

            st.success(f"Prediction computed in {elapsed:.3f} s.")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Prediction", result["prediction"])
            c2.metric("Buggy probability", f"{probability:.3f}")
            c3.metric("Non-Buggy probability", f"{1 - probability:.3f}")
            c4.metric("Risk level", result["risk_level"])

            st.progress(
                min(max(probability, 0.0), 1.0),
                text=f"Predicted Buggy probability: {probability:.1%}",
            )
            st.markdown(f"**Testing priority:** {result['testing_priority']}")
            st.info(result["risk_explanation"])
            st.markdown(f"**Recommended action:** {result['recommended_action']}")
            if result["risk_level"] == MEDIUM:
                st.warning(MEDIUM_WARNING)

            with st.expander("Thresholds used for this prediction"):
                st.markdown(
                    f"- **{LOW}:** probability < {medium_low:.2f}\n"
                    f"- **{MEDIUM}:** {medium_low:.2f} ≤ probability ≤ {high_boundary:.2f}\n"
                    f"- **{HIGH}:** probability > {high_boundary:.2f}"
                )
        except Exception as exc:
            st.error(f"**Prediction failed:** {exc}")

st.divider()
section_header("How to read a prediction", "Decision support, not a guarantee.")
st.markdown(
    "- The **prediction** uses the conventional 0.50 probability cut-off for the class label.\n"
    "- The **risk level** uses the configurable thresholds above and is intended for "
    "test prioritisation.\n"
    "- A **Low Risk** result does **not** mean the module is bug-free, and a High Risk "
    "result does not prove a defect exists.\n"
    "- Always combine the model estimate with code review, tests and domain knowledge."
)
