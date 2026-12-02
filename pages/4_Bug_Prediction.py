"""Page 4 - Single-module and batch defect prediction using saved pipelines."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.prediction import (  # noqa: E402
    load_feature_names,
    load_model,
    predict_batch,
    predict_single,
)
from src.utils import DEFAULT_RISK_THRESHOLDS  # noqa: E402

st.set_page_config(page_title="Bug Prediction", page_icon="🔮", layout="wide")
require_ready()
st.title("🔮 Bug Prediction")
st.caption("Predictions come from saved model pipelines - no training happens here.")

if not (Path(__file__).resolve().parent.parent / "models" / "model_metadata.json").exists():
    st.error("Models not trained yet. Run `python -m src.train` first.")
    st.stop()

@st.cache_resource(show_spinner=False)
def get_model(name):
    return load_model(name)


features = load_feature_names()
model_name = st.selectbox("Model", ["random_forest", "decision_tree"], index=0)
model = get_model(model_name)

st.sidebar.header("Risk thresholds (validation-only tuning)")
medium_low = st.sidebar.number_input("Medium lower bound", 0.0, 1.0,
                                     DEFAULT_RISK_THRESHOLDS["medium_low"], 0.05)
high_boundary = st.sidebar.number_input("High boundary (strictly above)", 0.0, 1.0,
                                        DEFAULT_RISK_THRESHOLDS["high_boundary"], 0.05)
if medium_low >= high_boundary:
    st.sidebar.error("Lower bound must be below high boundary.")
    st.stop()
thresholds = {"medium_low": medium_low, "high_boundary": high_boundary}

strict_missing = st.checkbox("Reject missing values strictly", value=True)

tab1, tab2 = st.tabs(["📦 Batch prediction (CSV)", "✍️ Single module (manual)"])

with tab1:
    uploaded = st.file_uploader("Upload metrics CSV", type=["csv"], key="prediction_upload")
    if uploaded is not None:
        try:
            if uploaded.size == 0:
                raise ValueError("The uploaded file is empty.")
            frame = pd.read_csv(uploaded)
            start = time.perf_counter()
            results, warnings = predict_batch(
                model, frame, features, strict_missing=strict_missing, thresholds=thresholds
            )
            elapsed = time.perf_counter() - start
            st.success(f"✅ Predicted {len(results)} modules in {elapsed:.3f} s.")
            for warning in warnings:
                st.warning(warning)

            st.subheader("Predictions")
            st.dataframe(results, width="stretch")

            csv_bytes = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download predictions CSV", csv_bytes,
                file_name="bug_predictions.csv", mime="text/csv",
            )
        except Exception as exc:
            st.error(f"**Could not process file:** {exc}")
            st.info(
                "Ensure the CSV has the required metric columns, numeric values, "
                "and no target column. See Dataset Upload for validation details."
            )
    else:
        st.info("Upload a CSV containing the 21 KC1 metric columns.")

with tab2:
    st.write("Enter one module's software metrics:")
    cols = st.columns(3)
    values: dict[str, float] = {}
    for index, feature in enumerate(features):
        with cols[index % 3]:
            values[feature] = st.number_input(
                feature, value=0.0, format="%g", key=f"manual_{feature}"
            )
    if st.button("Predict this module", type="primary"):
        try:
            start = time.perf_counter()
            result = predict_single(model, values, features, thresholds=thresholds)
            elapsed = time.perf_counter() - start
            st.success(f"Prediction computed in {elapsed:.3f} s")
            c1, c2, c3 = st.columns(3)
            c1.metric("Prediction", result["prediction"])
            c2.metric("Buggy probability", f"{float(result['buggy_probability']):.3f}")
            c3.metric("Risk level", result["risk_level"])
            st.markdown(f"**Priority:** {result['testing_priority']}")
            st.info(result["risk_explanation"])
            st.caption(result["recommended_action"])
        except Exception as exc:
            st.error(f"**Prediction failed:** {exc}")
