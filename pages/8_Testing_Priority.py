"""Page 8 - Ranked testing queue with CSV export."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.prediction import load_feature_names, load_model, predict_batch  # noqa: E402
from src.risk_analysis import prioritise_modules  # noqa: E402
from src.utils import DEFAULT_RISK_THRESHOLDS  # noqa: E402

st.set_page_config(page_title="Testing Priority", page_icon="📋", layout="wide")
require_ready()
st.title("📋 Testing Priority")
st.write(
    "Modules are ranked by descending predicted Buggy probability. "
    "The top of the list should receive testing attention first."
)

if not (Path(__file__).resolve().parent.parent / "models" / "model_metadata.json").exists():
    st.error("Models not trained yet. Run `python -m src.train` first.")
    st.stop()

@st.cache_resource(show_spinner=False)
def get_model():
    return load_model("random_forest")


features = load_feature_names()
model = get_model()

low = st.sidebar.number_input("Medium lower bound", 0.0, 1.0,
                              DEFAULT_RISK_THRESHOLDS["medium_low"], 0.05)
high = st.sidebar.number_input("High boundary", 0.0, 1.0,
                               DEFAULT_RISK_THRESHOLDS["high_boundary"], 0.05)
if low >= high:
    st.sidebar.error("Lower bound must be below high boundary.")
    st.stop()

uploaded = st.file_uploader("Upload metrics CSV to prioritise", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV with the required metric columns to build a testing queue.")
    st.stop()

try:
    frame = pd.read_csv(uploaded)
    results, warnings = predict_batch(
        model, frame, features, strict_missing=True,
        thresholds={"medium_low": low, "high_boundary": high},
    )
    for warning in warnings:
        st.warning(warning)
except Exception as exc:
    st.error(f"**Could not build priority list:** {exc}")
    st.stop()

ranked = prioritise_modules(results)

st.subheader("Ranked Testing Queue")
st.dataframe(
    ranked[
        [
            "priority_rank", "module", "prediction", "buggy_probability",
            "risk_level", "testing_priority", "recommended_action",
        ]
    ],
    width="stretch",
)

st.subheader("Top 10 modules to test first")
st.dataframe(ranked.head(10), width="stretch")

st.subheader("Export")
st.download_button(
    "⬇️ Download ranked testing queue (CSV)",
    ranked.to_csv(index=False).encode("utf-8"),
    file_name="testing_priority.csv",
    mime="text/csv",
)
st.download_button(
    "⬇️ Download full predictions + recommendations (CSV)",
    results.to_csv(index=False).encode("utf-8"),
    file_name="predictions_and_recommendations.csv",
    mime="text/csv",
)

st.caption(
    "Rankings are model estimates based on historical metrics. They prioritise "
    "testing effort but do not replace comprehensive quality assurance."
)
