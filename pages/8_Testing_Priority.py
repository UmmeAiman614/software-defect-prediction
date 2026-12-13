"""Page 8 - Ranked testing queue with CSV export."""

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
from src.csv_utils import read_uploaded_file, sample_prediction_csv_bytes  # noqa: E402
from src.prediction import load_feature_names, load_model, predict_batch  # noqa: E402
from src.risk_analysis import HIGH, LOW, MEDIUM, prioritise_modules, risk_distribution  # noqa: E402
from src.theme import ACCENT, NAVY  # noqa: E402
from src.ui import (  # noqa: E402
    apply_chart_style,
    apply_theme,
    empty_state,
    page_guide,
    page_header,
    render_sidebar,
    section_header,
    style_axes,
)
from src.utils import DEFAULT_RISK_THRESHOLDS, MODEL_METADATA_PATH  # noqa: E402

st.set_page_config(page_title="Testing Priority", page_icon="📋", layout="wide")
apply_theme()
apply_chart_style()
require_ready()
render_sidebar()

page_header(
    "Testing Priority",
    "Get a ranked list of modules to test first, highest predicted risk at the top.",
    icon="📋",
)

page_guide(
    "This page turns predictions into an actionable worklist. Testers should start "
    "at the top, but the order is an estimate rather than a guarantee.",
    [
        "Upload a CSV or use the sample",
        "Review the top 10 modules",
        "Download the full queue as a CSV",
    ],
)

if not MODEL_METADATA_PATH.exists():
    st.error("Models not trained yet. Run `python -m src.train` first.")
    st.stop()


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model("random_forest")


try:
    features = load_feature_names()
    model = get_model()
except Exception as exc:
    st.error(f"Could not load the saved model or feature list: {exc}")
    st.info("Run `python -m src.train` to regenerate the saved model artifacts.")
    st.stop()

with st.sidebar:
    with st.expander("Advanced: priority thresholds", expanded=False):
        low = st.number_input(
            "Medium lower bound",
            0.0,
            1.0,
            DEFAULT_RISK_THRESHOLDS["medium_low"],
            0.05,
        )
        high = st.number_input(
            "High boundary",
            0.0,
            1.0,
            DEFAULT_RISK_THRESHOLDS["high_boundary"],
            0.05,
        )
if low >= high:
    st.sidebar.error("Lower bound must be below high boundary.")
    st.stop()

uploaded = st.file_uploader("Upload metrics CSV to prioritise", type=["csv"])
if uploaded is None:
    empty_state(
        "No testing queue yet",
        "Upload a CSV with the 21 KC1 metric columns to rank modules for testing. "
        "You can start with the genuine sample file below.",
        icon="📋",
    )
    sample_bytes = sample_prediction_csv_bytes()
    if sample_bytes is not None:
        st.download_button(
            "⬇️ Download sample testing-priority CSV",
            data=sample_bytes,
            file_name="sample_prediction_modules.csv",
            mime="text/csv",
        )
    st.stop()

try:
    frame = read_uploaded_file(uploaded)
    results, warnings = predict_batch(
        model,
        frame,
        features,
        strict_missing=True,
        thresholds={"medium_low": low, "high_boundary": high},
    )
    for warning in warnings:
        st.warning(warning)
except Exception as exc:
    st.error(f"**Could not build priority list:** {exc}")
    st.stop()

ranked = prioritise_modules(results)
distribution = risk_distribution(results)

section_header(
    "Queue snapshot",
    "Counts are computed from this upload using the thresholds in the sidebar.",
)
q1, q2, q3, q4 = st.columns(4)
q1.metric("Modules in queue", f"{len(ranked):,}")
q2.metric(f"{HIGH} modules", f"{distribution[HIGH]['count']:,}")
q3.metric(f"{MEDIUM} modules", f"{distribution[MEDIUM]['count']:,}")
q4.metric(f"{LOW} modules", f"{distribution[LOW]['count']:,}")

section_header(
    "Top 10 modules to test first",
    "Ranked by descending Buggy probability. Priority ranks are recomputed from this batch.",
)
top_ten = ranked.head(10)
st.dataframe(
    top_ten[
        [
            "priority_rank",
            "module",
            "prediction",
            "buggy_probability",
            "risk_level",
            "testing_priority",
            "recommended_action",
        ]
    ],
    width="stretch",
    hide_index=True,
)

section_header("Probability chart", "The top 10 ranked modules, highest Buggy probability first.")
chart_data = top_ten.sort_values("buggy_probability", ascending=True)
fig, ax = plt.subplots(figsize=(9, max(3.6, 0.36 * len(chart_data) + 1.3)))
colors = [ACCENT if level == HIGH else "#8B6F5A" if level == MEDIUM else NAVY for level in chart_data["risk_level"]]
ax.barh(chart_data["module"], chart_data["buggy_probability"], color=colors, height=0.68)
style_axes(ax)
ax.grid(axis="x", color="#E6E1DA", linewidth=0.8, alpha=0.85)
ax.grid(axis="y", visible=False)
ax.set_xlim(0, 1)
ax.set_xlabel("Predicted Buggy probability")
ax.set_ylabel("")
ax.set_title("Top 10 modules by predicted Buggy probability")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption("Colours indicate the configured risk level: High, Medium or Low.")

section_header(
    "Full ranked testing queue",
    "Filter by risk level if you want a focused worklist. Downloads always include the full queue.",
)
selected_levels = st.multiselect(
    "Filter by risk level",
    [HIGH, MEDIUM, LOW],
    default=[HIGH, MEDIUM, LOW],
)
queue = ranked[ranked["risk_level"].isin(selected_levels)] if selected_levels else ranked
st.dataframe(
    queue[
        [
            "priority_rank",
            "module",
            "prediction",
            "buggy_probability",
            "risk_level",
            "testing_priority",
            "recommended_action",
        ]
    ],
    width="stretch",
    hide_index=True,
)
st.caption(f"Showing {len(queue):,} of {len(ranked):,} ranked modules.")

section_header("Export", "Download the full queue for a report, spreadsheet or test plan.")
download_col1, download_col2 = st.columns(2)
with download_col1:
    st.download_button(
        "⬇️ Download ranked testing queue (CSV)",
        ranked.to_csv(index=False).encode("utf-8"),
        file_name="testing_priority.csv",
        mime="text/csv",
    )
with download_col2:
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
