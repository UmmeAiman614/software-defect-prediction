"""Page 5 - Risk distribution, risk groups and explanations."""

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
from src.risk_analysis import (  # noqa: E402
    HIGH,
    LOW,
    MEDIUM,
    MEDIUM_WARNING,
    RECOMMENDATIONS,
    prioritise_modules,
    risk_distribution,
)
from src.theme import ACCENT, BROWN, NAVY  # noqa: E402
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

st.set_page_config(page_title="Risk Analysis", page_icon="⚠️", layout="wide")
apply_theme()
apply_chart_style()
require_ready()
render_sidebar()

page_header(
    "Risk Analysis",
    "Sort modules into Low, Medium and High risk so you know what to test first.",
    icon="⚠️",
)

page_guide(
    "This page turns the model probability into three simple groups. Medium is "
    "the uncertain band: the model is not confident, so a human should review it.",
    [
        "Upload a CSV or use the sample",
        "Read the risk counts and the High-risk list",
        "Download the full risk analysis",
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
    with st.expander("Advanced: risk thresholds", expanded=False):
        low = st.number_input(
            "Low <",
            0.0,
            1.0,
            DEFAULT_RISK_THRESHOLDS["medium_low"],
            0.05,
            help="Probability below this value is Low risk.",
        )
        high = st.number_input(
            "High >",
            0.0,
            1.0,
            DEFAULT_RISK_THRESHOLDS["high_boundary"],
            0.05,
            help="Probability strictly above this value is High risk.",
        )
if low >= high:
    st.sidebar.error("Low boundary must be below high boundary.")
    st.stop()
thresholds = {"medium_low": low, "high_boundary": high}

uploaded = st.file_uploader("Upload metrics CSV for risk analysis", type=["csv"])
if uploaded is None:
    empty_state(
        "No risk file uploaded",
        "Upload a CSV with the 21 metric columns. You can download the sample file "
        "below, or export predictions from the Bug Prediction page and re-upload here.",
        icon="⚠️",
    )
    sample_bytes = sample_prediction_csv_bytes()
    if sample_bytes is not None:
        st.download_button(
            "⬇️ Download sample risk-analysis CSV",
            data=sample_bytes,
            file_name="sample_prediction_modules.csv",
            mime="text/csv",
        )
    st.stop()

try:
    frame = read_uploaded_file(uploaded)
    results, warnings = predict_batch(
        model, frame, features, strict_missing=True, thresholds=thresholds
    )
    for warning in warnings:
        st.warning(warning)
except Exception as exc:
    st.error(f"**Validation or prediction failed:** {exc}")
    st.stop()

ranked = prioritise_modules(results)
distribution = risk_distribution(results)

section_header(
    "Risk snapshot",
    "Counts and mean probability are computed from this upload only.",
)
summary = st.columns(4)
summary[0].metric("Modules analysed", f"{len(results):,}")
summary[1].metric(f"{HIGH} modules", f"{distribution[HIGH]['count']:,}")
summary[2].metric(f"{MEDIUM} modules", f"{distribution[MEDIUM]['count']:,}")
summary[3].metric(f"{LOW} modules", f"{distribution[LOW]['count']:,}")

section_header("1. Risk distribution", "The chart uses the configured thresholds.")
dist_table = pd.DataFrame(
    [
        {
            "Risk level": level,
            "Modules": distribution[level]["count"],
            "Percentage": f"{distribution[level]['percentage']:.2f}%",
        }
        for level in (HIGH, MEDIUM, LOW)
    ]
)
chart_col, table_col = st.columns([1.2, 1])
with chart_col:
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    bars = ax.bar(
        dist_table["Risk level"],
        dist_table["Modules"],
        color=[ACCENT, BROWN, NAVY],
        width=0.55,
    )
    for bar, value in zip(bars, dist_table["Modules"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(dist_table["Modules"]) * 0.02,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#1F2933",
        )
    style_axes(ax)
    ax.set_title("Modules by risk level")
    ax.set_ylabel("Number of modules")
    ax.set_ylim(0, max(dist_table["Modules"]) * 1.2 if len(results) else 1)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
with table_col:
    st.dataframe(dist_table, width="stretch", hide_index=True)
    st.caption(
        "Medium risk is the uncertain band where the model cannot clearly separate "
        "Buggy from Non-Buggy modules."
    )

section_header(f"2. {HIGH} modules — test first", "Sorted by descending Buggy probability.")
high_risk = ranked[ranked["risk_level"] == HIGH]
if high_risk.empty:
    st.info("No high-risk modules in this batch.")
else:
    st.dataframe(
        high_risk[
            [
                "priority_rank",
                "module",
                "prediction",
                "buggy_probability",
                "testing_priority",
                "recommended_action",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

section_header(f"3. {MEDIUM} modules — manual review", "Sorted by descending Buggy probability.")
medium_risk = ranked[ranked["risk_level"] == MEDIUM]
if medium_risk.empty:
    st.info("No medium-risk modules in this batch.")
else:
    st.dataframe(
        medium_risk[
            ["priority_rank", "module", "buggy_probability", "risk_explanation"]
        ],
        width="stretch",
        hide_index=True,
    )
    st.warning(MEDIUM_WARNING)

section_header(f"4. {LOW} modules", "Lower relative priority — not a guarantee of being bug-free.")
low_risk = ranked[ranked["risk_level"] == LOW]
if low_risk.empty:
    st.info("No low-risk modules in this batch.")
else:
    st.dataframe(
        low_risk[["priority_rank", "module", "buggy_probability", "risk_explanation"]],
        width="stretch",
        hide_index=True,
    )

section_header("5. Recommended response by risk level")
recommendation_table = pd.DataFrame(
    [
        {
            "Risk level": level,
            "Priority": RECOMMENDATIONS[level]["priority"],
            "Recommended action": RECOMMENDATIONS[level]["action"],
        }
        for level in (HIGH, MEDIUM, LOW)
    ]
)
st.dataframe(recommendation_table, width="stretch", hide_index=True)

section_header("6. Risk explanations")
st.markdown(
    f"""
    - **{HIGH}** (p > {high:.2f}): highest testing priority; detailed testing and code review.
    - **{MEDIUM}** ({low:.2f} ≤ p ≤ {high:.2f}): *{MEDIUM_WARNING}*
    - **{LOW}** (p < {low:.2f}): lower relative priority. **Not a guarantee of being bug-free.**
    """
)
st.caption(
    "Thresholds shown here are configurable. Any tuning must use validation/CV "
    "data only — never the final test set."
)

st.download_button(
    "⬇️ Download full risk analysis CSV",
    ranked.to_csv(index=False).encode("utf-8"),
    file_name="risk_analysis.csv",
    mime="text/csv",
)
