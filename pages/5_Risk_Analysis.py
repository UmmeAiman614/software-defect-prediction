"""Page 5 - Risk distribution, risk groups and explanations."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.prediction import load_feature_names, load_model, predict_batch  # noqa: E402
from src.risk_analysis import HIGH, LOW, MEDIUM, risk_distribution  # noqa: E402
from src.utils import DEFAULT_RISK_THRESHOLDS  # noqa: E402

st.set_page_config(page_title="Risk Analysis", page_icon="⚠️", layout="wide")
require_ready()
st.title("⚠️ Risk Analysis")
st.write(
    "Risk levels are derived from the predicted **Buggy** probability. They are "
    "**model estimates, not guarantees**, and must not replace real testing."
)

if not (Path(__file__).resolve().parent.parent / "models" / "model_metadata.json").exists():
    st.error("Models not trained yet. Run `python -m src.train` first.")
    st.stop()

@st.cache_resource(show_spinner=False)
def get_model():
    return load_model("random_forest")


features = load_feature_names()
model = get_model()

st.sidebar.header("Configurable thresholds")
low = st.sidebar.number_input("Low <", 0.0, 1.0, DEFAULT_RISK_THRESHOLDS["medium_low"], 0.05)
high = st.sidebar.number_input("High >", 0.0, 1.0, DEFAULT_RISK_THRESHOLDS["high_boundary"], 0.05)
if low >= high:
    st.sidebar.error("Low boundary must be below high boundary.")
    st.stop()
thresholds = {"medium_low": low, "high_boundary": high}

uploaded = st.file_uploader("Upload metrics CSV for risk analysis", type=["csv"])
if uploaded is None:
    st.info(
        "Upload a CSV with the required metric columns. Predictions from the "
        "Bug Prediction page can also be exported and re-uploaded here."
    )
    st.stop()

try:
    frame = pd.read_csv(uploaded)
    results, warnings = predict_batch(
        model, frame, features, strict_missing=True, thresholds=thresholds
    )
    for warning in warnings:
        st.warning(warning)
except Exception as exc:
    st.error(f"**Validation or prediction failed:** {exc}")
    st.stop()

st.subheader("1. Risk Distribution")
distribution = risk_distribution(results)
st.bar_chart(
    pd.DataFrame(
        {
            "level": [HIGH, MEDIUM, LOW],
            "modules": [distribution[HIGH]["count"], distribution[MEDIUM]["count"],
                        distribution[LOW]["count"]],
        }
    ).set_index("level")
)
st.dataframe(pd.DataFrame(distribution).T, width="stretch")

st.subheader(f"2. {HIGH} Modules - test first")
high_risk = results[results["risk_level"] == HIGH]
if high_risk.empty:
    st.info("No high-risk modules in this batch.")
else:
    st.dataframe(
        high_risk[["module", "prediction", "buggy_probability", "testing_priority", "recommended_action"]],
        width="stretch",
    )

st.subheader(f"3. {MEDIUM} Modules - manual review")
medium_risk = results[results["risk_level"] == MEDIUM]
if medium_risk.empty:
    st.info("No medium-risk modules in this batch.")
else:
    st.dataframe(
        medium_risk[["module", "buggy_probability", "risk_explanation"]],
        width="stretch",
    )
st.warning("Model unsure – manual review recommended.")

st.subheader(f"4. {LOW} Modules")
low_risk = results[results["risk_level"] == LOW]
if low_risk.empty:
    st.info("No low-risk modules in this batch.")
else:
    st.dataframe(
        low_risk[["module", "buggy_probability", "risk_explanation"]],
        width="stretch",
    )

st.subheader("5. Risk Explanations")
st.markdown(
    f"""
    - **{HIGH}** (p > {high:.2f}): highest testing priority; detailed testing and code review.
    - **{MEDIUM}** ({low:.2f} ≤ p ≤ {high:.2f}): *Model unsure – manual review recommended.*
    - **{LOW}** (p < {low:.2f}): lower relative priority. **Not a guarantee of being bug-free.**
    """
)
st.caption(
    "Thresholds shown here are configurable. Any tuning must use validation/CV "
    "data only - never the final test set."
)
