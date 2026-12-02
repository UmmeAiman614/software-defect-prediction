"""Page 7 - Random Forest feature importance with appropriate caveats."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.utils import EVALUATION_DIR, FIGURES_DIR  # noqa: E402

st.set_page_config(page_title="Feature Importance", page_icon="🧬", layout="wide")
require_ready()
st.title("🧬 Feature Importance")

importance_path = EVALUATION_DIR / "feature_importance.csv"
figure_path = FIGURES_DIR / "feature_importance.png"

if not importance_path.exists():
    st.error("Feature importance not found. Run `python -m src.train` first.")
    st.stop()

importance = pd.read_csv(importance_path)
st.subheader("Most influential software metrics")
st.dataframe(importance.head(21).round(6), width="stretch", hide_index=True)

if figure_path.exists():
    st.image(str(figure_path), width="stretch")

st.subheader("How to interpret this")
st.markdown(
    """
    - Values are **mean decrease in impurity** from the tuned Random Forest.
    - They show which metrics the model relied on most for splitting, not which
      metrics *cause* defects.
    - NASA KC1 metrics are strongly correlated (e.g. size and Halstead volume),
      so importance is shared between related features.
    - Use this view to guide discussion and further data collection - never as
      proof of a causal relationship.
    """
)
st.info(
    "For a project demonstration, explain that a high-ranking metric such as "
    "cyclomatic complexity indicates the model found it useful for this dataset, "
    "not that reducing it will automatically remove defects."
)
