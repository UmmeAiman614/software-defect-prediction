"""Page 7 - Random Forest feature importance with appropriate caveats."""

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
from src.theme import NAVY  # noqa: E402
from src.ui import (  # noqa: E402
    FEATURE_GLOSSARY,
    apply_chart_style,
    apply_theme,
    page_guide,
    page_header,
    render_sidebar,
    section_header,
    style_axes,
)
from src.utils import EVALUATION_DIR, FIGURES_DIR  # noqa: E402

st.set_page_config(page_title="Feature Importance", page_icon="🧬", layout="wide")
apply_theme()
apply_chart_style()
require_ready()
render_sidebar()

page_header(
    "Feature Importance",
    "See which software metrics the Random Forest used most when making predictions.",
    icon="🧬",
)

page_guide(
    "This page explains what the model paid attention to. A high rank means the "
    "metric was useful on this dataset; it does not prove the metric causes bugs.",
    [
        "Read the summary numbers",
        "Choose how many features to show",
        "Check the glossary for plain meanings",
    ],
)

importance_path = EVALUATION_DIR / "feature_importance.csv"
figure_path = FIGURES_DIR / "feature_importance.png"

if not importance_path.exists():
    st.error("Feature importance not found. Run `python -m src.train` first.")
    st.stop()

importance = pd.read_csv(importance_path)
if not {"feature", "importance"}.issubset(importance.columns):
    st.error("The feature importance file has an unexpected format. Re-run training.")
    st.stop()

importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)
importance.insert(0, "Rank", range(1, len(importance) + 1))
importance["Share of total importance"] = (
    100 * importance["importance"] / importance["importance"].sum()
)
importance["Cumulative share"] = importance["Share of total importance"].cumsum()
importance["Description"] = importance["feature"].map(
    FEATURE_GLOSSARY
).fillna("No glossary entry available.")

top_feature = importance.iloc[0]
top_five_share = float(importance.head(5)["Share of total importance"].sum())

section_header(
    "Summary",
    "All values are computed from the saved Random Forest importances; no ranking is hand-written.",
)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Features ranked", f"{len(importance):,}")
m2.metric("Top feature", str(top_feature["feature"]))
m3.metric("Top importance", f"{float(top_feature['importance']):.4f}")
m4.metric("Top 5 share", f"{top_five_share:.1f}%")

section_header(
    "Readable ranking",
    "Select how many features to show. The table includes a plain-language description.",
)
top_n = st.selectbox("Show top", [5, 10, 15, 21], index=1)
selected = importance.head(int(top_n))

display_columns = [
    "Rank",
    "feature",
    "importance",
    "Share of total importance",
    "Cumulative share",
    "Description",
]
st.dataframe(
    selected[display_columns].round(
        {"importance": 6, "Share of total importance": 2, "Cumulative share": 2}
    ),
    width="stretch",
    hide_index=True,
)

section_header(
    "Importance chart",
    "Longer bars indicate that the Random Forest used the metric more often to reduce impurity.",
)
chart_data = selected.sort_values("importance", ascending=True)
fig, ax = plt.subplots(figsize=(9, max(4.2, 0.36 * len(chart_data) + 1.5)))
ax.barh(chart_data["feature"], chart_data["importance"], color=NAVY, height=0.68)
style_axes(ax)
ax.grid(axis="x", color="#E6E1DA", linewidth=0.8, alpha=0.85)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Mean decrease in impurity")
ax.set_ylabel("")
ax.set_title("Random Forest — feature importance")
for index, value in enumerate(chart_data["importance"]):
    ax.text(
        value,
        index,
        f" {value:.4f}",
        va="center",
        ha="left",
        fontsize=8,
        color="#1F2933",
    )
ax.set_xlim(0, chart_data["importance"].max() * 1.18)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

if figure_path.exists():
    with st.expander("Saved offline feature-importance figure"):
        st.image(str(figure_path), width="stretch")

section_header("How to interpret this", "Important distinctions for the viva and report.")
st.markdown(
    """
    - Values are **mean decrease in impurity** from the tuned Random Forest.
    - They show which metrics the model relied on most for splitting, **not** which
      metrics *cause* defects.
    - NASA KC1 metrics are strongly correlated (for example size and Halstead volume),
      so importance is shared between related features. A lower rank does not mean
      a metric is irrelevant in reality.
    - Use this view to guide discussion, feature engineering ideas and further data
      collection — never as proof of a causal relationship.
    """
)
st.info(
    "For a project demonstration: explain that a high-ranking metric such as "
    "cyclomatic complexity means the model found it useful for this dataset, not "
    "that reducing it will automatically remove defects."
)

with st.expander("Feature glossary used on this page"):
    st.dataframe(
        pd.DataFrame(
            [
                {"feature": feature, "meaning": FEATURE_GLOSSARY.get(feature, "No glossary entry available.")}
                for feature in importance["feature"]
            ]
        ),
        width="stretch",
        hide_index=True,
    )
