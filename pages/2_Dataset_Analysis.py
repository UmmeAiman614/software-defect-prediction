"""Page 2 - Dataset preview, statistics and charts from the real KC1 data."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.data_loader import inspect_dataset  # noqa: E402
from src.preprocessing import clean_dataset, normalise_target  # noqa: E402
from src.utils import POSITIVE_LABEL, RAW_DATASET_PATH, TARGET_COLUMN  # noqa: E402

st.set_page_config(page_title="Dataset Analysis", page_icon="📊", layout="wide")
require_ready()
st.title("📊 Dataset Analysis")
st.caption("All figures and numbers on this page are computed from the loaded dataset.")


@st.cache_data(show_spinner=False)
def _get_frame(use_bundled: bool):
    if use_bundled or RAW_DATASET_PATH.exists():
        return pd.read_csv(RAW_DATASET_PATH)
    return None


source = st.radio("Data source", ["Bundled NASA KC1 (raw)", "Uploaded CSV"], horizontal=True)
if source == "Uploaded CSV" and "analysis_frame" in st.session_state:
    frame = st.session_state["analysis_frame"]
else:
    frame = _get_frame(True)

if frame is None:
    st.error("No dataset available. Upload a CSV on the Dataset Upload page.")
    st.stop()

info = inspect_dataset(frame)
has_target = TARGET_COLUMN in frame.columns
if has_target:
    cleaned, report = clean_dataset(frame)
else:
    # An uploaded prediction CSV intentionally has no target column.  Analyse
    # its metrics without trying to clean a label that does not exist.
    cleaned, report = frame.copy(), None
    st.info(
        "No `defects` column in this file, so target-dependent cleaning is "
        "skipped and only metric statistics are shown."
    )

st.subheader("1. Dataset Preview")
st.dataframe(frame.head(15), width="stretch")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", info["shape"]["rows"])
c2.metric("Columns", info["shape"]["columns"])
c3.metric("Duplicate rows", info["duplicate_rows"])
c4.metric("Missing cells", int(frame.isna().sum().sum()))

with st.expander("Columns and data types"):
    st.dataframe(
        pd.DataFrame(
            {"column": info["columns"], "dtype": [info["dtypes"][c] for c in info["columns"]]}
        ),
        width="stretch",
        hide_index=True,
    )

st.subheader("2. Missing Values")
missing = frame.isna().sum().reset_index(name="missing_count")
missing = missing[missing["missing_count"] > 0]
st.dataframe(missing if not missing.empty else pd.DataFrame({"result": ["No missing values"]}),
             width="stretch", hide_index=True)

st.subheader("3. Duplicates & Cleaning Decisions")
if report is not None:
    st.json(report.as_dict())
else:
    st.json({"duplicate_rows": info["duplicate_rows"], "note": "No target column; cleaning report not applicable."})

st.subheader("4. Target Class Distribution")
if has_target:
    counts = normalise_target(frame[TARGET_COLUMN])
    distribution = counts.value_counts(dropna=False).rename(index={1.0: POSITIVE_LABEL, 0.0: "Non-Buggy"})
    st.bar_chart(distribution)
    st.caption(f"Imbalance ratio (Non-Buggy : Buggy) = {report.class_counts['Non-Buggy']} : {report.class_counts[POSITIVE_LABEL]}")
else:
    st.info("No target column in this dataset; showing feature distribution only.")

st.subheader("5. Descriptive Statistics")
features = [c for c in frame.columns if c != TARGET_COLUMN]
st.dataframe(cleaned[features].describe().T.round(3), width="stretch")

st.subheader("6. Feature Correlation Heatmap")
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(cleaned[features].corr(numeric_only=True), cmap="coolwarm", center=0,
            square=True, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Pearson correlation of software metrics")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("7. Class-wise Comparisons")
if TARGET_COLUMN in cleaned.columns:
    labelled = cleaned.copy()
    labelled["class"] = labelled[TARGET_COLUMN].map({1: POSITIVE_LABEL, 0: "Non-Buggy"})
    key = [c for c in ("loc", "v", "e", "branchCount") if c in features]
    for column in key:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        sns.boxplot(data=labelled, x="class", y=column,
                    order=["Non-Buggy", POSITIVE_LABEL], showfliers=False, ax=ax)
        ax.set_title(f"{column} by class")
        ax.set_xlabel("")
        st.pyplot(fig)
        plt.close(fig)

st.subheader("8. Outlier Inspection (IQR rule, no rows removed)")
from src.eda import detect_outliers_iqr  # noqa: E402

outliers = detect_outliers_iqr(cleaned)
st.dataframe(
    pd.DataFrame(outliers).T[["outlier_count", "outlier_percentage"]].sort_values(
        "outlier_count", ascending=False
    ),
    width="stretch",
)
st.caption(
    "Software-metric datasets are naturally right-skewed. Outliers are inspected "
    "and reported, not silently deleted."
)
