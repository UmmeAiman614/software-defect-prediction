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
from src.eda import detect_outliers_iqr  # noqa: E402
from src.preprocessing import clean_dataset, normalise_target  # noqa: E402
from src.theme import ACCENT, NAVY, WHITE  # noqa: E402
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
from src.utils import NEGATIVE_LABEL, POSITIVE_LABEL, RAW_DATASET_PATH, TARGET_COLUMN  # noqa: E402

st.set_page_config(page_title="Dataset Analysis", page_icon="📊", layout="wide")
apply_theme()
apply_chart_style()
require_ready()
render_sidebar()

page_header(
    "Dataset Analysis",
    "Look inside a dataset: preview the rows, check missing values, and see simple charts.",
    icon="📊",
)

page_guide(
    "This page helps you understand the data before trusting any prediction. "
    "It does not change your file; it only reports what is inside it.",
    [
        "Pick the bundled data or your upload",
        "Check the four quality numbers",
        "Use the tabs to explore the details",
    ],
)


@st.cache_data(show_spinner=False)
def _load_bundled() -> pd.DataFrame:
    """Load the verified raw CSV once per process."""
    return pd.read_csv(RAW_DATASET_PATH)


source = st.radio(
    "Data source",
    ["Bundled NASA KC1 (raw)", "Uploaded CSV"],
    horizontal=True,
    help="The bundled file is the verified raw CSV. Uploaded files are available after "
    "a successful upload on the Dataset Upload page.",
)

if source == "Uploaded CSV":
    frame = st.session_state.get("analysis_frame")
    source_name = st.session_state.get("analysis_source_name", "Uploaded CSV")
    if frame is None:
        empty_state(
            "No uploaded dataset available",
            "Upload a CSV on the Dataset Upload page first. The bundled KC1 dataset "
            "is still available from the data-source selector above.",
            icon="📤",
        )
        st.stop()
else:
    try:
        frame = _load_bundled()
        source_name = "Bundled NASA KC1 (raw)"
    except Exception as exc:
        st.error(f"Could not load the bundled dataset: {exc}")
        st.stop()

if not isinstance(frame, pd.DataFrame) or frame.empty:
    st.error("The selected dataset is empty or is not a table.")
    st.stop()

st.caption(f"Source: **{source_name}**")

info = inspect_dataset(frame)
has_target = TARGET_COLUMN in frame.columns
try:
    if has_target:
        cleaned, report = clean_dataset(frame)
    else:
        # An uploaded prediction CSV intentionally has no target column. Analyse
        # its metrics without trying to clean a label that does not exist.
        cleaned, report = frame.copy(), None
        st.info(
            "No `defects` column in this file, so target-dependent cleaning is "
            "skipped and only metric statistics are shown."
        )
except Exception as exc:
    st.error(f"Could not prepare the dataset for analysis: {exc}")
    st.stop()

section_header(
    "Quality snapshot",
    "These four counts are the quickest way to spot a problematic upload.",
)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{info['shape']['rows']:,}")
c2.metric("Columns", f"{info['shape']['columns']:,}")
c3.metric("Duplicate rows", f"{info['duplicate_rows']:,}")
c4.metric("Missing cells", f"{int(frame.isna().sum().sum()):,}")

tab_preview, tab_quality, tab_target, tab_visuals = st.tabs(
    ["Preview & schema", "Data quality", "Target & comparisons", "Correlations"]
)

with tab_preview:
    section_header("Dataset preview", "The first 15 rows of the selected dataset.")
    st.dataframe(frame.head(15), width="stretch")

    section_header("Columns and data types", "Use this table to confirm the upload shape.")
    st.dataframe(
        pd.DataFrame(
            {
                "column": info["columns"],
                "dtype": [info["dtypes"][column] for column in info["columns"]],
                "missing": [int(frame[column].isna().sum()) for column in info["columns"]],
            }
        ),
        width="stretch",
        hide_index=True,
    )

    features = [column for column in frame.columns if column != TARGET_COLUMN]
    section_header("Descriptive statistics", "Numeric summaries computed from the selected data.")
    if features:
        st.dataframe(cleaned[features].describe().T.round(3), width="stretch")
    else:
        st.info("No feature columns are available to describe.")

with tab_quality:
    section_header(
        "Missing values",
        "Missing cells are listed by column. The model pipeline can median-impute them, "
        "but strict upload validation rejects them by default.",
    )
    missing = pd.DataFrame(
        {
            "column": info["columns"],
            "dtype": [info["dtypes"][column] for column in info["columns"]],
            "missing_count": [int(frame[column].isna().sum()) for column in info["columns"]],
            "missing_percent": [
                round(100 * float(frame[column].isna().mean()), 2) for column in info["columns"]
            ],
        }
    )
    missing = missing[missing["missing_count"] > 0].sort_values(
        "missing_count", ascending=False
    )
    if missing.empty:
        st.success("No missing cells were found in this dataset.")
    else:
        st.dataframe(missing, width="stretch", hide_index=True)

    section_header("Duplicates and cleaning decisions", "Cleaning is documented, not silent.")
    duplicate_count = int(info["duplicate_rows"])
    duplicate_pct = round(100 * duplicate_count / len(frame), 2) if len(frame) else 0.0
    dcol1, dcol2 = st.columns(2)
    dcol1.metric("Duplicate rows", f"{duplicate_count:,}")
    dcol2.metric("Share of rows", f"{duplicate_pct:.2f}%")
    if report is not None:
        with st.expander("Cleaning report", expanded=True):
            st.json(report.as_dict())
        st.caption(
            "Exact duplicates are removed in memory to prevent identical modules "
            "from appearing in both train and test splits. The raw file is untouched."
        )
    else:
        st.json(
            {
                "duplicate_rows": duplicate_count,
                "note": "No target column; target-dependent cleaning is not applicable.",
            }
        )

    section_header(
        "Outlier inspection (IQR rule)",
        "Outliers are reported for inspection only. No rows are silently removed.",
    )
    numeric_features = [
        column
        for column in features
        if pd.api.types.is_numeric_dtype(cleaned[column])
    ]
    if numeric_features:
        outliers = detect_outliers_iqr(cleaned[numeric_features])
        outlier_table = pd.DataFrame(outliers).T[
            ["outlier_count", "outlier_percentage", "lower_bound", "upper_bound"]
        ].sort_values("outlier_count", ascending=False)
        st.dataframe(outlier_table, width="stretch")
        st.caption(
            "Software-metric datasets are naturally right-skewed. High outlier counts "
            "are a data-quality observation, not a reason to delete modules automatically."
        )
    else:
        st.info("No numeric feature columns are available for outlier inspection.")

with tab_target:
    section_header(
        "Target class distribution",
        "Buggy is the positive class. The dataset is imbalanced, so accuracy alone is misleading.",
    )
    if has_target:
        target_values = normalise_target(frame[TARGET_COLUMN])
        counts = target_values.value_counts()
        buggy = int(counts.get(1.0, 0))
        non_buggy = int(counts.get(0.0, 0))
        total = buggy + non_buggy
        distribution = pd.DataFrame(
            {
                "Class": [NEGATIVE_LABEL, POSITIVE_LABEL],
                "Modules": [non_buggy, buggy],
            }
        )

        class_cols = st.columns(3)
        class_cols[0].metric("Non-Buggy", f"{non_buggy:,}")
        class_cols[1].metric("Buggy", f"{buggy:,}")
        class_cols[2].metric(
            "Imbalance ratio",
            f"{non_buggy / buggy:.1f} : 1" if buggy else "—",
        )

        fig, ax = plt.subplots(figsize=(6.8, 3.4))
        bars = ax.bar(
            distribution["Class"],
            distribution["Modules"],
            color=[NAVY, ACCENT],
            width=0.55,
        )
        for bar, value in zip(bars, distribution["Modules"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(distribution["Modules"]) * 0.02,
                f"{value:,}\n({100 * value / total:.1f}%)" if total else f"{value:,}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#1F2933",
            )
        style_axes(ax)
        ax.set_title("Buggy vs Non-Buggy modules")
        ax.set_ylabel("Number of modules")
        ax.set_ylim(0, max(distribution["Modules"]) * 1.22 if total else 1)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        if report is not None:
            st.caption(
                f"After in-memory cleaning: {report.class_counts.get(POSITIVE_LABEL, 0):,} Buggy · "
                f"{report.class_counts.get(NEGATIVE_LABEL, 0):,} Non-Buggy. "
                "The raw file remains unchanged."
            )
    else:
        st.info("No target column in this dataset; class distribution is not available.")

    section_header(
        "Class-wise metric comparisons",
        "Box plots compare four representative metrics after cleaning. Outliers are hidden for readability.",
    )
    if TARGET_COLUMN in cleaned.columns:
        labelled = cleaned.copy()
        labelled["class"] = labelled[TARGET_COLUMN].map(
            {1: POSITIVE_LABEL, 0: NEGATIVE_LABEL}
        )
        key_features = [
            column for column in ("loc", "v", "e", "branchCount") if column in features
        ]
        if key_features:
            chart_columns = st.columns(2)
            for index, column in enumerate(key_features):
                with chart_columns[index % 2]:
                    fig, ax = plt.subplots(figsize=(6, 3.2))
                    sns.boxplot(
                        data=labelled,
                        x="class",
                        y=column,
                        hue="class",
                        order=[NEGATIVE_LABEL, POSITIVE_LABEL],
                        hue_order=[NEGATIVE_LABEL, POSITIVE_LABEL],
                        showfliers=False,
                        ax=ax,
                        palette=[NAVY, ACCENT],
                        legend=False,
                    )
                    style_axes(ax)
                    ax.set_title(f"{column} by class")
                    ax.set_xlabel("")
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
            st.caption(
                "These are descriptive comparisons, not causal evidence. Overlapping "
                "distributions help explain why perfect classification is not realistic."
            )
        else:
            st.info("None of the representative metrics are present in this dataset.")
    else:
        st.info("No target column in this dataset; class-wise charts are not available.")

with tab_visuals:
    section_header(
        "Feature correlation heatmap",
        "Pearson correlation between numeric software metrics. Correlation is not causation.",
    )
    numeric_features = [
        column for column in features if pd.api.types.is_numeric_dtype(cleaned[column])
    ]
    if len(numeric_features) >= 2:
        correlation = cleaned[numeric_features].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(
            correlation,
            cmap="RdBu_r",
            center=0,
            square=True,
            ax=ax,
            cbar_kws={"shrink": 0.8, "label": "Pearson r"},
            linewidths=0.3,
            linecolor=WHITE,
        )
        ax.set_title("Pearson correlation of software metrics")
        ax.tick_params(axis="x", rotation=90, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        pairs = []
        for i, first in enumerate(numeric_features):
            for second in numeric_features[i + 1 :]:
                value = correlation.loc[first, second]
                if pd.notna(value) and abs(value) >= 0.90:
                    pairs.append(
                        {"feature_a": first, "feature_b": second, "pearson_r": round(float(value), 4)}
                    )
        if pairs:
            with st.expander("Highly correlated pairs (|r| ≥ 0.90)"):
                st.dataframe(
                    pd.DataFrame(pairs).sort_values("pearson_r", ascending=False),
                    width="stretch",
                    hide_index=True,
                )
            st.caption(
                "Strongly correlated metrics can share model importance. This does not "
                "mean either metric causes defects."
            )
    else:
        st.info("At least two numeric feature columns are required for a correlation heatmap.")
