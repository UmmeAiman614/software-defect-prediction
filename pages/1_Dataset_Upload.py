"""Page 1 - Upload and validate a software-metrics CSV."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.csv_utils import CsvUploadError, read_csv_bytes, sample_prediction_csv_bytes  # noqa: E402
from src.prediction import load_feature_names, validate_prediction_data  # noqa: E402
from src.ui import (  # noqa: E402
    apply_theme,
    empty_state,
    page_guide,
    page_header,
    render_sidebar,
    section_header,
)
from src.utils import MODEL_METADATA_PATH, RAW_DATASET_PATH  # noqa: E402

st.set_page_config(page_title="Dataset Upload", page_icon="📤", layout="wide")
apply_theme()
require_ready()
render_sidebar()

page_header(
    "Dataset Upload & Validation",
    "Upload a CSV of software metrics and check that it is ready for prediction.",
    icon="📤",
)

page_guide(
    "This page checks your file before the model uses it. A valid file needs the "
    "same 21 numeric metric columns that were used during training.",
    [
        "Download the sample or choose your CSV",
        "Wait for the green “Valid dataset” message",
        "Open Bug Prediction or Dataset Analysis",
    ],
)

try:
    features = load_feature_names()
except Exception as exc:  # metadata should exist after require_ready
    st.error(f"Could not load feature names: {exc}")
    st.stop()

section_header(
    "Before you upload",
    "Use numeric values only. Extra columns such as module_id are ignored by the model.",
)
with st.expander("Required columns (exact names) and a downloadable example", expanded=False):
    st.code(", ".join(features))
    sample_bytes = sample_prediction_csv_bytes()
    if sample_bytes is not None:
        st.download_button(
            "⬇️ Download sample metrics CSV",
            data=sample_bytes,
            file_name="sample_prediction_modules.csv",
            mime="text/csv",
            help="A genuine KC1-derived example with module identifiers and 21 metric columns.",
        )
        st.caption(
            "The sample contains the same 21 feature columns the model expects. "
            "You can upload it directly on the Bug Prediction, Risk Analysis or "
            "Testing Priority pages."
        )
    else:
        st.caption("The bundled sample file is not available in this checkout.")

uploaded = st.file_uploader(
    "Choose a CSV file",
    type=["csv"],
    accept_multiple_files=False,
    help="Plain UTF-8 CSV, up to 25 MB. Do not upload the KC1 file with the `defects` target column.",
)

with st.expander("Advanced options", expanded=False):
    strict = st.checkbox(
        "Reject missing values (strict validation)",
        value=True,
        help="If disabled, the saved model pipeline applies median imputation learned from training data.",
    )
    show_raw = st.checkbox("Show a raw preview if validation fails", value=True)

if uploaded is None:
    empty_state(
        "No file uploaded yet",
        "Upload a metrics CSV above, or load the bundled NASA KC1 dataset below "
        "to explore the real project data.",
        icon="📄",
    )
else:
    raw_bytes = b""
    try:
        raw_bytes = uploaded.getvalue()
        st.info(f"File: **{uploaded.name}** · {uploaded.size:,} bytes")
        frame = read_csv_bytes(raw_bytes)
        checked, warnings = validate_prediction_data(
            frame, features, strict_missing=strict
        )

        st.success(
            f"✅ Valid dataset: {len(checked)} modules × {len(checked.columns)} features."
        )
        summary = st.columns(4)
        summary[0].metric("Modules", f"{len(frame):,}")
        summary[1].metric("Required features", f"{len(features)}")
        summary[2].metric("Missing cells", f"{int(checked.isna().sum().sum()):,}")
        summary[3].metric("File size", f"{uploaded.size / 1024:.1f} KB")

        for warning in warnings:
            st.warning(warning)

        extra_columns = [column for column in frame.columns if column not in features]
        if extra_columns:
            st.caption(
                "Extra columns kept for display only (not used as features): "
                + ", ".join(f"`{column}`" for column in extra_columns)
            )

        st.session_state["uploaded_prediction_frame"] = frame
        st.session_state["uploaded_prediction_name"] = uploaded.name
        # Make the uploaded table available to Dataset Analysis as well.
        st.session_state["analysis_frame"] = frame.copy()
        st.session_state["analysis_source_name"] = uploaded.name

        section_header("Preview", "The first 10 rows of the uploaded file.")
        st.dataframe(frame.head(10), width="stretch")

        missing = checked.isna().sum().reset_index(name="missing_count")
        missing = missing[missing["missing_count"] > 0].sort_values(
            "missing_count", ascending=False
        )
        if missing.empty:
            st.caption("No missing metric values were found.")
        else:
            with st.expander("Missing value details", expanded=True):
                st.dataframe(missing, width="stretch", hide_index=True)

        st.info(
            "Next: open **Dataset Analysis** to inspect this file, or **Bug Prediction** "
            "to score it with the saved Random Forest pipeline."
        )
    except (CsvUploadError, ValueError) as exc:
        st.error(f"**Validation failed:** {exc}")
        st.info(
            "Fix the issue above and re-upload. Common problems: wrong file type, "
            "missing metric columns, text in numeric columns, empty cells, or the "
            "target column `defects` being present."
        )
        if show_raw and raw_bytes:
            try:
                preview = pd.read_csv(io.BytesIO(raw_bytes), nrows=5)
                st.dataframe(preview, width="stretch")
            except Exception:
                st.caption("A raw preview could not be rendered for this file.")
    except Exception as exc:
        st.error(f"**Unexpected error while reading the file:** {exc}")
        st.info("Try re-exporting the file as a UTF-8 CSV and upload it again.")

st.divider()
section_header(
    "Bundled dataset",
    "Load the verified NASA KC1 file to explore the real project data without uploading anything.",
)
if st.button("Load bundled NASA KC1 dataset for analysis"):
    if RAW_DATASET_PATH.exists():
        bundled = pd.read_csv(RAW_DATASET_PATH)
        st.session_state["analysis_frame"] = bundled
        st.session_state["analysis_source_name"] = "Bundled NASA KC1 (raw)"
        st.success(f"Loaded {len(bundled):,} real KC1 rows from `data/raw/kc1.csv`.")
        st.caption("Open **Dataset Analysis** from the sidebar to inspect this dataset.")
    else:
        st.error("Bundled dataset not found. Check `data/raw/kc1.csv`.")

st.caption(
    f"Expected feature metadata: `{MODEL_METADATA_PATH.name}`. "
    "The app never retrains models during upload or prediction."
)
