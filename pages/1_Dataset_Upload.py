"""Page 1 - Upload and validate a software-metrics CSV."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app_setup import require_ready  # noqa: E402
from src.prediction import load_feature_names, validate_prediction_data  # noqa: E402
from src.utils import RAW_DATASET_PATH  # noqa: E402

st.set_page_config(page_title="Dataset Upload", page_icon="📤", layout="wide")
require_ready()
st.title("📤 Dataset Upload & Validation")
st.write(
    "Upload a CSV of software metrics. The file must contain the same "
    "metric columns used when the models were trained. The target column "
    "`defects` is not accepted for prediction."
)

features = load_feature_names() if (Path(__file__).resolve().parent.parent / "models" / "model_metadata.json").exists() else []

with st.expander("Required columns (exact names)"):
    st.code(", ".join(features) if features else "Run training first to record feature names.")

uploaded = st.file_uploader("Choose a CSV file", type=["csv"], accept_multiple_files=False)

col1, col2 = st.columns(2)
with col1:
    strict = st.checkbox(
        "Reject missing values (strict validation)",
        value=True,
        help="If disabled, the model pipeline applies median imputation learned from training data.",
    )
with col2:
    st.write("")
    show_raw = st.checkbox("Show raw preview even if validation fails", value=True)

if uploaded is not None:
    st.info(f"File: **{uploaded.name}** · {uploaded.size:,} bytes")
    try:
        if uploaded.size == 0:
            raise ValueError("The uploaded file is empty.")

        raw_bytes = uploaded.read()
        try:
            text_sample = raw_bytes[:512].decode("utf-8").lower()
        except UnicodeDecodeError as exc:
            raise ValueError(
                "The file is not UTF-8 text. Export it as a plain CSV file."
            ) from exc
        if "<!doctype" in text_sample or "<html" in text_sample:
            raise ValueError(
                "This looks like an HTML page (possibly a download error), not a CSV file."
            )

        frame = pd.read_csv(io.BytesIO(raw_bytes))
        if frame.empty:
            raise ValueError("The CSV contains a header but no data rows.")

        checked, warnings = validate_prediction_data(
            frame, features, strict_missing=strict
        )
        st.success(
            f"✅ Valid dataset: {len(checked)} modules × {len(checked.columns)} features."
        )
        for warning in warnings:
            st.warning(warning)

        st.session_state["uploaded_prediction_frame"] = frame
        st.session_state["uploaded_prediction_name"] = uploaded.name
        st.subheader("Preview")
        st.dataframe(frame.head(10), width="stretch")
        st.caption(
            f"Shape: {frame.shape[0]} rows × {frame.shape[1]} columns · "
            f"Missing cells: {int(frame.isna().sum().sum())}"
        )
    except Exception as exc:
        st.error(f"**Validation failed:** {exc}")
        st.info(
            "Fix the issue above and re-upload. Common problems: wrong file type, "
            "missing metric columns, text in numeric columns, or empty cells."
        )
        if show_raw:
            try:
                st.dataframe(pd.read_csv(io.BytesIO(raw_bytes)).head(5), width="stretch")
            except Exception:
                pass
else:
    st.info("No file uploaded yet. You can also use the bundled dataset below.")

if st.button("Load bundled NASA KC1 dataset for analysis"):
    if RAW_DATASET_PATH.exists():
        bundled = pd.read_csv(RAW_DATASET_PATH)
        st.session_state["analysis_frame"] = bundled
        st.success(f"Loaded {len(bundled)} real KC1 rows from data/raw/kc1.csv.")
    else:
        st.error("Bundled dataset not found. Check data/raw/kc1.csv.")
