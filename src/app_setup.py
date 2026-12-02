"""Streamlit-facing one-time setup for a fresh deployment.

This wrapper caches the bootstrap result for the server process, so a page
rerun or navigation to another page never triggers a second download or an
unnecessary retraining run.
"""

from __future__ import annotations

import streamlit as st

from .bootstrap import ensure_ready
from .utils import DATASET_DOWNLOAD_URL, EXPECTED_DATASET_SHA256


@st.cache_resource(show_spinner="Preparing dataset and model artifacts…")
def _cached_ready():
    """Run the real bootstrap at most once per Streamlit server process."""
    return ensure_ready()


def require_ready() -> dict:
    """Ensure dataset and saved models exist; stop with clear errors otherwise."""
    status = _cached_ready()
    if not status.get("ok"):
        st.error("Application setup failed. No synthetic data or fabricated results were used.")
        with st.expander("Setup error", expanded=True):
            st.code(status.get("message") or "Unknown bootstrap failure.")
        with st.expander("Manual recovery"):
            st.markdown(
                f"""
                ```bash
                mkdir -p data/raw
                curl -sSL {DATASET_DOWNLOAD_URL} -o data/raw/kc1.csv
                sha256sum data/raw/kc1.csv
                # expected: {EXPECTED_DATASET_SHA256}
                python -m src.train
                ```
                """
            )
            st.caption(
                "Check your internet connection if the download failed. If the "
                "SHA-256 does not match, keep the file untouched and obtain the "
                "verified source CSV before restarting."
            )
        st.stop()
    return status
