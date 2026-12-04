"""Safe, consistent CSV reading for Streamlit uploads.

Streamlit gives uploaded files as byte streams.  Reading them through one
helper keeps error messages understandable and prevents an HTML error page,
an empty download, or a non-UTF-8 file from reaching the model as if it were a
valid metrics table.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .utils import PROJECT_ROOT

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB is far above the KC1 use case.
SAMPLE_PREDICTION_PATH = PROJECT_ROOT / "demo_data" / "batch_prediction_sample.csv"


class CsvUploadError(ValueError):
    """Raised when an uploaded file cannot be interpreted as a usable CSV."""


def read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Decode and parse uploaded CSV bytes with beginner-friendly errors."""
    if not raw_bytes:
        raise CsvUploadError("The uploaded file is empty.")

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise CsvUploadError(
            f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB. "
            "Upload a smaller CSV."
        )

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CsvUploadError(
            "The file is not UTF-8 text. Export it as a plain UTF-8 CSV file."
        ) from exc

    sample = text[:1024].lstrip("\ufeff \t\r\n").lower()
    if "<!doctype" in sample or "<html" in sample:
        raise CsvUploadError(
            "This looks like an HTML page (possibly a failed download), not a CSV file."
        )

    try:
        frame = pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError as exc:
        raise CsvUploadError("The CSV contains no header or data rows.") from exc
    except pd.errors.ParserError as exc:
        raise CsvUploadError(f"Could not parse the CSV: {exc}") from exc
    except Exception as exc:  # pandas can raise several parser/encoding errors
        raise CsvUploadError(f"Could not read the CSV: {exc}") from exc

    if frame.empty:
        raise CsvUploadError("The CSV contains a header but no data rows.")
    if frame.shape[1] < 1:
        raise CsvUploadError("The CSV does not contain any columns.")
    return frame


def read_uploaded_file(uploaded) -> pd.DataFrame:
    """Read a Streamlit ``UploadedFile`` through :func:`read_csv_bytes`."""
    if uploaded is None:
        raise CsvUploadError("No file was uploaded.")
    if getattr(uploaded, "size", 0) == 0:
        raise CsvUploadError("The uploaded file is empty.")
    if hasattr(uploaded, "getvalue"):
        raw_bytes = uploaded.getvalue()
    else:
        raw_bytes = uploaded.read()
    return read_csv_bytes(raw_bytes)


def sample_prediction_csv_bytes(path: Path | None = None) -> bytes | None:
    """Return the bundled genuine demo CSV bytes, or ``None`` if unavailable."""
    sample_path = Path(path) if path is not None else SAMPLE_PREDICTION_PATH
    if not sample_path.exists():
        return None
    return sample_path.read_bytes()
