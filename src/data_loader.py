"""Loading and structural validation of the NASA KC1 defect dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import TARGET_COLUMN, RAW_DATASET_PATH


class DatasetError(ValueError):
    """Raised when a supplied dataset cannot be used safely."""


def load_raw_data(path: Path | str = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load the primary KC1 CSV without modifying it.

    Raises
    ------
    DatasetError
        If the file does not exist, is empty, or is not a readable CSV.
    """
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"Dataset file not found: {path}")
    if path.stat().st_size == 0:
        raise DatasetError(f"Dataset file is empty: {path}")

    # Detect HTML error pages before parsing (they can otherwise produce an
    # empty or one-column frame with a misleading error).
    with path.open("rb") as handle:
        head = handle.read(1024).decode("utf-8", errors="ignore").lower()
    if "<!doctype" in head or "<html" in head:
        raise DatasetError(
            f"'{path}' looks like an HTML page (possibly a download error), "
            "not a CSV dataset. Re-download the dataset."
        )

    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # pandas can raise several parser errors
        raise DatasetError(f"Could not parse '{path}' as CSV: {exc}") from exc

    if frame.empty:
        raise DatasetError(f"Dataset contains no rows: {path}")
    if frame.shape[1] < 2:
        raise DatasetError(f"Dataset must contain features and a target column: {path}")

    # Guard against an HTML error page being saved with a .csv extension.
    first_column = str(frame.columns[0]).lower()
    if first_column.startswith("<!doctype") or "html" in first_column:
        raise DatasetError(
            f"'{path}' looks like an HTML page, not a CSV dataset. "
            "Re-download the dataset."
        )

    return frame


def inspect_dataset(frame: pd.DataFrame) -> dict:
    """Return a structured overview of the dataset (no mutation)."""
    info: dict = {
        "shape": {"rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
        "columns": list(frame.columns),
        "dtypes": {col: str(dtype) for col, dtype in frame.dtypes.items()},
        "missing_values": {
            col: int(count) for col, count in frame.isna().sum().items() if count > 0
        },
        "duplicate_rows": int(frame.duplicated().sum()),
        "memory_bytes": int(frame.memory_usage(deep=True).sum()),
    }

    if TARGET_COLUMN in frame.columns:
        series = frame[TARGET_COLUMN]
        info["target_column"] = TARGET_COLUMN
        info["target_dtype"] = str(series.dtype)
        info["target_value_counts"] = {
            str(k): int(v) for k, v in series.value_counts(dropna=False).items()
        }
    else:
        info["target_column"] = None
        info["warning"] = (
            f"Expected target column '{TARGET_COLUMN}' not found in dataset."
        )
    return info


def find_index_like_column(frame: pd.DataFrame) -> str | None:
    """Return any obvious row-index/identifier column, or ``None``.

    A column is considered index-like only when it is monotonically increasing
    with unique integer values starting at 0 or 1.  The real KC1 'loc' column
    is a software metric (lines of code) and is deliberately not matched here.
    """
    for column in frame.columns:
        series = pd.to_numeric(frame[column], errors="coerce")
        if series.isna().any():
            continue
        values = series.tolist()
        if all(float(v).is_integer() for v in values):
            ints = [int(v) for v in values]
            if ints[0] in (0, 1) and ints == list(range(ints[0], ints[0] + len(ints))):
                return column
    return None


def summarise_target(frame: pd.DataFrame) -> dict:
    """Compute target class counts and imbalance ratio for the raw target."""
    if TARGET_COLUMN not in frame.columns:
        raise DatasetError(f"Target column '{TARGET_COLUMN}' is missing.")
    counts = frame[TARGET_COLUMN].astype(str).str.strip().str.lower().value_counts()
    n_positive = int(counts.get("true", 0) + counts.get("1", 0))
    n_negative = int(counts.get("false", 0) + counts.get("0", 0))
    total = n_positive + n_negative
    return {
        "positive_raw": n_positive,
        "negative_raw": n_negative,
        "total_recognised": total,
        "positive_fraction": round(n_positive / total, 6) if total else 0.0,
        "imbalance_ratio_negative_to_positive": (
            round(n_negative / n_positive, 4) if n_positive else None
        ),
    }
