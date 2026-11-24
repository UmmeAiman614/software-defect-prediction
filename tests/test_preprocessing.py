"""Tests for data loading and preprocessing (Phase 4)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import DatasetError, find_index_like_column, load_raw_data  # noqa: E402
from src.preprocessing import (  # noqa: E402
    clean_dataset,
    get_feature_columns,
    normalise_target,
    split_data,
)
from src.utils import POSITIVE_LABEL, RAW_DATASET_PATH, TARGET_COLUMN  # noqa: E402


def test_load_real_dataset():
    frame = load_raw_data()
    assert frame.shape[0] > 2000
    assert TARGET_COLUMN in frame.columns
    assert len(get_feature_columns(frame)) == 21


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        load_raw_data(tmp_path / "does_not_exist.csv")


def test_load_empty_file_raises(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(DatasetError, match="empty"):
        load_raw_data(empty)


def test_html_page_raises(tmp_path):
    html = tmp_path / "error.csv"
    html.write_text("<!DOCTYPE html><html><body>404 Not Found</body></html>")
    with pytest.raises(DatasetError, match="CSV|parse"):
        load_raw_data(html)


def test_target_normalisation():
    raw = pd.Series(["true", "false", "TRUE", " False ", "yes", "no", "?"])
    mapped = normalise_target(raw)
    assert mapped.iloc[0] == 1
    assert mapped.iloc[1] == 0
    assert mapped.iloc[2] == 1
    assert mapped.iloc[3] == 0
    assert mapped.iloc[4] == 1
    assert mapped.iloc[5] == 0
    assert pd.isna(mapped.iloc[6])


def test_clean_dataset_removes_duplicates_and_normalises():
    frame = pd.DataFrame(
        {
            "loc": [10, 10, 20, np.nan],
            "v(g)": [2, 2, 3, 4],
            TARGET_COLUMN: ["true", "true", "false", "bad"],
        }
    )
    cleaned, report = clean_dataset(frame)
    assert cleaned.shape[0] == 2
    assert report.dropped_duplicate_rows == 1
    assert report.dropped_invalid_target_rows == 1
    assert set(cleaned[TARGET_COLUMN].unique()) <= {0, 1}
    assert report.class_counts[POSITIVE_LABEL] == 1
    assert report.class_counts["Non-Buggy"] == 1


def test_no_index_like_feature_in_kc1():
    frame = load_raw_data()
    assert find_index_like_column(frame) is None


def test_stratified_split_preserves_ratio():
    frame, _ = clean_dataset(load_raw_data())
    X_train, X_test, y_train, y_test = split_data(frame, random_state=42)
    assert len(X_train) + len(X_test) == len(frame)
    assert abs(y_train.mean() - y_test.mean()) < 0.02
    assert TARGET_COLUMN not in X_train.columns
