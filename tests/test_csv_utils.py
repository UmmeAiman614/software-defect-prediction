"""Tests for safe uploaded-CSV handling and the bundled sample file."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.csv_utils import (  # noqa: E402
    CsvUploadError,
    SAMPLE_PREDICTION_PATH,
    read_csv_bytes,
    sample_prediction_csv_bytes,
)


def test_reads_utf8_bom_csv():
    raw = "\ufeffloc,v(g)\n1,2\n3,4\n".encode("utf-8")
    frame = read_csv_bytes(raw)
    assert list(frame.columns) == ["loc", "v(g)"]
    assert len(frame) == 2


def test_empty_upload_is_rejected():
    with pytest.raises(CsvUploadError, match="empty"):
        read_csv_bytes(b"")


def test_html_page_is_rejected():
    with pytest.raises(CsvUploadError, match="HTML"):
        read_csv_bytes(b"\n  <!doctype html><html><body>download failed</body></html>")


def test_non_utf8_upload_is_rejected():
    with pytest.raises(CsvUploadError, match="UTF-8"):
        read_csv_bytes(b"loc,v(g)\n1,\xff\n")


def test_header_only_csv_is_rejected():
    with pytest.raises(CsvUploadError):
        read_csv_bytes(b"loc,v(g)\n")


def test_bundled_sample_csv_is_real_and_readable():
    raw = sample_prediction_csv_bytes()
    assert raw is not None
    frame = pd.read_csv(io.BytesIO(raw))
    assert not frame.empty
    assert "module_id" in frame.columns
    assert len(frame.columns) == 22  # identifier + 21 metric columns


def test_sample_path_points_to_existing_file():
    assert SAMPLE_PREDICTION_PATH.exists()
