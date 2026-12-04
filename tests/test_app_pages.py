"""Smoke and interaction tests for all nine Streamlit pages.

The smoke test executes every page through ``AppTest``.  The interaction tests
upload genuine, valid and deliberately broken CSVs to the four upload-driven
pages, and they exercise the uploaded-data branch of Dataset Analysis.  They
require the saved model/evaluation artifacts (as the real app does) and are
skipped in a checkout where the offline pipeline has not run yet.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.prediction import MODEL_FILES  # noqa: E402
from src.utils import EVALUATION_RESULTS_PATH, MODEL_METADATA_PATH  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAGES = [PROJECT_ROOT / "app.py"] + sorted((PROJECT_ROOT / "pages").glob("*.py"))
SAMPLE_CSV = PROJECT_ROOT / "demo_data" / "batch_prediction_sample.csv"
TARGET_CSV = PROJECT_ROOT / "demo_data" / "sample_modules.csv"

UPLOAD_PAGE = PROJECT_ROOT / "pages" / "1_Dataset_Upload.py"
ANALYSIS_PAGE = PROJECT_ROOT / "pages" / "2_Dataset_Analysis.py"
PREDICTION_PAGE = PROJECT_ROOT / "pages" / "4_Bug_Prediction.py"
RISK_PAGE = PROJECT_ROOT / "pages" / "5_Risk_Analysis.py"
PRIORITY_PAGE = PROJECT_ROOT / "pages" / "8_Testing_Priority.py"
PREDICTION_PAGES = [PREDICTION_PAGE, RISK_PAGE, PRIORITY_PAGE]

ARTIFACTS_READY = (
    all(path.exists() for path in MODEL_FILES.values())
    and MODEL_METADATA_PATH.exists()
    and EVALUATION_RESULTS_PATH.exists()
)

pytestmark = pytest.mark.skipif(
    not ARTIFACTS_READY,
    reason="Saved model/evaluation artifacts are required for page tests.",
)

MISSING_COLUMNS_CSV = b"loc,v(g)\n1,2\n"
HEADER_ONLY_CSV = b"loc,v(g)\n"


def _run(page: Path) -> AppTest:
    at = AppTest.from_file(str(page), default_timeout=120)
    at.run()
    assert not at.exception, [getattr(item, "value", item) for item in at.exception]
    return at


def _upload(page: Path, content: bytes, filename: str = "upload.csv") -> AppTest:
    at = _run(page)
    assert at.file_uploader, f"{page.name} should render a file uploader"
    at.file_uploader[0].upload(filename, content, "text/csv").run()
    assert not at.exception, [getattr(item, "value", item) for item in at.exception]
    return at


def _error_text(at: AppTest) -> str:
    return " ".join(str(getattr(item, "value", item)) for item in at.error)


def _metric_values(at: AppTest) -> dict[str, str]:
    return {str(metric.label): str(metric.value) for metric in at.metric}


@pytest.mark.parametrize("page", PAGES, ids=[path.name for path in PAGES])
def test_page_runs_without_exception(page: Path):
    _run(page)


def test_home_statistics_match_saved_artifacts():
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    results = json.loads(EVALUATION_RESULTS_PATH.read_text(encoding="utf-8"))
    at = _run(PROJECT_ROOT / "app.py")
    metrics = _metric_values(at)

    assert metrics["Raw modules"] == f"{metadata['dataset']['rows_raw']:,}"
    assert metrics["Clean modules"] == f"{metadata['dataset']['rows_cleaned']:,}"
    assert metrics["Software metrics"] == f"{metadata['dataset']['n_features']:,}"
    assert metrics["Held-out test modules"] == f"{metadata['dataset']['test_rows']:,}"
    assert metrics["Buggy modules (clean)"] == f"{metadata['dataset']['class_counts']['Buggy']:,}"
    assert metrics["Non-Buggy modules (clean)"] == (
        f"{metadata['dataset']['class_counts']['Non-Buggy']:,}"
    )
    assert metrics["RF held-out F1"] == (
        f"{results['models']['random_forest']['f1']:.3f}"
    )


def test_upload_page_accepts_bundled_sample():
    at = _upload(UPLOAD_PAGE, SAMPLE_CSV.read_bytes())
    assert not at.error
    assert any("Valid dataset" in str(item.value) for item in at.success)
    assert _metric_values(at)["Modules"] == "20"


def test_upload_page_rejects_target_column():
    at = _upload(UPLOAD_PAGE, TARGET_CSV.read_bytes())
    assert "target label" in _error_text(at)


def test_upload_page_rejects_malformed_csv():
    at = _upload(UPLOAD_PAGE, b"<!doctype html><html>not a csv</html>")
    assert "HTML" in _error_text(at)


def test_upload_page_rejects_header_only_csv():
    at = _upload(UPLOAD_PAGE, HEADER_ONLY_CSV)
    assert "no data rows" in _error_text(at)


@pytest.mark.parametrize(
    "page", PREDICTION_PAGES, ids=[path.name for path in PREDICTION_PAGES]
)
def test_prediction_pages_accept_bundled_sample(page: Path):
    at = _upload(page, SAMPLE_CSV.read_bytes())
    assert not at.error
    metrics = _metric_values(at)
    if page == PREDICTION_PAGE:
        assert metrics["Modules scored"] == "20"
        assert any("Scored 20 modules" in str(item.value) for item in at.success)
    elif page == RISK_PAGE:
        assert metrics["Modules analysed"] == "20"
    else:
        assert metrics["Modules in queue"] == "20"


@pytest.mark.parametrize(
    "page", PREDICTION_PAGES, ids=[path.name for path in PREDICTION_PAGES]
)
def test_prediction_pages_reject_missing_columns(page: Path):
    at = _upload(page, MISSING_COLUMNS_CSV)
    assert "Missing required metric" in _error_text(at)


@pytest.mark.parametrize(
    "page", PREDICTION_PAGES, ids=[path.name for path in PREDICTION_PAGES]
)
def test_prediction_pages_reject_empty_csv(page: Path):
    at = _upload(page, b"")
    assert "empty" in _error_text(at).lower()


def test_prediction_page_warns_about_negative_metrics():
    sample = pd.read_csv(SAMPLE_CSV)
    sample.loc[0, "loc"] = -10
    at = _upload(PREDICTION_PAGE, sample.to_csv(index=False).encode("utf-8"))
    assert any("Negative metric value" in str(item.value) for item in at.warning)


def test_dataset_analysis_handles_uploaded_csv_without_target():
    at = _run(ANALYSIS_PAGE)
    at.session_state["analysis_frame"] = pd.read_csv(SAMPLE_CSV).head(8)
    at.session_state["analysis_source_name"] = "unit-test upload"
    at.radio[0].set_value("Uploaded CSV").run()
    assert not at.exception
    assert not at.error
    assert any("No `defects` column" in str(item.value) for item in at.info)
    assert _metric_values(at)["Rows"] == "8"


def test_dataset_analysis_rejects_empty_uploaded_frame():
    at = _run(ANALYSIS_PAGE)
    at.session_state["analysis_frame"] = pd.DataFrame()
    at.radio[0].set_value("Uploaded CSV").run()
    assert not at.exception
    assert "empty" in _error_text(at).lower()
