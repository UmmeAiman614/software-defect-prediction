"""Shared constants, paths and small helpers for the defect-prediction project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EVALUATION_DIR = REPORTS_DIR / "evaluation"

RAW_DATASET_PATH = RAW_DATA_DIR / "kc1.csv"
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "kc1_processed.csv"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_RESULTS_PATH = EVALUATION_DIR / "evaluation_results.json"
ERROR_ANALYSIS_PATH = REPORTS_DIR / "error_analysis.csv"

# Verified source of the primary dataset (see data/README.md).
DATASET_DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/ApoorvaKrisna/"
    "NASA-promise-dataset-repository/main/kc1.csv"
)
EXPECTED_DATASET_SHA256 = (
    "bdc2221d5490243bd033baaf35a1a906a460cd88a54444dfe8be92aba430e798"
)

# --------------------------------------------------------------------------- #
# Dataset / model constants
# --------------------------------------------------------------------------- #
TARGET_COLUMN = "defects"
POSITIVE_LABEL = "Buggy"
NEGATIVE_LABEL = "Non-Buggy"
RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Mapping used for the raw CSV target (values are lower-case strings).
RAW_TARGET_MAP = {
    "true": 1,
    "false": 0,
    "1": 1,
    "0": 0,
    "yes": 1,
    "no": 0,
    "y": 1,
    "n": 0,
}

# Initial (proposed) risk thresholds.  They are configurable at runtime and
# may only be tuned on validation/CV data - never on the final test set.
DEFAULT_RISK_THRESHOLDS: dict[str, float] = {
    "medium_low": 0.30,   # probability >= this value -> at least Medium
    "high_boundary": 0.60,  # probability > this value -> High
}

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def ensure_directories() -> None:
    """Create all output directories if they do not exist yet."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        EVALUATION_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def save_json(data: Any, path: Path) -> None:
    """Write JSON with indentation, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)


def load_json(path: Path) -> Any:
    """Read a JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def map_label(value: int | bool) -> str:
    """Map a binary prediction (1/0) to a human-readable class name."""
    return POSITIVE_LABEL if int(value) == 1 else NEGATIVE_LABEL
