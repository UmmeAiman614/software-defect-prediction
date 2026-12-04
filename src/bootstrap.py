"""Reproducible first-run bootstrap for the Streamlit application.

A fresh Git clone intentionally excludes the raw CSV and trained binaries.
This module downloads the exact dataset, verifies its SHA-256, and generates
the model/evaluation artifacts with the existing offline pipeline when they
are missing. It never invents data or results, and it never retrains when all
required artifacts are already present.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

from .utils import (
    DATASET_DOWNLOAD_URL,
    EVALUATION_DIR,
    EVALUATION_RESULTS_PATH,
    ERROR_ANALYSIS_PATH,
    EXPECTED_DATASET_SHA256,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    RAW_DATASET_PATH,
    ensure_directories,
)

DOWNLOAD_TIMEOUT_SECONDS = 60
TRAIN_TIMEOUT_SECONDS = 900
CHUNK_SIZE = 1024 * 1024


class BootstrapError(RuntimeError):
    """Raised when the required dataset or artifacts cannot be prepared."""


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    """Human-friendly path, even when ARTIFACT paths are monkeypatched in tests."""
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _required_artifacts() -> list[Path]:
    """Files produced by ``python -m src.train`` and used by the app."""
    return [
        MODELS_DIR / "decision_tree.joblib",
        MODELS_DIR / "random_forest.joblib",
        MODEL_METADATA_PATH,
        EVALUATION_RESULTS_PATH,
        EVALUATION_DIR / "cleaning_report.json",
        EVALUATION_DIR / "eda_summary.json",
        EVALUATION_DIR / "feature_importance.csv",
        ERROR_ANALYSIS_PATH,
        FIGURES_DIR / "class_distribution.png",
        FIGURES_DIR / "correlation_heatmap.png",
        FIGURES_DIR / "feature_distributions.png",
        FIGURES_DIR / "class_comparisons.png",
        FIGURES_DIR / "confusion_matrix_decision_tree.png",
        FIGURES_DIR / "confusion_matrix_random_forest.png",
        FIGURES_DIR / "feature_importance.png",
        FIGURES_DIR / "model_comparison.png",
        FIGURES_DIR / "roc_curve.png",
    ]


def _download_dataset(destination: Path) -> str:
    """Download to a temporary file, verify the checksum, then atomically move."""
    ensure_directories()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.parent / f"{destination.name}.download"
    if temp_path.exists():
        temp_path.unlink()

    try:
        request = urllib.request.Request(
            DATASET_DOWNLOAD_URL, headers={"User-Agent": "CS-451-KC1-bootstrap/1.0"}
        )
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            with temp_path.open("wb") as handle:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    handle.write(chunk)
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        raise BootstrapError(
            f"Could not download the dataset from {DATASET_DOWNLOAD_URL}: {exc}"
        ) from exc

    digest = sha256_of(temp_path)
    if digest != EXPECTED_DATASET_SHA256:
        temp_path.unlink(missing_ok=True)
        raise BootstrapError(
            "Downloaded dataset failed SHA-256 verification "
            f"(got {digest}, expected {EXPECTED_DATASET_SHA256}). "
            "The file was discarded; no data was substituted."
        )

    os.replace(temp_path, destination)
    return digest


def ensure_dataset() -> dict[str, Any]:
    """Ensure the raw CSV exists and matches the recorded checksum."""
    ensure_directories()
    if RAW_DATASET_PATH.exists():
        digest = sha256_of(RAW_DATASET_PATH)
        if digest == EXPECTED_DATASET_SHA256:
            return {
                "status": "present",
                "path": str(RAW_DATASET_PATH),
                "sha256": digest,
            }
        return {
            "status": "corrupt",
            "path": str(RAW_DATASET_PATH),
            "sha256": digest,
            "expected_sha256": EXPECTED_DATASET_SHA256,
        }

    digest = _download_dataset(RAW_DATASET_PATH)
    return {
        "status": "downloaded",
        "path": str(RAW_DATASET_PATH),
        "sha256": digest,
    }


def ensure_models() -> dict[str, Any]:
    """Generate model/evaluation artifacts with the existing pipeline if missing."""
    missing = [_relative(path) for path in _required_artifacts() if not path.exists()]
    if not missing:
        return {"status": "present", "missing_before": []}

    if not RAW_DATASET_PATH.exists():
        raise BootstrapError(
            "Cannot train models because the raw dataset is missing. "
            "Run ensure_dataset() first."
        )

    try:
        completed = subprocess.run(
            [sys.executable, "-m", "src.train"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=TRAIN_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BootstrapError(
            f"Model generation exceeded {TRAIN_TIMEOUT_SECONDS} seconds and was stopped."
        ) from exc
    except Exception as exc:
        raise BootstrapError(f"Could not start model generation: {exc}") from exc

    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "").strip()[-2000:]
        raise BootstrapError(
            "Model generation failed. No results were fabricated.\n"
            f"Exit code: {completed.returncode}\n{tail}"
        )

    still_missing = [
        _relative(path) for path in _required_artifacts() if not path.exists()
    ]
    if still_missing:
        raise BootstrapError(
            "Training finished but required artifacts are still missing: "
            + ", ".join(still_missing)
        )

    return {
        "status": "generated",
        "missing_before": missing,
        "stdout_tail": (completed.stdout or "").strip()[-1000:],
    }


def ensure_ready() -> dict[str, Any]:
    """Prepare dataset and artifacts; always return a structured status."""
    result: dict[str, Any] = {"ok": False, "dataset": None, "models": None, "message": None}
    try:
        dataset = ensure_dataset()
        result["dataset"] = dataset
        if dataset["status"] == "corrupt":
            raise BootstrapError(
                f"Existing dataset has an unexpected SHA-256 ({dataset['sha256']}). "
                "It was left untouched. Remove or replace data/raw/kc1.csv with the "
                "verified source file, then restart the app."
            )
        result["models"] = ensure_models()
        result["ok"] = True
        return result
    except BootstrapError as exc:
        result["message"] = str(exc)
        return result
