"""Tests for the reproducible first-run dataset/model bootstrap."""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # noqa: E402

from src import bootstrap  # noqa: E402
from src.bootstrap import BootstrapError, ensure_dataset, ensure_models, ensure_ready, sha256_of  # noqa: E402
from src.utils import EXPECTED_DATASET_SHA256  # noqa: E402


class _Response(io.BytesIO):
    """Minimal urlopen response supporting the context-manager protocol."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


def _patch_paths(monkeypatch, tmp_path: Path, csv_bytes: bytes):
    raw = tmp_path / "raw" / "kc1.csv"
    model = tmp_path / "models" / "random_forest.joblib"
    monkeypatch.setattr(bootstrap, "RAW_DATASET_PATH", raw)
    monkeypatch.setattr(bootstrap, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(bootstrap, "MODEL_METADATA_PATH", tmp_path / "models" / "model_metadata.json")
    monkeypatch.setattr(bootstrap, "EVALUATION_DIR", tmp_path / "reports")
    monkeypatch.setattr(bootstrap, "EVALUATION_RESULTS_PATH", tmp_path / "reports" / "evaluation_results.json")
    monkeypatch.setattr(bootstrap, "ERROR_ANALYSIS_PATH", tmp_path / "reports" / "error_analysis.csv")
    monkeypatch.setattr(bootstrap, "FIGURES_DIR", tmp_path / "reports" / "figures")
    monkeypatch.setattr(bootstrap, "PROJECT_ROOT", tmp_path)
    return raw, model, csv_bytes


def _good_csv_bytes() -> bytes:
    source = Path(__file__).resolve().parent.parent / "data" / "raw" / "kc1.csv"
    return source.read_bytes()


def test_sha256_matches_recorded_value():
    source = Path(__file__).resolve().parent.parent / "data" / "raw" / "kc1.csv"
    assert sha256_of(source) == EXPECTED_DATASET_SHA256


def test_existing_verified_dataset_is_not_downloaded(monkeypatch, tmp_path):
    raw, _, data = _patch_paths(monkeypatch, tmp_path, _good_csv_bytes())
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(data)

    def fail(*args, **kwargs):
        raise AssertionError("urlopen must not be called for a verified local file")

    monkeypatch.setattr(bootstrap.urllib.request, "urlopen", fail)
    status = ensure_dataset()
    assert status["status"] == "present"
    assert status["sha256"] == EXPECTED_DATASET_SHA256


def test_missing_dataset_is_downloaded_and_verified(monkeypatch, tmp_path):
    raw, _, data = _patch_paths(monkeypatch, tmp_path, _good_csv_bytes())

    def fake_urlopen(request, timeout):
        assert "kc1.csv" in request.full_url
        return _Response(data)

    monkeypatch.setattr(bootstrap.urllib.request, "urlopen", fake_urlopen)
    status = ensure_dataset()
    assert status["status"] == "downloaded"
    assert raw.read_bytes() == data
    assert not (raw.parent / "kc1.csv.download").exists()


def test_checksum_mismatch_discards_download(monkeypatch, tmp_path):
    raw, _, _ = _patch_paths(monkeypatch, tmp_path, b"not the dataset\n")
    monkeypatch.setattr(bootstrap.urllib.request, "urlopen", lambda *a, **k: _Response(b"not the dataset\n"))
    with pytest.raises(BootstrapError, match="SHA-256 verification"):
        ensure_dataset()
    assert not raw.exists()
    assert not (raw.parent / "kc1.csv.download").exists()


def test_corrupt_local_dataset_is_reported_not_overwritten(monkeypatch, tmp_path):
    raw, _, _ = _patch_paths(monkeypatch, tmp_path, b"")
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(b"corrupted locally stored copy\n")
    monkeypatch.setattr(bootstrap.urllib.request, "urlopen", lambda *a, **k: pytest.fail("no redownload"))
    status = ensure_dataset()
    assert status["status"] == "corrupt"
    assert raw.read_bytes() == b"corrupted locally stored copy\n"

    ready = ensure_ready()
    assert ready["ok"] is False
    assert "unexpected SHA-256" in ready["message"]
    assert raw.read_bytes() == b"corrupted locally stored copy\n"


def test_network_failure_is_reported(monkeypatch, tmp_path):
    raw, _, _ = _patch_paths(monkeypatch, tmp_path, b"")

    def fail(*args, **kwargs):
        raise OSError("network is unavailable")

    monkeypatch.setattr(bootstrap.urllib.request, "urlopen", fail)
    with pytest.raises(BootstrapError, match="Could not download"):
        ensure_dataset()
    assert not raw.exists()


def test_models_are_not_regenerated_when_present(monkeypatch, tmp_path):
    _, _, _ = _patch_paths(monkeypatch, tmp_path, _good_csv_bytes())
    for artifact in bootstrap._required_artifacts():
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"existing")

    def fail(*args, **kwargs):
        raise AssertionError("training must not run when artifacts exist")

    monkeypatch.setattr(bootstrap.subprocess, "run", fail)
    status = ensure_models()
    assert status == {"status": "present", "missing_before": []}


def test_missing_models_are_generated_by_real_train_command(monkeypatch, tmp_path):
    _, _, _ = _patch_paths(monkeypatch, tmp_path, _good_csv_bytes())
    raw = bootstrap.RAW_DATASET_PATH
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(_good_csv_bytes())
    calls = []

    def fake_run(command, cwd, capture_output, text, timeout, check):
        calls.append((command, cwd, timeout))
        for artifact in bootstrap._required_artifacts():
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"generated")
        return subprocess.CompletedProcess(command, 0, "trained\n", "")

    monkeypatch.setattr(bootstrap.subprocess, "run", fake_run)
    status = ensure_models()
    assert status["status"] == "generated"
    assert status["missing_before"]
    assert calls[0][0] == [sys.executable, "-m", "src.train"]
    assert calls[0][1] == str(tmp_path)


def test_failed_training_does_not_fabricate_artifacts(monkeypatch, tmp_path):
    _, _, _ = _patch_paths(monkeypatch, tmp_path, _good_csv_bytes())
    raw = bootstrap.RAW_DATASET_PATH
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(_good_csv_bytes())
    monkeypatch.setattr(
        bootstrap.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 2, "", "training error occurred"),
    )
    with pytest.raises(BootstrapError, match="No results were fabricated"):
        ensure_models()
    assert not (tmp_path / "models" / "random_forest.joblib").exists()
