"""Tests for Face Landmarker model validation and checksum handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from roboscope.model_manager import (
    MODEL_SHA256,
    compute_sha256,
    ensure_model_exists,
)


def test_missing_model_without_autodownload_raises(tmp_path: Path) -> None:
    missing = tmp_path / "missing.task"
    with pytest.raises(FileNotFoundError, match="not found"):
        ensure_model_exists(missing, auto_download=False)


def test_existing_model_checksum_verification(tmp_path: Path) -> None:
    fake_model = tmp_path / "face_landmarker.task"
    fake_model.write_bytes(b"corrupted-bytes")

    assert compute_sha256(fake_model) != MODEL_SHA256
    assert ensure_model_exists(fake_model, verify_checksum=False) == fake_model

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ensure_model_exists(fake_model, verify_checksum=True)

