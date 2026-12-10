"""Model management and SHA-256 verification for MediaPipe Face Landmarker."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
MAX_MODEL_BYTES = 10 * 1024 * 1024


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 checksum for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model_exists(
    model_path: Path,
    *,
    auto_download: bool = False,
    verify_checksum: bool = False,
) -> Path:
    """Validate that a Face Landmarker model exists locally, optionally downloading it."""
    model_path = Path(model_path)
    if model_path.is_file():
        if verify_checksum:
            actual = compute_sha256(model_path)
            if actual != MODEL_SHA256:
                raise RuntimeError(
                    f"Model checksum mismatch at {model_path}: expected {MODEL_SHA256}, got {actual}"
                )
        return model_path

    if not auto_download:
        raise FileNotFoundError(
            f"Face Landmarker model not found at '{model_path}'. "
            "Pass --download-model or download face_landmarker.task to that path."
        )

    return download_face_landmarker_model(model_path)


def download_face_landmarker_model(
    destination: Path, *, force: bool = False, timeout: int = 120
) -> Path:
    """Atomically download and SHA-256 verify the official Face Landmarker task model."""
    destination = Path(destination)
    if destination.exists() and not force:
        if compute_sha256(destination) == MODEL_SHA256:
            return destination
        raise RuntimeError(
            f"{destination} already exists with unexpected checksum; use force=True to replace it."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", delete=False
        ) as temp_file:
            temporary_path = Path(temp_file.name)
            with urllib.request.urlopen(MODEL_URL, timeout=timeout) as response:
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > MAX_MODEL_BYTES:
                    raise RuntimeError("Model download exceeds maximum allowed size")
                downloaded = 0
                while chunk := response.read(1024 * 1024):
                    downloaded += len(chunk)
                    if downloaded > MAX_MODEL_BYTES:
                        raise RuntimeError("Model download exceeds maximum allowed size")
                    temp_file.write(chunk)

        actual_checksum = compute_sha256(temporary_path)
        if actual_checksum != MODEL_SHA256:
            raise RuntimeError(
                f"Downloaded model checksum mismatch: expected {MODEL_SHA256}, got {actual_checksum}"
            )
        os.replace(temporary_path, destination)
        return destination
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

