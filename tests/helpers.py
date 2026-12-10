"""Shared synthetic MediaPipe helpers for RoboScope tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from roboscope.config import EXPECTED_LANDMARK_COUNT


def make_fake_mediapipe_face(
    *,
    x_offset: float = 0.25,
    y_offset: float = 0.20,
    width: float = 0.40,
    height: float = 0.50,
    count: int = EXPECTED_LANDMARK_COUNT,
) -> list[SimpleNamespace]:
    """Build deterministic normalized MediaPipe-like landmark objects."""
    rng = np.linspace(0.0, 1.0, count)
    points: list[SimpleNamespace] = []
    for idx in range(count):
        fx = (idx % 24) / 23.0
        fy = (idx // 24) / max(1, (count // 24))
        x = x_offset + fx * width
        y = y_offset + min(1.0, fy) * height
        z = -0.02 + 0.04 * float(rng[idx])
        points.append(SimpleNamespace(x=x, y=y, z=z))
    return points


class ScriptedFakeLandmarker:
    """Deterministic fake FaceLandmarker for unit-testing state transitions."""

    def __init__(self, per_frame_faces: Sequence[list[Any]]) -> None:
        self._per_frame_faces = list(per_frame_faces)
        self._call_idx = 0
        self.timestamps_seen: list[int] = []
        self.closed = False

    def detect_for_video(self, mp_image: Any, timestamp_ms: int) -> SimpleNamespace:
        self.timestamps_seen.append(timestamp_ms)
        if self._call_idx < len(self._per_frame_faces):
            faces = self._per_frame_faces[self._call_idx]
        else:
            faces = []
        self._call_idx += 1
        return SimpleNamespace(face_landmarks=faces)

    def close(self) -> None:
        self.closed = True

