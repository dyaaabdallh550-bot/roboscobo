"""Tests for MP4/AVI/MOV video I/O and visualization overlays."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from roboscope.config import FaceTrackerConfig, VisualizationConfig
from roboscope.data_types import TrackingStatus
from roboscope.face_tracker import FaceLandmarkerTracker
from roboscope.video_io import (
    AnnotatedVideoWriter,
    SequentialVideoReader,
    WebcamVideoReader,
    validate_video_path,
)
from roboscope.visualization import draw_tracking_overlay
from tests.helpers import ScriptedFakeLandmarker, make_fake_mediapipe_face


def _create_sample_video(path: Path, num_frames: int = 8, fps: float = 24.0) -> None:
    size = (320, 240)
    with AnnotatedVideoWriter(path, fps=fps, frame_size=size) as writer:
        for i in range(num_frames):
            frame = np.full((240, 320, 3), (i * 25) % 255, dtype=np.uint8)
            cv2.putText(
                frame,
                f"F{i}",
                (30, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
            )
            writer.write(frame)


@pytest.mark.parametrize("ext", [".mp4", ".avi", ".mov"])
def test_supported_video_formats_preserve_frame_order_and_monotonic_timestamps(
    tmp_path: Path, ext: str
) -> None:
    video_path = tmp_path / f"sample{ext}"
    _create_sample_video(video_path, num_frames=8, fps=25.0)

    with SequentialVideoReader(video_path) as reader:
        frames = list(reader.iter_frames())

    assert len(frames) == 8
    assert [f.frame_index for f in frames] == list(range(8))
    timestamps = [f.timestamp_ms for f in frames]
    assert all(b > a for a, b in zip(timestamps, timestamps[1:]))


def test_unsupported_extension_and_missing_file_rejected(tmp_path: Path) -> None:
    missing = tmp_path / "missing.mp4"
    with pytest.raises(FileNotFoundError):
        validate_video_path(missing)

    bad_ext = tmp_path / "video.mkv"
    bad_ext.write_bytes(b"not-a-video")
    with pytest.raises(ValueError, match="Unsupported video format"):
        validate_video_path(bad_ext)


def test_visualization_renders_all_tracking_states(dummy_bgr_frame: np.ndarray) -> None:
    face = make_fake_mediapipe_face()
    fake_detector = ScriptedFakeLandmarker([[], [face], [], [face]])

    with FaceLandmarkerTracker(
        FaceTrackerConfig(), detector_factory=lambda _cfg: fake_detector
    ) as tracker:
        for idx, expected_status in enumerate(
            (
                TrackingStatus.NO_FACE,
                TrackingStatus.DETECTED,
                TrackingStatus.FACE_LOST,
                TrackingStatus.REACQUIRED,
            )
        ):
            res = tracker.process_frame(dummy_bgr_frame, frame_index=idx, timestamp_ms=idx * 40)
            assert res.status == expected_status
            annotated = draw_tracking_overlay(
                dummy_bgr_frame,
                res,
                VisualizationConfig(),
                total_frames_hint=4,
            )
            assert annotated.shape == dummy_bgr_frame.shape
            assert annotated.dtype == np.uint8
            # Overlay should modify pixels (HUD and/or landmarks)
            assert int(annotated.sum()) > 0


class _MockCapture:
    def __init__(self, num_frames: int = 5) -> None:
        self._num_frames = num_frames
        self._idx = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 320.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 240.0
        if prop == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx >= self._num_frames:
            return False, None
        self._idx += 1
        return True, np.zeros((240, 320, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


def test_webcam_reader_captures_with_monotonic_timestamps_and_releases() -> None:
    mock_cap = _MockCapture(num_frames=5)
    with WebcamVideoReader(
        camera_index=0, duration_sec=5.0, capture_factory=lambda _idx: mock_cap
    ) as reader:
        frames = list(reader.iter_frames())

    assert mock_cap.released is True
    assert len(frames) == 5
    assert [f.frame_index for f in frames] == [0, 1, 2, 3, 4]
    timestamps = [f.timestamp_ms for f in frames]
    assert all(b > a for a, b in zip(timestamps, timestamps[1:]))
