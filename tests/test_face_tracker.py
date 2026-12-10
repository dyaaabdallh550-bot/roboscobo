"""Unit tests for FaceLandmarkerTracker (478 landmarks, bbox, timestamps, loss, reacquisition)."""

from __future__ import annotations

import numpy as np
import pytest

from roboscope.config import EXPECTED_LANDMARK_COUNT, FaceTrackerConfig
from roboscope.data_types import TrackingStatus
from roboscope.face_tracker import FaceLandmarkerTracker
from tests.helpers import ScriptedFakeLandmarker, make_fake_mediapipe_face


def test_478_landmarks_and_bounding_box(dummy_bgr_frame: np.ndarray) -> None:
    face = make_fake_mediapipe_face(x_offset=0.2, y_offset=0.1, width=0.5, height=0.6)
    fake_detector = ScriptedFakeLandmarker([[face]])

    with FaceLandmarkerTracker(
        FaceTrackerConfig(), detector_factory=lambda _cfg: fake_detector
    ) as tracker:
        result = tracker.process_frame(dummy_bgr_frame, frame_index=0, timestamp_ms=0)

    assert result.face_detected is True
    assert result.status == TrackingStatus.DETECTED
    assert result.num_landmarks == EXPECTED_LANDMARK_COUNT
    assert result.normalized_landmarks is not None
    assert result.normalized_landmarks.shape == (478, 3)
    assert result.pixel_landmarks is not None
    assert result.pixel_landmarks.shape == (478, 2)

    bbox = result.bounding_box
    assert bbox is not None
    assert bbox.x_min == pytest.approx(0.2 * 640, abs=1e-3)
    assert bbox.y_min == pytest.approx(0.1 * 480, abs=1e-3)
    assert bbox.x_max == pytest.approx(0.7 * 640, abs=1e-3)
    assert bbox.y_max == pytest.approx(0.7 * 480, abs=1e-3)
    assert bbox.width == pytest.approx(bbox.x_max - bbox.x_min)
    assert bbox.height == pytest.approx(bbox.y_max - bbox.y_min)

    eye_slice = result.get_landmark_slice([33, 133, 468], pixel=True)
    assert eye_slice is not None
    assert eye_slice.shape == (3, 2)


def test_selects_largest_face_when_multiple_returned(dummy_bgr_frame: np.ndarray) -> None:
    small_face = make_fake_mediapipe_face(x_offset=0.05, y_offset=0.05, width=0.1, height=0.1)
    large_face = make_fake_mediapipe_face(x_offset=0.3, y_offset=0.2, width=0.5, height=0.5)
    fake_detector = ScriptedFakeLandmarker([[small_face, large_face]])

    with FaceLandmarkerTracker(
        FaceTrackerConfig(), detector_factory=lambda _cfg: fake_detector
    ) as tracker:
        result = tracker.process_frame(dummy_bgr_frame, frame_index=0, timestamp_ms=0)

    assert result.bounding_box is not None
    assert result.bounding_box.x_min == pytest.approx(0.3 * 640, abs=1e-3)


def test_missing_face_and_reacquisition_lifecycle(dummy_bgr_frame: np.ndarray) -> None:
    face = make_fake_mediapipe_face()
    scripted = [
        [],        # 0: NO_FACE
        [face],    # 1: DETECTED
        [face],    # 2: DETECTED
        [],        # 3: FACE_LOST
        [],        # 4: FACE_LOST
        [face],    # 5: REACQUIRED
        [face],    # 6: DETECTED
    ]
    fake_detector = ScriptedFakeLandmarker(scripted)

    with FaceLandmarkerTracker(
        FaceTrackerConfig(), detector_factory=lambda _cfg: fake_detector
    ) as tracker:
        results = [
            tracker.process_frame(dummy_bgr_frame, frame_index=i, timestamp_ms=i * 33)
            for i in range(len(scripted))
        ]

        assert [r.status for r in results] == [
            TrackingStatus.NO_FACE,
            TrackingStatus.DETECTED,
            TrackingStatus.DETECTED,
            TrackingStatus.FACE_LOST,
            TrackingStatus.FACE_LOST,
            TrackingStatus.REACQUIRED,
            TrackingStatus.DETECTED,
        ]

        # Missing detections must never emit fake landmarks or bounding boxes
        for missing_idx in (0, 3, 4):
            assert results[missing_idx].face_detected is False
            assert results[missing_idx].num_landmarks == 0
            assert results[missing_idx].normalized_landmarks is None
            assert results[missing_idx].pixel_landmarks is None
            assert results[missing_idx].bounding_box is None

        assert tracker.total_frames == 7
        assert tracker.detected_frames == 4
        assert tracker.missing_frames == 3
        assert tracker.loss_events == 1
        assert tracker.reacquisition_events == 1

    assert fake_detector.closed is True


def test_timestamp_and_frame_index_must_be_strictly_increasing(
    dummy_bgr_frame: np.ndarray,
) -> None:
    fake_detector = ScriptedFakeLandmarker([[], [], []])

    with FaceLandmarkerTracker(
        FaceTrackerConfig(), detector_factory=lambda _cfg: fake_detector
    ) as tracker:
        tracker.process_frame(dummy_bgr_frame, frame_index=0, timestamp_ms=100)

        with pytest.raises(ValueError, match="timestamp_ms"):
            tracker.process_frame(dummy_bgr_frame, frame_index=1, timestamp_ms=100)

        with pytest.raises(ValueError, match="timestamp_ms"):
            tracker.process_frame(dummy_bgr_frame, frame_index=1, timestamp_ms=99)

        with pytest.raises(ValueError, match="frame_index"):
            tracker.process_frame(dummy_bgr_frame, frame_index=0, timestamp_ms=120)
