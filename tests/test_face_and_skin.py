"""Unit tests for Head Pose (#2), Face Quality (#4), Skin Color (#15), and Pallor (#16)."""

from __future__ import annotations

import cv2
import numpy as np

from roboscope.config import EXPECTED_LANDMARK_COUNT
from roboscope.data_types import FaceBoundingBox, FrameTrackingResult, ROISignalResult, TrackingStatus
from roboscope.face_dynamics import (
    CANONICAL_3D_FACE_POINTS,
    LEFT_EYE_INDICES,
    LEFT_IRIS_CENTER_IDX,
    POSE_LANDMARK_INDICES,
    RIGHT_EYE_INDICES,
    RIGHT_IRIS_CENTER_IDX,
    FaceDynamicsAnalyzer,
)
from roboscope.skin_analysis import SkinAnalyzer


def _project_pose_landmarks(
    yaw_deg: float, pitch_deg: float, roll_deg: float, width: int = 640, height: int = 480
) -> np.ndarray:
    rvec = np.radians([pitch_deg, yaw_deg, roll_deg]).reshape(3, 1)
    tvec = np.array([[0.0], [0.0], [1200.0]], dtype=np.float64)
    cam = np.array(
        [[float(width), 0.0, width / 2.0], [0.0, float(width), height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    proj, _ = cv2.projectPoints(CANONICAL_3D_FACE_POINTS, rvec, tvec, cam, np.zeros((4, 1)))
    lms = np.zeros((EXPECTED_LANDMARK_COUNT, 2), dtype=np.float64)
    for idx, pt in zip(POSE_LANDMARK_INDICES, proj.reshape(-1, 2)):
        lms[idx] = pt
    return lms


def _make_tracking(lms: np.ndarray | None, frame_index: int = 0, ts_ms: int = 0) -> FrameTrackingResult:
    detected = lms is not None
    bbox = (
        FaceBoundingBox(150.0, 80.0, 490.0, 400.0, 340.0, 320.0, 0.2, 0.16, 0.76, 0.83)
        if detected
        else None
    )
    return FrameTrackingResult(
        frame_index=frame_index,
        timestamp_ms=ts_ms,
        frame_width=640,
        frame_height=480,
        face_detected=detected,
        status=TrackingStatus.DETECTED if detected else TrackingStatus.NO_FACE,
        num_landmarks=EXPECTED_LANDMARK_COUNT if detected else 0,
        normalized_landmarks=None,
        pixel_landmarks=lms,
        bounding_box=bbox,
        processing_time_ms=1.0,
        processing_fps=100.0,
    )


def test_head_pose_and_face_quality_scoring() -> None:
    analyzer = FaceDynamicsAnalyzer()
    # Sharp textured frame
    rng = np.random.default_rng(7)
    sharp_frame = rng.integers(60, 200, size=(480, 640, 3), dtype=np.uint8)

    lms_frontal = _project_pose_landmarks(0.0, 0.0, 0.0)
    res0 = analyzer.process_frame(
        sharp_frame, _make_tracking(lms_frontal, frame_index=0, ts_ms=0), illumination_valid=True
    )
    assert res0.face_detected is True
    assert abs(res0.yaw_deg) < 5.0
    assert abs(res0.pitch_deg) < 5.0
    assert res0.face_quality_score > 0.7

    # Rotated pose + invalid illumination -> lower quality & nonzero motion
    lms_yaw = _project_pose_landmarks(30.0, 0.0, 0.0)
    res1 = analyzer.process_frame(
        sharp_frame, _make_tracking(lms_yaw, frame_index=1, ts_ms=100), illumination_valid=False
    )
    assert abs(res1.yaw_deg) > 15.0
    assert res1.head_motion_deg_s > 50.0
    assert res1.face_quality_score < res0.face_quality_score

    # Missing face -> quality 0.0 and NaN pose
    res_missing = analyzer.process_frame(sharp_frame, _make_tracking(None, frame_index=2, ts_ms=200))
    assert res_missing.face_detected is False
    assert res_missing.face_quality_score == 0.0
    assert np.isnan(res_missing.yaw_deg)


def test_skin_analysis_and_pallor_differentiation() -> None:
    analyzer = SkinAnalyzer()
    poly = np.array([[40, 40], [160, 40], [160, 160], [40, 160]], dtype=np.int32)
    roi = ROISignalResult(
        frame_index=0,
        timestamp_ms=0,
        face_detected=True,
        illumination_valid=True,
        forehead_rgb=np.array([180.0, 130.0, 110.0], dtype=np.float32),
        left_cheek_rgb=np.array([180.0, 130.0, 110.0], dtype=np.float32),
        right_cheek_rgb=np.array([180.0, 130.0, 110.0], dtype=np.float32),
        combined_rgb=np.array([180.0, 130.0, 110.0], dtype=np.float32),
        mean_luminance=145.0,
        illumination_uniformity=0.95,
        overexposed_ratio=0.0,
        underexposed_ratio=0.0,
        polygons={"forehead": poly},
    )

    # Normal perfused skin (BGR: higher R than G/B)
    normal_frame = np.full((200, 200, 3), (110, 130, 185), dtype=np.uint8)
    normal_res = analyzer.process_frame(normal_frame, roi)

    # Pale skin (BGR: desaturated, low redness)
    pale_frame = np.full((200, 200, 3), (185, 195, 195), dtype=np.uint8)
    pale_res = analyzer.process_frame(pale_frame, roi)

    assert normal_res.erythema_index > pale_res.erythema_index
    assert pale_res.pallor_score > normal_res.pallor_score
    assert pale_res.pallor_detected is True
    assert np.isfinite(normal_res.ita_deg)

    # Missing face -> NaN
    missing_roi = ROISignalResult(
        frame_index=1,
        timestamp_ms=33,
        face_detected=False,
        illumination_valid=False,
        forehead_rgb=np.full((3,), np.nan, dtype=np.float32),
        left_cheek_rgb=np.full((3,), np.nan, dtype=np.float32),
        right_cheek_rgb=np.full((3,), np.nan, dtype=np.float32),
        combined_rgb=np.full((3,), np.nan, dtype=np.float32),
        mean_luminance=float("nan"),
        illumination_uniformity=float("nan"),
        overexposed_ratio=float("nan"),
        underexposed_ratio=float("nan"),
        polygons=None,
    )
    missing_res = analyzer.process_frame(normal_frame, missing_roi)
    assert np.isnan(missing_res.pallor_score)
    assert missing_res.pallor_detected is False


def _set_eye_and_iris(
    lms: np.ndarray,
    eye_open_px: float,
    iris_dx: float = 0.0,
) -> None:
    # Left eye centered at (400, 200), width 40
    lms[LEFT_EYE_INDICES[0]] = [380.0, 200.0]
    lms[LEFT_EYE_INDICES[1]] = [420.0, 200.0]
    lms[LEFT_EYE_INDICES[2]] = [393.0, 200.0 - eye_open_px / 2.0]
    lms[LEFT_EYE_INDICES[3]] = [393.0, 200.0 + eye_open_px / 2.0]
    lms[LEFT_EYE_INDICES[4]] = [407.0, 200.0 - eye_open_px / 2.0]
    lms[LEFT_EYE_INDICES[5]] = [407.0, 200.0 + eye_open_px / 2.0]
    lms[LEFT_IRIS_CENTER_IDX] = [400.0 + iris_dx, 200.0]

    # Right eye centered at (240, 200), width 40
    lms[RIGHT_EYE_INDICES[0]] = [220.0, 200.0]
    lms[RIGHT_EYE_INDICES[1]] = [260.0, 200.0]
    lms[RIGHT_EYE_INDICES[2]] = [233.0, 200.0 - eye_open_px / 2.0]
    lms[RIGHT_EYE_INDICES[3]] = [233.0, 200.0 + eye_open_px / 2.0]
    lms[RIGHT_EYE_INDICES[4]] = [247.0, 200.0 - eye_open_px / 2.0]
    lms[RIGHT_EYE_INDICES[5]] = [247.0, 200.0 + eye_open_px / 2.0]
    lms[RIGHT_IRIS_CENTER_IDX] = [240.0 + iris_dx, 200.0]


def test_ear_blink_detection_and_iris_gaze() -> None:
    analyzer = FaceDynamicsAnalyzer(ear_threshold=0.21)
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    # Frame 0: Open eyes, centered gaze
    lms_open = _project_pose_landmarks(0.0, 0.0, 0.0)
    _set_eye_and_iris(lms_open, eye_open_px=12.0, iris_dx=0.0)
    r0 = analyzer.process_frame(frame, _make_tracking(lms_open, frame_index=0, ts_ms=0))
    assert r0.mean_ear > 0.25
    assert r0.eye_closed is False
    assert r0.is_blink is False
    assert abs(r0.gaze_yaw) < 0.05
    assert r0.gaze_stability > 0.9

    # Frame 1: Closed eyes -> blink transition
    lms_closed = _project_pose_landmarks(0.0, 0.0, 0.0)
    _set_eye_and_iris(lms_closed, eye_open_px=2.0, iris_dx=0.0)
    r1 = analyzer.process_frame(frame, _make_tracking(lms_closed, frame_index=1, ts_ms=33))
    assert r1.mean_ear < 0.10
    assert r1.eye_closed is True
    assert r1.is_blink is True

    # Frame 2: Open eyes with off-center iris gaze
    lms_gaze = _project_pose_landmarks(0.0, 0.0, 0.0)
    _set_eye_and_iris(lms_gaze, eye_open_px=12.0, iris_dx=12.0)
    r2 = analyzer.process_frame(frame, _make_tracking(lms_gaze, frame_index=2, ts_ms=66))
    assert r2.eye_closed is False
    assert r2.gaze_yaw > 0.2
    assert r2.gaze_stability < r0.gaze_stability

