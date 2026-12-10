"""Head pose estimation (#2) and face quality assessment (#4)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from roboscope.data_types import FrameTrackingResult

# MediaPipe 478-landmark indices: nose tip, chin, left eye, right eye, left mouth, right mouth
POSE_LANDMARK_INDICES: tuple[int, ...] = (1, 152, 263, 33, 287, 57)

# Eye contour & iris landmarks (MediaPipe 478)
LEFT_EYE_INDICES: tuple[int, ...] = (362, 263, 385, 380, 387, 373)
RIGHT_EYE_INDICES: tuple[int, ...] = (33, 133, 160, 144, 158, 153)
LEFT_IRIS_CENTER_IDX = 468
RIGHT_IRIS_CENTER_IDX = 473

CANONICAL_3D_FACE_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],          # Nose tip (1)
        [0.0, -330.0, -65.0],     # Chin (152)
        [225.0, 170.0, -135.0],   # Left eye outer corner (263)
        [-225.0, 170.0, -135.0],  # Right eye outer corner (33)
        [150.0, -150.0, -125.0],  # Left mouth corner (287)
        [-150.0, -150.0, -125.0], # Right mouth corner (57)
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class FaceDynamicsResult:
    """Per-frame 3D head pose, angular motion, and face quality score."""

    frame_index: int
    timestamp_ms: int
    face_detected: bool
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    head_motion_deg_s: float
    sharpness_laplacian: float
    face_quality_score: float
    eyebrow_raise: float
    mouth_aspect_ratio: float
    facial_micro_motion: float
    mean_ear: float
    is_blink: bool
    eye_closed: bool
    gaze_yaw: float
    gaze_pitch: float
    gaze_stability: float


def _eye_aspect_ratio(pts: np.ndarray, indices: tuple[int, ...]) -> float:
    p0, p1, p2, p3, p4, p5 = [pts[i] for i in indices]
    width = float(np.linalg.norm(p0 - p1))
    if width <= 1e-6:
        return 0.0
    v1 = float(np.linalg.norm(p2 - p3))
    v2 = float(np.linalg.norm(p4 - p5))
    return (v1 + v2) / (2.0 * width)


def _iris_gaze_offset(
    pts: np.ndarray, eye_indices: tuple[int, ...], iris_idx: int
) -> tuple[float, float]:
    eye_pts = pts[list(eye_indices)]
    x_min, y_min = float(eye_pts[:, 0].min()), float(eye_pts[:, 1].min())
    x_max, y_max = float(eye_pts[:, 0].max()), float(eye_pts[:, 1].max())
    w = max(1e-6, x_max - x_min)
    h = max(1e-6, y_max - y_min)
    cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    ix, iy = float(pts[iris_idx, 0]), float(pts[iris_idx, 1])
    return (ix - cx) / w, (iy - cy) / h


class FaceDynamicsAnalyzer:
    """Estimate 3D head pose, face quality, facial micro-motion, EAR/blink, and iris gaze."""

    def __init__(self, ear_threshold: float = 0.21) -> None:
        self.ear_threshold = float(ear_threshold)
        self._prev_pose: tuple[float, float, float] | None = None
        self._prev_ts_ms: int | None = None
        self._prev_expr: tuple[float, float] | None = None
        self._prev_closed: bool = False

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        tracking_result: FrameTrackingResult,
        *,
        illumination_valid: bool = True,
    ) -> FaceDynamicsResult:
        """Compute head pose (yaw, pitch, roll), motion velocity, and face quality."""
        if (
            not tracking_result.face_detected
            or tracking_result.pixel_landmarks is None
            or tracking_result.bounding_box is None
        ):
            self._prev_pose = None
            self._prev_ts_ms = None
            self._prev_expr = None
            self._prev_closed = False
            nan = float("nan")
            return FaceDynamicsResult(
                frame_index=tracking_result.frame_index,
                timestamp_ms=tracking_result.timestamp_ms,
                face_detected=False,
                yaw_deg=nan,
                pitch_deg=nan,
                roll_deg=nan,
                head_motion_deg_s=nan,
                sharpness_laplacian=nan,
                face_quality_score=0.0,
                eyebrow_raise=nan,
                mouth_aspect_ratio=nan,
                facial_micro_motion=nan,
                mean_ear=nan,
                is_blink=False,
                eye_closed=False,
                gaze_yaw=nan,
                gaze_pitch=nan,
                gaze_stability=nan,
            )

        h, w = frame_bgr.shape[:2]
        image_pts = tracking_result.pixel_landmarks[list(POSE_LANDMARK_INDICES), :2].astype(
            np.float64
        )
        focal = float(w)
        cam_matrix = np.array(
            [[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rvec, _tvec = cv2.solvePnP(
            CANONICAL_3D_FACE_POINTS,
            image_pts,
            cam_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if success:
            rmat, _ = cv2.Rodrigues(rvec)
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
            pitch_deg = float(angles[0])
            yaw_deg = float(angles[1])
            roll_deg = float(angles[2])
        else:
            pitch_deg = yaw_deg = roll_deg = 0.0

        if self._prev_pose is not None and self._prev_ts_ms is not None:
            dt_s = max(1e-3, (tracking_result.timestamp_ms - self._prev_ts_ms) / 1000.0)
            dy = yaw_deg - self._prev_pose[0]
            dp = pitch_deg - self._prev_pose[1]
            dr = roll_deg - self._prev_pose[2]
            head_motion_deg_s = float(np.sqrt(dy * dy + dp * dp + dr * dr) / dt_s)
        else:
            head_motion_deg_s = 0.0

        self._prev_pose = (yaw_deg, pitch_deg, roll_deg)
        self._prev_ts_ms = tracking_result.timestamp_ms

        x1, y1, x2, y2 = tracking_result.bounding_box.to_int_tuple()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 > x1 and y2 > y1:
            gray_crop = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
        else:
            sharpness = 0.0

        pose_score = float(np.clip(1.0 - max(abs(yaw_deg), abs(pitch_deg)) / 45.0, 0.0, 1.0))
        area_ratio = (tracking_result.bounding_box.width * tracking_result.bounding_box.height) / max(
            1.0, float(w * h)
        )
        area_score = float(np.clip(area_ratio / 0.08, 0.0, 1.0))
        sharpness_score = float(np.clip(sharpness / 150.0, 0.0, 1.0))
        illum_score = 1.0 if illumination_valid else 0.4

        face_quality_score = float(
            np.clip(
                0.35 * pose_score
                + 0.25 * sharpness_score
                + 0.20 * area_score
                + 0.20 * illum_score,
                0.0,
                1.0,
            )
        )

        # Feature #5: Non-rigid facial micro-motion normalized by inter-ocular distance
        pts = tracking_result.pixel_landmarks
        iod = max(1e-6, float(np.linalg.norm(pts[263] - pts[33])))
        left_brow_dist = float(np.linalg.norm(pts[334] - pts[386])) / iod
        right_brow_dist = float(np.linalg.norm(pts[105] - pts[159])) / iod
        eyebrow_raise = 0.5 * (left_brow_dist + right_brow_dist)

        mouth_w = max(1e-6, float(np.linalg.norm(pts[61] - pts[291])))
        mouth_h = float(np.linalg.norm(pts[13] - pts[14]))
        mouth_aspect_ratio = mouth_h / mouth_w

        if self._prev_expr is not None:
            de = eyebrow_raise - self._prev_expr[0]
            dm = mouth_aspect_ratio - self._prev_expr[1]
            facial_micro_motion = float(np.sqrt(de * de + dm * dm))
        else:
            facial_micro_motion = 0.0
        self._prev_expr = (eyebrow_raise, mouth_aspect_ratio)

        # Feature #6: Eye Aspect Ratio (EAR), blink, and iris gaze
        left_ear = _eye_aspect_ratio(pts, LEFT_EYE_INDICES)
        right_ear = _eye_aspect_ratio(pts, RIGHT_EYE_INDICES)
        mean_ear = 0.5 * (left_ear + right_ear)
        eye_closed = bool(mean_ear < self.ear_threshold)
        is_blink = bool(eye_closed and not self._prev_closed)
        self._prev_closed = eye_closed

        ly, lp = _iris_gaze_offset(pts, LEFT_EYE_INDICES, LEFT_IRIS_CENTER_IDX)
        ry, rp = _iris_gaze_offset(pts, RIGHT_EYE_INDICES, RIGHT_IRIS_CENTER_IDX)
        gaze_yaw = 0.5 * (ly + ry)
        gaze_pitch = 0.5 * (lp + rp)
        gaze_stability = float(
            np.clip(1.0 - np.sqrt(gaze_yaw**2 + gaze_pitch**2) / 0.5, 0.0, 1.0)
        )

        return FaceDynamicsResult(
            frame_index=tracking_result.frame_index,
            timestamp_ms=tracking_result.timestamp_ms,
            face_detected=True,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            head_motion_deg_s=head_motion_deg_s,
            sharpness_laplacian=sharpness,
            face_quality_score=face_quality_score,
            eyebrow_raise=eyebrow_raise,
            mouth_aspect_ratio=mouth_aspect_ratio,
            facial_micro_motion=facial_micro_motion,
            mean_ear=mean_ear,
            is_blink=is_blink,
            eye_closed=eye_closed,
            gaze_yaw=gaze_yaw,
            gaze_pitch=gaze_pitch,
            gaze_stability=gaze_stability,
        )

