"""Core MediaPipe Face Landmarker tracker for RoboScope Feature #1."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import mediapipe as mp
import numpy as np

from roboscope.config import EXPECTED_LANDMARK_COUNT, FaceTrackerConfig
from roboscope.data_types import (
    FaceBoundingBox,
    FrameTrackingResult,
    TrackingStatus,
)
from roboscope.model_manager import ensure_model_exists


def extract_primary_face_landmarks(face_landmarks_list: Sequence[Any]) -> np.ndarray:
    """Convert MediaPipe face landmarks to a ``(N, 3)`` NumPy array for the largest face.

    Follows the reference repository's largest-face selection pattern so that if
    multiple faces ever appear in frame, the primary patient face (largest
    normalized bounding-box area) is selected consistently.
    """
    best_face: np.ndarray | None = None
    best_area = -1.0

    for face_lms in face_landmarks_list:
        points = face_lms.landmark if hasattr(face_lms, "landmark") else face_lms
        coords = np.array(
            [[float(pt.x), float(pt.y), float(pt.z)] for pt in points],
            dtype=np.float64,
        )
        if coords.size == 0:
            continue

        clipped_x = np.clip(coords[:, 0], 0.0, 1.0)
        clipped_y = np.clip(coords[:, 1], 0.0, 1.0)
        area = float((clipped_x.max() - clipped_x.min()) * (clipped_y.max() - clipped_y.min()))
        if area > best_area:
            best_area = area
            coords[:, 0] = clipped_x
            coords[:, 1] = clipped_y
            best_face = coords

    if best_face is None:
        raise ValueError("No valid face landmarks were provided")
    return best_face


def compute_pixel_landmarks(
    normalized_landmarks: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    """Project normalized ``[0, 1]`` landmarks to clamped pixel ``(x, y)`` coordinates."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive")

    pixel_xy = np.empty((normalized_landmarks.shape[0], 2), dtype=np.float64)
    pixel_xy[:, 0] = np.clip(
        normalized_landmarks[:, 0] * frame_width,
        0.0,
        float(frame_width - 1),
    )
    pixel_xy[:, 1] = np.clip(
        normalized_landmarks[:, 1] * frame_height,
        0.0,
        float(frame_height - 1),
    )
    return pixel_xy


def compute_bounding_box(
    normalized_landmarks: np.ndarray,
    pixel_landmarks: np.ndarray,
) -> FaceBoundingBox:
    """Compute pixel and normalized axis-aligned bounding box from facial landmarks."""
    x_min = float(pixel_landmarks[:, 0].min())
    y_min = float(pixel_landmarks[:, 1].min())
    x_max = float(pixel_landmarks[:, 0].max())
    y_max = float(pixel_landmarks[:, 1].max())

    x_min_norm = float(normalized_landmarks[:, 0].min())
    y_min_norm = float(normalized_landmarks[:, 1].min())
    x_max_norm = float(normalized_landmarks[:, 0].max())
    y_max_norm = float(normalized_landmarks[:, 1].max())

    return FaceBoundingBox(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
        width=max(0.0, x_max - x_min),
        height=max(0.0, y_max - y_min),
        x_min_norm=x_min_norm,
        y_min_norm=y_min_norm,
        x_max_norm=x_max_norm,
        y_max_norm=y_max_norm,
    )


def _create_mediapipe_landmarker(config: FaceTrackerConfig) -> Any:
    """Instantiate MediaPipe Face Landmarker in VIDEO running mode."""
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(config.model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=config.num_faces,
        min_face_detection_confidence=config.min_face_detection_confidence,
        min_face_presence_confidence=config.min_face_presence_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


class FaceLandmarkerTracker:
    """Sequential single-patient face detector and landmark tracker (MediaPipe VIDEO mode)."""

    def __init__(
        self,
        config: FaceTrackerConfig | None = None,
        *,
        auto_download_model: bool = False,
        detector_factory: Callable[[FaceTrackerConfig], Any] | None = None,
    ) -> None:
        self.config = config or FaceTrackerConfig()
        self._detector_factory = detector_factory or _create_mediapipe_landmarker
        self._auto_download_model = auto_download_model
        self._detector: Any = None
        self._closed = False
        self.reset_state()

    def reset_state(self) -> None:
        """Reset sequential tracking state counters (call before starting a new video)."""
        self._last_timestamp_ms: int | None = None
        self._last_frame_index: int | None = None
        self._has_detected_before = False
        self._currently_detected = False
        self.total_frames = 0
        self.detected_frames = 0
        self.missing_frames = 0
        self.loss_events = 0
        self.reacquisition_events = 0

    def open(self) -> FaceLandmarkerTracker:
        """Load the Face Landmarker model and create the underlying MediaPipe detector."""
        if self._detector is not None:
            return self
        if self._detector_factory is _create_mediapipe_landmarker:
            ensure_model_exists(
                Path(self.config.model_path),
                auto_download=self._auto_download_model,
            )
        self._detector = self._detector_factory(self.config)
        self._closed = False
        return self

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._detector is not None and not self._closed:
            if hasattr(self._detector, "close"):
                self._detector.close()
            self._detector = None
            self._closed = True

    def __enter__(self) -> FaceLandmarkerTracker:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_ms: int,
    ) -> FrameTrackingResult:
        """Detect and track 478 facial landmarks on a single sequential BGR video frame."""
        if self._detector is None:
            raise RuntimeError("FaceLandmarkerTracker is not open; use 'with tracker:' or call open().")

        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must be a non-empty HxWx3 BGR image")
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if self._last_frame_index is not None and frame_index <= self._last_frame_index:
            raise ValueError(
                f"frame_index must be strictly increasing (got {frame_index} after {self._last_frame_index})"
            )
        if timestamp_ms < 0:
            raise ValueError("timestamp_ms must be non-negative")
        if self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms:
            raise ValueError(
                f"timestamp_ms must be strictly increasing for VIDEO mode "
                f"(got {timestamp_ms} after {self._last_timestamp_ms})"
            )

        t_start = time.perf_counter()
        frame_height, frame_width = frame_bgr.shape[:2]

        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._detector.detect_for_video(mp_image, int(timestamp_ms))

        self._last_timestamp_ms = int(timestamp_ms)
        self._last_frame_index = int(frame_index)
        self.total_frames += 1

        raw_faces = getattr(result, "face_landmarks", None) or []
        if raw_faces:
            normalized_landmarks = extract_primary_face_landmarks(raw_faces)
            num_landmarks = int(normalized_landmarks.shape[0])
            if num_landmarks != EXPECTED_LANDMARK_COUNT:
                raise RuntimeError(
                    f"Expected {EXPECTED_LANDMARK_COUNT} facial landmarks, got {num_landmarks}"
                )
            pixel_landmarks = compute_pixel_landmarks(
                normalized_landmarks, frame_width, frame_height
            )
            bounding_box = compute_bounding_box(normalized_landmarks, pixel_landmarks)

            if not self._has_detected_before:
                status = TrackingStatus.DETECTED
                self._has_detected_before = True
            elif not self._currently_detected:
                status = TrackingStatus.REACQUIRED
                self.reacquisition_events += 1
            else:
                status = TrackingStatus.DETECTED

            self._currently_detected = True
            self.detected_frames += 1
            face_detected = True
        else:
            if self._currently_detected:
                self.loss_events += 1
                self._currently_detected = False
            status = (
                TrackingStatus.FACE_LOST
                if self._has_detected_before
                else TrackingStatus.NO_FACE
            )
            self.missing_frames += 1
            face_detected = False
            num_landmarks = 0
            normalized_landmarks = None
            pixel_landmarks = None
            bounding_box = None

        elapsed_sec = max(time.perf_counter() - t_start, 1e-9)
        processing_time_ms = elapsed_sec * 1000.0
        processing_fps = 1.0 / elapsed_sec

        return FrameTrackingResult(
            frame_index=int(frame_index),
            timestamp_ms=int(timestamp_ms),
            frame_width=int(frame_width),
            frame_height=int(frame_height),
            face_detected=face_detected,
            status=status,
            num_landmarks=num_landmarks,
            normalized_landmarks=normalized_landmarks,
            pixel_landmarks=pixel_landmarks,
            bounding_box=bounding_box,
            processing_time_ms=processing_time_ms,
            processing_fps=processing_fps,
        )

