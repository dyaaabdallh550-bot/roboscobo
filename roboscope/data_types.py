"""Shared data contracts for RoboScope Face Detection & Tracking and downstream modules."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

import numpy as np


class TrackingStatus(str, Enum):
    """Per-frame patient face tracking state."""

    NO_FACE = "NO_FACE"
    DETECTED = "DETECTED"
    FACE_LOST = "FACE_LOST"
    REACQUIRED = "REACQUIRED"


@dataclass(frozen=True)
class FaceBoundingBox:
    """Axis-aligned pixel and normalized bounding box derived from facial landmarks."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    width: float
    height: float
    x_min_norm: float
    y_min_norm: float
    x_max_norm: float
    y_max_norm: float

    def to_int_tuple(self) -> tuple[int, int, int, int]:
        """Return rounded integer ``(x_min, y_min, x_max, y_max)`` pixel coordinates."""
        return (
            int(round(self.x_min)),
            int(round(self.y_min)),
            int(round(self.x_max)),
            int(round(self.y_max)),
        )

    def to_dict(self) -> dict[str, float]:
        """Serialize bounding box fields in pixels."""
        return {
            "x_min": round(float(self.x_min), 4),
            "y_min": round(float(self.y_min), 4),
            "x_max": round(float(self.x_max), 4),
            "y_max": round(float(self.y_max), 4),
            "width": round(float(self.width), 4),
            "height": round(float(self.height), 4),
        }


@dataclass(frozen=True)
class FrameTrackingResult:
    """Self-contained per-frame output reusable by downstream RoboScope modules.

    Downstream modules (#2 Head Pose, #3 ROI Extraction & Illumination, #4 Face
    Quality Assessment, #6 Eye Detection & Gaze, #15 Skin Color, #16 Pallor)
    can consume ``normalized_landmarks``, ``pixel_landmarks``, and
    ``bounding_box`` directly without invoking a second face detector.
    """

    frame_index: int
    timestamp_ms: int
    frame_width: int
    frame_height: int
    face_detected: bool
    status: TrackingStatus
    num_landmarks: int
    normalized_landmarks: np.ndarray | None
    pixel_landmarks: np.ndarray | None
    bounding_box: FaceBoundingBox | None
    processing_time_ms: float
    processing_fps: float

    def get_landmark_slice(
        self, indices: Sequence[int], *, pixel: bool = False
    ) -> np.ndarray | None:
        """Return a subset of landmarks by index for downstream feature modules."""
        if not self.face_detected:
            return None
        source = self.pixel_landmarks if pixel else self.normalized_landmarks
        if source is None:
            return None
        return source[list(indices)].copy()

    def to_jsonl_dict(self) -> dict[str, Any]:
        """Convert this frame result to a JSON-serializable record for ``landmarks.jsonl``."""
        landmarks_list: list[dict[str, float | int]] = []
        if (
            self.face_detected
            and self.normalized_landmarks is not None
            and self.pixel_landmarks is not None
        ):
            for idx in range(self.num_landmarks):
                nx, ny, nz = self.normalized_landmarks[idx]
                px, py = self.pixel_landmarks[idx]
                landmarks_list.append(
                    {
                        "index": idx,
                        "x": round(float(nx), 6),
                        "y": round(float(ny), 6),
                        "z": round(float(nz), 6),
                        "pixel_x": round(float(px), 3),
                        "pixel_y": round(float(py), 3),
                        "frame_timestamp_ms": self.timestamp_ms,
                        "frame_index": self.frame_index,
                    }
                )

        return {
            "frame_index": self.frame_index,
            "timestamp_ms": self.timestamp_ms,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "face_detected": self.face_detected,
            "status": self.status.value,
            "num_landmarks": self.num_landmarks,
            "bounding_box": (
                self.bounding_box.to_dict() if self.bounding_box is not None else None
            ),
            "landmarks": landmarks_list,
        }

    def to_summary_row(self) -> dict[str, Any]:
        """Convert this frame result to a flat row for ``tracking_summary.csv``."""
        bbox = self.bounding_box
        return {
            "frame_index": self.frame_index,
            "timestamp_ms": self.timestamp_ms,
            "timestamp_sec": round(self.timestamp_ms / 1000.0, 6),
            "face_detected": self.face_detected,
            "status": self.status.value,
            "num_landmarks": self.num_landmarks,
            "bbox_x_min": round(float(bbox.x_min), 4) if bbox is not None else "",
            "bbox_y_min": round(float(bbox.y_min), 4) if bbox is not None else "",
            "bbox_x_max": round(float(bbox.x_max), 4) if bbox is not None else "",
            "bbox_y_max": round(float(bbox.y_max), 4) if bbox is not None else "",
            "bbox_width": round(float(bbox.width), 4) if bbox is not None else "",
            "bbox_height": round(float(bbox.height), 4) if bbox is not None else "",
            "processing_time_ms": round(float(self.processing_time_ms), 3),
            "processing_fps": round(float(self.processing_fps), 2),
        }


@dataclass(frozen=True)
class TrackingSessionSummary:
    """Aggregate statistics produced after processing a video."""

    input_video: str
    output_video: str
    landmarks_npz: str
    tracking_summary_csv: str
    total_frames: int
    detected_frames: int
    missing_frames: int
    loss_events: int
    reacquisition_events: int
    source_fps: float
    mean_processing_fps: float
    roi_signals_npz: str | None = None
    cardiac_metrics_npz: str | None = None
    cardiac_summary_json: str | None = None
    overall_bpm: float | None = None
    cardiac_snr_db: float | None = None
    cardiac_quality_score: float | None = None
    cardiac_is_reliable: bool | None = None
    sdnn_ms: float | None = None
    rmssd_ms: float | None = None
    pnn50_pct: float | None = None
    hrv_valid: bool | None = None
    stress_index: float | None = None
    cardiac_workload: float | None = None
    resp_rate_brpm: float | None = None
    resp_snr_db: float | None = None
    rsa_amplitude_ms: float | None = None
    face_skin_metrics_npz: str | None = None
    vitals_summary_json: str | None = None
    mean_face_quality: float | None = None
    mean_ita_deg: float | None = None
    mean_pallor_score: float | None = None
    pallor_detected: bool | None = None
    blink_count: int | None = None
    blink_rate_bpm: float | None = None
    perclos: float | None = None
    mean_gaze_stability: float | None = None
    mean_facial_micro_motion: float | None = None


@dataclass(frozen=True)
class ROISignalResult:
    """Per-frame RGB signals and illumination quality metrics from facial ROIs."""

    frame_index: int
    timestamp_ms: int
    face_detected: bool
    illumination_valid: bool
    forehead_rgb: np.ndarray
    left_cheek_rgb: np.ndarray
    right_cheek_rgb: np.ndarray
    combined_rgb: np.ndarray
    mean_luminance: float
    illumination_uniformity: float
    overexposed_ratio: float
    underexposed_ratio: float
    polygons: dict[str, np.ndarray] | None = None

