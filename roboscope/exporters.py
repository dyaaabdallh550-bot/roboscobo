"""Compressed NumPy (.npz) and CSV exporters for RoboScope tracking outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from roboscope.config import EXPECTED_LANDMARK_COUNT
from roboscope.data_types import FrameTrackingResult, ROISignalResult
from roboscope.face_dynamics import FaceDynamicsResult
from roboscope.rppg_cardiac import CardiacAnalysisResult
from roboscope.skin_analysis import SkinAnalysisResult

SUMMARY_CSV_FIELDNAMES = (
    "frame_index",
    "timestamp_ms",
    "timestamp_sec",
    "face_detected",
    "status",
    "num_landmarks",
    "bbox_x_min",
    "bbox_y_min",
    "bbox_x_max",
    "bbox_y_max",
    "bbox_width",
    "bbox_height",
    "processing_time_ms",
    "processing_fps",
)


class TrackingExporters:
    """Context-managed writers for ``landmarks.npz`` and ``tracking_summary.csv``."""

    def __init__(self, npz_path: Path, csv_path: Path) -> None:
        self.npz_path = Path(npz_path)
        self.csv_path = Path(csv_path)
        self._csv_file: Any = None
        self._csv_writer: csv.DictWriter[str] | None = None

        self._frame_indices: list[int] = []
        self._timestamps_ms: list[int] = []
        self._face_detected: list[bool] = []
        self._bounding_boxes: list[np.ndarray] = []
        self._landmarks: list[np.ndarray] = []

    def open(self) -> TrackingExporters:
        self.npz_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

        self._csv_file = self.csv_path.open("w", encoding="utf-8", newline="")
        self._csv_writer = csv.DictWriter(
            self._csv_file,
            fieldnames=SUMMARY_CSV_FIELDNAMES,
        )
        self._csv_writer.writeheader()
        return self

    def write_frame(self, result: FrameTrackingResult) -> None:
        """Buffer one frame for ``landmarks.npz`` and stream one row to ``tracking_summary.csv``."""
        if self._csv_writer is None:
            raise RuntimeError("TrackingExporters is not open")

        self._frame_indices.append(result.frame_index)
        self._timestamps_ms.append(result.timestamp_ms)
        self._face_detected.append(bool(result.face_detected))

        if (
            result.face_detected
            and result.normalized_landmarks is not None
            and result.pixel_landmarks is not None
            and result.bounding_box is not None
        ):
            bbox = result.bounding_box
            self._bounding_boxes.append(
                np.array(
                    [
                        bbox.x_min,
                        bbox.y_min,
                        bbox.x_max,
                        bbox.y_max,
                        bbox.width,
                        bbox.height,
                    ],
                    dtype=np.float32,
                )
            )
            frame_lms = np.empty((EXPECTED_LANDMARK_COUNT, 5), dtype=np.float32)
            frame_lms[:, 0:3] = result.normalized_landmarks.astype(np.float32)
            frame_lms[:, 3:5] = result.pixel_landmarks.astype(np.float32)
            self._landmarks.append(frame_lms)
        else:
            self._bounding_boxes.append(np.full((6,), np.nan, dtype=np.float32))
            self._landmarks.append(
                np.full((EXPECTED_LANDMARK_COUNT, 5), np.nan, dtype=np.float32)
            )

        self._csv_writer.writerow(result.to_summary_row())

    def close(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
        self._csv_writer = None

        if self._frame_indices:
            frame_indices = np.asarray(self._frame_indices, dtype=np.int64)
            timestamps_ms = np.asarray(self._timestamps_ms, dtype=np.int64)
            face_detected = np.asarray(self._face_detected, dtype=bool)
            bounding_boxes = np.stack(self._bounding_boxes, axis=0).astype(np.float32)
            landmarks = np.stack(self._landmarks, axis=0).astype(np.float32)
        else:
            frame_indices = np.empty((0,), dtype=np.int64)
            timestamps_ms = np.empty((0,), dtype=np.int64)
            face_detected = np.empty((0,), dtype=bool)
            bounding_boxes = np.empty((0, 6), dtype=np.float32)
            landmarks = np.empty((0, EXPECTED_LANDMARK_COUNT, 5), dtype=np.float32)

        np.savez_compressed(
            self.npz_path,
            frame_indices=frame_indices,
            timestamps_ms=timestamps_ms,
            face_detected=face_detected,
            bounding_boxes=bounding_boxes,
            landmarks=landmarks,
        )

    def __enter__(self) -> TrackingExporters:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def export_cardiac_results(
    result: CardiacAnalysisResult,
    metrics_npz_path: Path,
    summary_json_path: Path,
) -> None:
    """Write ``cardiac_metrics.npz`` and ``cardiac_summary.json``."""
    metrics_npz_path = Path(metrics_npz_path)
    summary_json_path = Path(summary_json_path)
    metrics_npz_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        metrics_npz_path,
        filtered_bvp=result.filtered_bvp,
        timestamps_uniform_ms=result.timestamps_uniform_ms,
        fs=np.asarray(result.fs, dtype=np.float32),
        window_times_s=result.window_times_s,
        window_bpms=result.window_bpms,
        window_snrs_db=result.window_snrs_db,
        window_quality_scores=result.window_quality_scores,
        ibi_ms=result.ibi_ms,
        resp_waveform=result.resp_waveform,
    )
    summary_json_path.write_text(
        json.dumps(result.to_summary_dict(), indent=2),
        encoding="utf-8",
    )


class FaceSkinExporter:
    """Context-managed writer for ``face_skin_metrics.npz``."""

    def __init__(self, npz_path: Path) -> None:
        self.npz_path = Path(npz_path)
        self._frame_indices: list[int] = []
        self._timestamps_ms: list[int] = []
        self._yaw: list[float] = []
        self._pitch: list[float] = []
        self._roll: list[float] = []
        self._motion: list[float] = []
        self._face_quality: list[float] = []
        self._lab_l: list[float] = []
        self._lab_a: list[float] = []
        self._lab_b: list[float] = []
        self._ita: list[float] = []
        self._melanin: list[float] = []
        self._erythema: list[float] = []
        self._pallor_score: list[float] = []
        self._pallor_detected: list[bool] = []
        self._eyebrow_raise: list[float] = []
        self._mouth_aspect_ratio: list[float] = []
        self._facial_micro_motion: list[float] = []
        self._mean_ear: list[float] = []
        self._gaze_yaw: list[float] = []
        self._gaze_pitch: list[float] = []
        self._gaze_stability: list[float] = []

    def open(self) -> FaceSkinExporter:
        self.npz_path.parent.mkdir(parents=True, exist_ok=True)
        return self

    def write_frame(
        self, face_res: FaceDynamicsResult, skin_res: SkinAnalysisResult
    ) -> None:
        self._frame_indices.append(face_res.frame_index)
        self._timestamps_ms.append(face_res.timestamp_ms)
        self._yaw.append(face_res.yaw_deg)
        self._pitch.append(face_res.pitch_deg)
        self._roll.append(face_res.roll_deg)
        self._motion.append(face_res.head_motion_deg_s)
        self._face_quality.append(face_res.face_quality_score)
        self._lab_l.append(skin_res.lab_l)
        self._lab_a.append(skin_res.lab_a)
        self._lab_b.append(skin_res.lab_b)
        self._ita.append(skin_res.ita_deg)
        self._melanin.append(skin_res.melanin_index)
        self._erythema.append(skin_res.erythema_index)
        self._pallor_score.append(skin_res.pallor_score)
        self._pallor_detected.append(bool(skin_res.pallor_detected))
        self._eyebrow_raise.append(face_res.eyebrow_raise)
        self._mouth_aspect_ratio.append(face_res.mouth_aspect_ratio)
        self._facial_micro_motion.append(face_res.facial_micro_motion)
        self._mean_ear.append(face_res.mean_ear)
        self._gaze_yaw.append(face_res.gaze_yaw)
        self._gaze_pitch.append(face_res.gaze_pitch)
        self._gaze_stability.append(face_res.gaze_stability)

    def close(self) -> None:
        self.npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.npz_path,
            frame_indices=np.asarray(self._frame_indices, dtype=np.int64),
            timestamps_ms=np.asarray(self._timestamps_ms, dtype=np.int64),
            yaw_deg=np.asarray(self._yaw, dtype=np.float32),
            pitch_deg=np.asarray(self._pitch, dtype=np.float32),
            roll_deg=np.asarray(self._roll, dtype=np.float32),
            head_motion_deg_s=np.asarray(self._motion, dtype=np.float32),
            face_quality_score=np.asarray(self._face_quality, dtype=np.float32),
            lab_l=np.asarray(self._lab_l, dtype=np.float32),
            lab_a=np.asarray(self._lab_a, dtype=np.float32),
            lab_b=np.asarray(self._lab_b, dtype=np.float32),
            ita_deg=np.asarray(self._ita, dtype=np.float32),
            melanin_index=np.asarray(self._melanin, dtype=np.float32),
            erythema_index=np.asarray(self._erythema, dtype=np.float32),
            pallor_score=np.asarray(self._pallor_score, dtype=np.float32),
            pallor_detected=np.asarray(self._pallor_detected, dtype=bool),
            eyebrow_raise=np.asarray(self._eyebrow_raise, dtype=np.float32),
            mouth_aspect_ratio=np.asarray(self._mouth_aspect_ratio, dtype=np.float32),
            facial_micro_motion=np.asarray(self._facial_micro_motion, dtype=np.float32),
            mean_ear=np.asarray(self._mean_ear, dtype=np.float32),
            gaze_yaw=np.asarray(self._gaze_yaw, dtype=np.float32),
            gaze_pitch=np.asarray(self._gaze_pitch, dtype=np.float32),
            gaze_stability=np.asarray(self._gaze_stability, dtype=np.float32),
        )

    def __enter__(self) -> FaceSkinExporter:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def export_vitals_summary(
    summary_path: Path,
    cardiac_result: CardiacAnalysisResult,
    *,
    mean_face_quality: float,
    mean_ita_deg: float,
    mean_pallor_score: float,
    pallor_detected: bool,
    blink_count: int = 0,
    blink_rate_bpm: float = 0.0,
    perclos: float = 0.0,
    mean_gaze_stability: float = float("nan"),
    mean_facial_micro_motion: float = float("nan"),
) -> None:
    """Write unified ``vitals_summary.json`` combining all 16 RoboScope features."""
    payload = dict(cardiac_result.to_summary_dict())
    payload["face_and_skin"] = {
        "mean_face_quality_score": round(float(mean_face_quality), 4)
        if np.isfinite(mean_face_quality)
        else None,
        "mean_ita_deg": round(float(mean_ita_deg), 2)
        if np.isfinite(mean_ita_deg)
        else None,
        "mean_pallor_score": round(float(mean_pallor_score), 4)
        if np.isfinite(mean_pallor_score)
        else None,
        "pallor_detected": bool(pallor_detected),
    }
    payload["eye_and_dynamics"] = {
        "blink_count": int(blink_count),
        "blink_rate_bpm": round(float(blink_rate_bpm), 2),
        "perclos": round(float(perclos), 4),
        "mean_gaze_stability": round(float(mean_gaze_stability), 4)
        if np.isfinite(mean_gaze_stability)
        else None,
        "mean_facial_micro_motion": round(float(mean_facial_micro_motion), 5)
        if np.isfinite(mean_facial_micro_motion)
        else None,
    }
    Path(summary_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ROISignalExporter:
    """Context-managed writer for ``roi_signals.npz``."""

    def __init__(self, npz_path: Path) -> None:
        self.npz_path = Path(npz_path)
        self._frame_indices: list[int] = []
        self._timestamps_ms: list[int] = []
        self._face_detected: list[bool] = []
        self._illumination_valid: list[bool] = []
        self._forehead_rgb: list[np.ndarray] = []
        self._left_cheek_rgb: list[np.ndarray] = []
        self._right_cheek_rgb: list[np.ndarray] = []
        self._combined_rgb: list[np.ndarray] = []
        self._mean_luminance: list[float] = []
        self._illumination_uniformity: list[float] = []
        self._overexposed_ratio: list[float] = []
        self._underexposed_ratio: list[float] = []

    def open(self) -> ROISignalExporter:
        self.npz_path.parent.mkdir(parents=True, exist_ok=True)
        return self

    def write_frame(self, roi_result: ROISignalResult) -> None:
        self._frame_indices.append(roi_result.frame_index)
        self._timestamps_ms.append(roi_result.timestamp_ms)
        self._face_detected.append(bool(roi_result.face_detected))
        self._illumination_valid.append(bool(roi_result.illumination_valid))
        self._forehead_rgb.append(roi_result.forehead_rgb)
        self._left_cheek_rgb.append(roi_result.left_cheek_rgb)
        self._right_cheek_rgb.append(roi_result.right_cheek_rgb)
        self._combined_rgb.append(roi_result.combined_rgb)
        self._mean_luminance.append(roi_result.mean_luminance)
        self._illumination_uniformity.append(roi_result.illumination_uniformity)
        self._overexposed_ratio.append(roi_result.overexposed_ratio)
        self._underexposed_ratio.append(roi_result.underexposed_ratio)

    def close(self) -> None:
        if self._frame_indices:
            frame_indices = np.asarray(self._frame_indices, dtype=np.int64)
            timestamps_ms = np.asarray(self._timestamps_ms, dtype=np.int64)
            face_detected = np.asarray(self._face_detected, dtype=bool)
            illumination_valid = np.asarray(self._illumination_valid, dtype=bool)
            forehead = np.stack(self._forehead_rgb, axis=0).astype(np.float32)
            left_cheek = np.stack(self._left_cheek_rgb, axis=0).astype(np.float32)
            right_cheek = np.stack(self._right_cheek_rgb, axis=0).astype(np.float32)
            combined = np.stack(self._combined_rgb, axis=0).astype(np.float32)
            mean_luminance = np.asarray(self._mean_luminance, dtype=np.float32)
            illumination_uniformity = np.asarray(
                self._illumination_uniformity, dtype=np.float32
            )
            overexposed_ratio = np.asarray(self._overexposed_ratio, dtype=np.float32)
            underexposed_ratio = np.asarray(self._underexposed_ratio, dtype=np.float32)
        else:
            frame_indices = np.empty((0,), dtype=np.int64)
            timestamps_ms = np.empty((0,), dtype=np.int64)
            face_detected = np.empty((0,), dtype=bool)
            illumination_valid = np.empty((0,), dtype=bool)
            forehead = np.empty((0, 3), dtype=np.float32)
            left_cheek = np.empty((0, 3), dtype=np.float32)
            right_cheek = np.empty((0, 3), dtype=np.float32)
            combined = np.empty((0, 3), dtype=np.float32)
            mean_luminance = np.empty((0,), dtype=np.float32)
            illumination_uniformity = np.empty((0,), dtype=np.float32)
            overexposed_ratio = np.empty((0,), dtype=np.float32)
            underexposed_ratio = np.empty((0,), dtype=np.float32)

        np.savez_compressed(
            self.npz_path,
            frame_indices=frame_indices,
            timestamps_ms=timestamps_ms,
            face_detected=face_detected,
            illumination_valid=illumination_valid,
            forehead=forehead,
            left_cheek=left_cheek,
            right_cheek=right_cheek,
            combined=combined,
            mean_luminance=mean_luminance,
            illumination_uniformity=illumination_uniformity,
            overexposed_ratio=overexposed_ratio,
            underexposed_ratio=underexposed_ratio,
        )

    def __enter__(self) -> ROISignalExporter:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def export_cardiac_results(
    result: CardiacAnalysisResult,
    metrics_npz_path: Path,
    summary_json_path: Path,
) -> None:
    """Write ``cardiac_metrics.npz`` and ``cardiac_summary.json``."""
    metrics_npz_path = Path(metrics_npz_path)
    summary_json_path = Path(summary_json_path)
    metrics_npz_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        metrics_npz_path,
        filtered_bvp=result.filtered_bvp,
        timestamps_uniform_ms=result.timestamps_uniform_ms,
        fs=np.asarray(result.fs, dtype=np.float32),
        window_times_s=result.window_times_s,
        window_bpms=result.window_bpms,
        window_snrs_db=result.window_snrs_db,
        window_quality_scores=result.window_quality_scores,
        ibi_ms=result.ibi_ms,
        resp_waveform=result.resp_waveform,
    )
    summary_json_path.write_text(
        json.dumps(result.to_summary_dict(), indent=2),
        encoding="utf-8",
    )


class FaceSkinExporter:
    """Context-managed writer for ``face_skin_metrics.npz``."""

    def __init__(self, npz_path: Path) -> None:
        self.npz_path = Path(npz_path)
        self._frame_indices: list[int] = []
        self._timestamps_ms: list[int] = []
        self._yaw: list[float] = []
        self._pitch: list[float] = []
        self._roll: list[float] = []
        self._motion: list[float] = []
        self._face_quality: list[float] = []
        self._lab_l: list[float] = []
        self._lab_a: list[float] = []
        self._lab_b: list[float] = []
        self._ita: list[float] = []
        self._melanin: list[float] = []
        self._erythema: list[float] = []
        self._pallor_score: list[float] = []
        self._pallor_detected: list[bool] = []
        self._eyebrow_raise: list[float] = []
        self._mouth_aspect_ratio: list[float] = []
        self._facial_micro_motion: list[float] = []
        self._mean_ear: list[float] = []
        self._gaze_yaw: list[float] = []
        self._gaze_pitch: list[float] = []
        self._gaze_stability: list[float] = []

    def open(self) -> FaceSkinExporter:
        self.npz_path.parent.mkdir(parents=True, exist_ok=True)
        return self

    def write_frame(
        self, face_res: FaceDynamicsResult, skin_res: SkinAnalysisResult
    ) -> None:
        self._frame_indices.append(face_res.frame_index)
        self._timestamps_ms.append(face_res.timestamp_ms)
        self._yaw.append(face_res.yaw_deg)
        self._pitch.append(face_res.pitch_deg)
        self._roll.append(face_res.roll_deg)
        self._motion.append(face_res.head_motion_deg_s)
        self._face_quality.append(face_res.face_quality_score)
        self._lab_l.append(skin_res.lab_l)
        self._lab_a.append(skin_res.lab_a)
        self._lab_b.append(skin_res.lab_b)
        self._ita.append(skin_res.ita_deg)
        self._melanin.append(skin_res.melanin_index)
        self._erythema.append(skin_res.erythema_index)
        self._pallor_score.append(skin_res.pallor_score)
        self._pallor_detected.append(bool(skin_res.pallor_detected))
        self._eyebrow_raise.append(face_res.eyebrow_raise)
        self._mouth_aspect_ratio.append(face_res.mouth_aspect_ratio)
        self._facial_micro_motion.append(face_res.facial_micro_motion)
        self._mean_ear.append(face_res.mean_ear)
        self._gaze_yaw.append(face_res.gaze_yaw)
        self._gaze_pitch.append(face_res.gaze_pitch)
        self._gaze_stability.append(face_res.gaze_stability)

    def close(self) -> None:
        self.npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.npz_path,
            frame_indices=np.asarray(self._frame_indices, dtype=np.int64),
            timestamps_ms=np.asarray(self._timestamps_ms, dtype=np.int64),
            yaw_deg=np.asarray(self._yaw, dtype=np.float32),
            pitch_deg=np.asarray(self._pitch, dtype=np.float32),
            roll_deg=np.asarray(self._roll, dtype=np.float32),
            head_motion_deg_s=np.asarray(self._motion, dtype=np.float32),
            face_quality_score=np.asarray(self._face_quality, dtype=np.float32),
            lab_l=np.asarray(self._lab_l, dtype=np.float32),
            lab_a=np.asarray(self._lab_a, dtype=np.float32),
            lab_b=np.asarray(self._lab_b, dtype=np.float32),
            ita_deg=np.asarray(self._ita, dtype=np.float32),
            melanin_index=np.asarray(self._melanin, dtype=np.float32),
            erythema_index=np.asarray(self._erythema, dtype=np.float32),
            pallor_score=np.asarray(self._pallor_score, dtype=np.float32),
            pallor_detected=np.asarray(self._pallor_detected, dtype=bool),
            eyebrow_raise=np.asarray(self._eyebrow_raise, dtype=np.float32),
            mouth_aspect_ratio=np.asarray(self._mouth_aspect_ratio, dtype=np.float32),
            facial_micro_motion=np.asarray(self._facial_micro_motion, dtype=np.float32),
            mean_ear=np.asarray(self._mean_ear, dtype=np.float32),
            gaze_yaw=np.asarray(self._gaze_yaw, dtype=np.float32),
            gaze_pitch=np.asarray(self._gaze_pitch, dtype=np.float32),
            gaze_stability=np.asarray(self._gaze_stability, dtype=np.float32),
        )

    def __enter__(self) -> FaceSkinExporter:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def export_vitals_summary(
    summary_path: Path,
    cardiac_result: CardiacAnalysisResult,
    *,
    mean_face_quality: float,
    mean_ita_deg: float,
    mean_pallor_score: float,
    pallor_detected: bool,
    blink_count: int = 0,
    blink_rate_bpm: float = 0.0,
    perclos: float = 0.0,
    mean_gaze_stability: float = float("nan"),
    mean_facial_micro_motion: float = float("nan"),
) -> None:
    """Write unified ``vitals_summary.json`` combining all 16 RoboScope features."""
    payload = dict(cardiac_result.to_summary_dict())
    payload["face_and_skin"] = {
        "mean_face_quality_score": round(float(mean_face_quality), 4)
        if np.isfinite(mean_face_quality)
        else None,
        "mean_ita_deg": round(float(mean_ita_deg), 2)
        if np.isfinite(mean_ita_deg)
        else None,
        "mean_pallor_score": round(float(mean_pallor_score), 4)
        if np.isfinite(mean_pallor_score)
        else None,
        "pallor_detected": bool(pallor_detected),
    }
    payload["eye_and_dynamics"] = {
        "blink_count": int(blink_count),
        "blink_rate_bpm": round(float(blink_rate_bpm), 2),
        "perclos": round(float(perclos), 4),
        "mean_gaze_stability": round(float(mean_gaze_stability), 4)
        if np.isfinite(mean_gaze_stability)
        else None,
        "mean_facial_micro_motion": round(float(mean_facial_micro_motion), 5)
        if np.isfinite(mean_facial_micro_motion)
        else None,
    }
    Path(summary_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
