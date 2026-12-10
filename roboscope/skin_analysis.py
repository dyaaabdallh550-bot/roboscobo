"""Skin color analysis (#15) and facial pallor detection (#16)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from roboscope.data_types import ROISignalResult


@dataclass(frozen=True)
class SkinAnalysisResult:
    """Per-frame skin color descriptors and pallor assessment."""

    frame_index: int
    timestamp_ms: int
    face_detected: bool
    lab_l: float
    lab_a: float
    lab_b: float
    ita_deg: float
    melanin_index: float
    erythema_index: float
    pallor_score: float
    pallor_detected: bool


class SkinAnalyzer:
    """Compute CIE L*a*b*, ITA, melanin, erythema, and pallor from skin ROIs."""

    def __init__(self, pallor_threshold: float = 0.65) -> None:
        self.pallor_threshold = float(pallor_threshold)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        roi_result: ROISignalResult,
    ) -> SkinAnalysisResult:
        """Analyze skin color and pallor on valid combined ROI pixels."""
        if not roi_result.face_detected or roi_result.polygons is None:
            nan = float("nan")
            return SkinAnalysisResult(
                frame_index=roi_result.frame_index,
                timestamp_ms=roi_result.timestamp_ms,
                face_detected=False,
                lab_l=nan,
                lab_a=nan,
                lab_b=nan,
                ita_deg=nan,
                melanin_index=nan,
                erythema_index=nan,
                pallor_score=nan,
                pallor_detected=False,
            )

        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in roi_result.polygons.values():
            cv2.fillPoly(mask, [poly], 255)
        bool_mask = mask > 0

        if not np.any(bool_mask):
            nan = float("nan")
            return SkinAnalysisResult(
                frame_index=roi_result.frame_index,
                timestamp_ms=roi_result.timestamp_ms,
                face_detected=True,
                lab_l=nan,
                lab_a=nan,
                lab_b=nan,
                ita_deg=nan,
                melanin_index=nan,
                erythema_index=nan,
                pallor_score=nan,
                pallor_detected=False,
            )

        lab_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        lab_pixels = lab_frame[bool_mask].astype(np.float64)
        lab_l = float(np.mean(lab_pixels[:, 0]) * (100.0 / 255.0))
        lab_a = float(np.mean(lab_pixels[:, 1]) - 128.0)
        lab_b = float(np.mean(lab_pixels[:, 2]) - 128.0)

        ita_deg = float(np.degrees(np.arctan2(lab_l - 50.0, lab_b + 1e-6)))

        bgr_pixels = frame_bgr[bool_mask].astype(np.float64)
        mean_g = max(1.0, float(np.mean(bgr_pixels[:, 1])))
        mean_r = max(1.0, float(np.mean(bgr_pixels[:, 2])))

        melanin_index = float(100.0 * np.log10(255.0 / mean_g))
        erythema_index = float(100.0 * np.log10(mean_r / mean_g))

        # Low a* (reduced hemoglobin redness) normalized against illumination
        illum_scale = float(np.clip(lab_l / 60.0, 0.7, 1.3))
        adjusted_a = lab_a / illum_scale
        pallor_score = float(np.clip((12.0 - adjusted_a) / 14.0, 0.0, 1.0))
        pallor_detected = bool(pallor_score >= self.pallor_threshold)

        return SkinAnalysisResult(
            frame_index=roi_result.frame_index,
            timestamp_ms=roi_result.timestamp_ms,
            face_detected=True,
            lab_l=lab_l,
            lab_a=lab_a,
            lab_b=lab_b,
            ita_deg=ita_deg,
            melanin_index=melanin_index,
            erythema_index=erythema_index,
            pallor_score=pallor_score,
            pallor_detected=pallor_detected,
        )

