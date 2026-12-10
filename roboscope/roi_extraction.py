"""Facial ROI extraction and illumination quality assessment (RoboScope Feature #3)."""

from __future__ import annotations

import cv2
import numpy as np

from roboscope.config import ROIExtractionConfig
from roboscope.data_types import FrameTrackingResult, ROISignalResult

# Well-established MediaPipe 478-landmark anatomical ROI polygons
FOREHEAD_LANDMARK_INDICES: tuple[int, ...] = (109, 10, 338, 297, 336, 9, 107, 67)
LEFT_CHEEK_LANDMARK_INDICES: tuple[int, ...] = (
    280,
    346,
    347,
    348,
    349,
    350,
    357,
    411,
    425,
    266,
)
RIGHT_CHEEK_LANDMARK_INDICES: tuple[int, ...] = (
    50,
    117,
    118,
    119,
    120,
    121,
    128,
    187,
    205,
    36,
)

ROI_LANDMARK_MAP: dict[str, tuple[int, ...]] = {
    "forehead": FOREHEAD_LANDMARK_INDICES,
    "left_cheek": LEFT_CHEEK_LANDMARK_INDICES,
    "right_cheek": RIGHT_CHEEK_LANDMARK_INDICES,
}


def _nan_rgb() -> np.ndarray:
    return np.full((3,), np.nan, dtype=np.float32)


def _extract_clipped_polygon(
    pixel_landmarks: np.ndarray,
    indices: tuple[int, ...],
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    """Project landmark indices to an integer polygon clipped strictly to frame bounds."""
    pts = np.rint(pixel_landmarks[list(indices), :2]).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, frame_width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, frame_height - 1)
    return pts


def _mean_rgb_from_mask(rgb_frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute mean (R, G, B) over boolean/uint8 mask, or NaN if empty."""
    bool_mask = mask > 0
    if not np.any(bool_mask):
        return _nan_rgb()
    return rgb_frame[bool_mask].mean(axis=0).astype(np.float32)


class ROIExtractor:
    """Extract Forehead, Left/Right Cheek, and Combined RGB + illumination metrics."""

    def __init__(self, config: ROIExtractionConfig | None = None) -> None:
        self.config = config or ROIExtractionConfig()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        tracking_result: FrameTrackingResult,
    ) -> ROISignalResult:
        """Compute per-ROI RGB means and illumination metrics from existing landmarks."""
        if (
            not tracking_result.face_detected
            or tracking_result.pixel_landmarks is None
        ):
            return ROISignalResult(
                frame_index=tracking_result.frame_index,
                timestamp_ms=tracking_result.timestamp_ms,
                face_detected=False,
                illumination_valid=False,
                forehead_rgb=_nan_rgb(),
                left_cheek_rgb=_nan_rgb(),
                right_cheek_rgb=_nan_rgb(),
                combined_rgb=_nan_rgb(),
                mean_luminance=float("nan"),
                illumination_uniformity=float("nan"),
                overexposed_ratio=float("nan"),
                underexposed_ratio=float("nan"),
                polygons=None,
            )

        frame_height, frame_width = frame_bgr.shape[:2]
        polygons: dict[str, np.ndarray] = {}
        masks: dict[str, np.ndarray] = {}

        for name, indices in ROI_LANDMARK_MAP.items():
            poly = _extract_clipped_polygon(
                tracking_result.pixel_landmarks,
                indices,
                frame_width,
                frame_height,
            )
            polygons[name] = poly
            mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
            cv2.fillPoly(mask, [poly], 255)
            masks[name] = mask

        combined_mask = cv2.bitwise_or(
            masks["forehead"],
            cv2.bitwise_or(masks["left_cheek"], masks["right_cheek"]),
        )
        combined_bool = combined_mask > 0
        pixel_count = int(np.count_nonzero(combined_bool))

        if pixel_count < self.config.min_roi_pixels:
            return ROISignalResult(
                frame_index=tracking_result.frame_index,
                timestamp_ms=tracking_result.timestamp_ms,
                face_detected=True,
                illumination_valid=False,
                forehead_rgb=_nan_rgb(),
                left_cheek_rgb=_nan_rgb(),
                right_cheek_rgb=_nan_rgb(),
                combined_rgb=_nan_rgb(),
                mean_luminance=float("nan"),
                illumination_uniformity=float("nan"),
                overexposed_ratio=float("nan"),
                underexposed_ratio=float("nan"),
                polygons=polygons,
            )

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ycrcb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        luminance_channel = ycrcb_frame[:, :, 0]

        forehead_rgb = _mean_rgb_from_mask(rgb_frame, masks["forehead"])
        left_cheek_rgb = _mean_rgb_from_mask(rgb_frame, masks["left_cheek"])
        right_cheek_rgb = _mean_rgb_from_mask(rgb_frame, masks["right_cheek"])
        combined_rgb = _mean_rgb_from_mask(rgb_frame, combined_mask)

        roi_lum = luminance_channel[combined_bool].astype(np.float32)
        mean_luminance = float(np.mean(roi_lum))
        std_luminance = float(np.std(roi_lum))
        illumination_uniformity = float(
            np.clip(1.0 - (std_luminance / (mean_luminance + 1e-6)), 0.0, 1.0)
        )

        roi_rgb_pixels = rgb_frame[combined_bool]
        overexposed_pixels = np.any(
            roi_rgb_pixels > self.config.overexposure_threshold, axis=1
        )
        underexposed_pixels = roi_lum < self.config.underexposure_threshold
        overexposed_ratio = float(np.mean(overexposed_pixels))
        underexposed_ratio = float(np.mean(underexposed_pixels))

        illumination_valid = (
            self.config.min_luminance <= mean_luminance <= self.config.max_luminance
            and overexposed_ratio <= self.config.max_overexposed_ratio
            and underexposed_ratio <= self.config.max_underexposed_ratio
        )

        return ROISignalResult(
            frame_index=tracking_result.frame_index,
            timestamp_ms=tracking_result.timestamp_ms,
            face_detected=True,
            illumination_valid=bool(illumination_valid),
            forehead_rgb=forehead_rgb,
            left_cheek_rgb=left_cheek_rgb,
            right_cheek_rgb=right_cheek_rgb,
            combined_rgb=combined_rgb,
            mean_luminance=mean_luminance,
            illumination_uniformity=illumination_uniformity,
            overexposed_ratio=overexposed_ratio,
            underexposed_ratio=underexposed_ratio,
            polygons=polygons,
        )

