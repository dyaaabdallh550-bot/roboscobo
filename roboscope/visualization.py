"""Visualization utilities for RoboScope Face Detection & Tracking."""

from __future__ import annotations

import cv2
import numpy as np

from roboscope.config import VisualizationConfig
from roboscope.data_types import FrameTrackingResult, ROISignalResult, TrackingStatus

# MediaPipe 478-landmark iris indices (468..477)
IRIS_LANDMARK_INDICES = frozenset(range(468, 478))

STATUS_COLORS: dict[TrackingStatus, tuple[int, int, int]] = {
    TrackingStatus.DETECTED: (80, 210, 100),     # Green
    TrackingStatus.REACQUIRED: (0, 215, 255),    # Amber/Cyan-Yellow
    TrackingStatus.FACE_LOST: (60, 80, 240),     # Red
    TrackingStatus.NO_FACE: (160, 160, 160),     # Gray
}

LANDMARK_COLOR = (230, 200, 90)
IRIS_COLOR = (255, 255, 255)
HUD_BG_COLOR = (22, 24, 28)
HUD_BORDER_COLOR = (80, 88, 96)
HUD_TEXT_COLOR = (242, 244, 246)


def draw_tracking_overlay(
    frame_bgr: np.ndarray,
    result: FrameTrackingResult,
    config: VisualizationConfig | None = None,
    *,
    total_frames_hint: int | None = None,
    roi_result: ROISignalResult | None = None,
) -> np.ndarray:
    """Render bounding box, 478 facial landmarks, status, frame number, and FPS."""
    cfg = config or VisualizationConfig()
    annotated = frame_bgr.copy()
    height, width = annotated.shape[:2]
    status_color = STATUS_COLORS[result.status]

    if result.face_detected and result.pixel_landmarks is not None:
        if cfg.draw_landmarks:
            pts = np.rint(result.pixel_landmarks).astype(np.int32)
            for idx in range(result.num_landmarks):
                px = int(np.clip(pts[idx, 0], 0, width - 1))
                py = int(np.clip(pts[idx, 1], 0, height - 1))
                if cfg.draw_iris_highlights and idx in IRIS_LANDMARK_INDICES:
                    cv2.circle(annotated, (px, py), cfg.iris_radius, IRIS_COLOR, -1)
                else:
                    cv2.circle(annotated, (px, py), cfg.landmark_radius, LANDMARK_COLOR, -1)

        if cfg.draw_bounding_box and result.bounding_box is not None:
            x1, y1, x2, y2 = result.bounding_box.to_int_tuple()
            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width - 1, x2))
            y2 = max(0, min(height - 1, y2))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), status_color, 2)
            bbox_label = (
                f"Patient Face ({int(round(result.bounding_box.width))}x"
                f"{int(round(result.bounding_box.height))})"
            )
            label_y = max(18, y1 - 8)
            cv2.putText(
                annotated,
                bbox_label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                status_color,
                1,
                cv2.LINE_AA,
            )

    if (
        cfg.draw_roi_polygons
        and roi_result is not None
        and roi_result.polygons is not None
    ):
        roi_colors = {
            "forehead": (255, 200, 0),
            "left_cheek": (80, 220, 120),
            "right_cheek": (80, 220, 120),
        }
        for name, poly in roi_result.polygons.items():
            color = roi_colors.get(name, (255, 255, 0))
            cv2.polylines(annotated, [poly], isClosed=True, color=color, thickness=2)

    if cfg.draw_status_hud:
        _draw_hud(annotated, result, status_color, total_frames_hint=total_frames_hint)

    return annotated


def _draw_hud(
    frame_bgr: np.ndarray,
    result: FrameTrackingResult,
    status_color: tuple[int, int, int],
    *,
    total_frames_hint: int | None = None,
) -> None:
    """Draw a compact, readable top-left status overlay."""
    frame_height, frame_width = frame_bgr.shape[:2]
    scale = float(np.clip(min(frame_width / 640.0, frame_height / 480.0), 0.55, 1.15))
    panel_x = 10
    panel_y = 10
    panel_w = min(frame_width - 20, round(300 * scale))
    panel_h = min(frame_height - 20, round(96 * scale))
    if panel_w <= 20 or panel_h <= 20:
        return

    roi = frame_bgr[panel_y : panel_y + panel_h, panel_x : panel_x + panel_w]
    bg = np.full_like(roi, HUD_BG_COLOR)
    cv2.addWeighted(bg, 0.72, roi, 0.28, 0.0, dst=roi)
    cv2.rectangle(
        frame_bgr,
        (panel_x, panel_y),
        (panel_x + panel_w - 1, panel_y + panel_h - 1),
        HUD_BORDER_COLOR,
        1,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.38, 0.48 * scale)
    line_gap = max(18, round(22 * scale))
    text_x = panel_x + 10
    y0 = panel_y + round(24 * scale)

    frame_text = (
        f"Frame: {result.frame_index}/{total_frames_hint}"
        if total_frames_hint and total_frames_hint > 0
        else f"Frame: {result.frame_index}"
    )

    cv2.putText(
        frame_bgr,
        f"Status: {result.status.value}",
        (text_x, y0),
        font,
        font_scale,
        status_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr,
        f"{frame_text}  |  t={result.timestamp_ms} ms",
        (text_x, y0 + line_gap),
        font,
        font_scale,
        HUD_TEXT_COLOR,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr,
        f"FPS: {result.processing_fps:.1f}  |  Landmarks: {result.num_landmarks}",
        (text_x, y0 + 2 * line_gap),
        font,
        font_scale,
        HUD_TEXT_COLOR,
        1,
        cv2.LINE_AA,
    )

