"""Unit tests for Feature #3: ROI Extraction & Illumination."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roboscope.config import EXPECTED_LANDMARK_COUNT, ROIExtractionConfig
from roboscope.data_types import FrameTrackingResult, TrackingStatus
from roboscope.exporters import ROISignalExporter
from roboscope.roi_extraction import (
    FOREHEAD_LANDMARK_INDICES,
    LEFT_CHEEK_LANDMARK_INDICES,
    RIGHT_CHEEK_LANDMARK_INDICES,
    ROIExtractor,
)


def _make_tracking_result(
    pixel_landmarks: np.ndarray | None,
    *,
    frame_index: int = 0,
    timestamp_ms: int = 0,
    width: int = 200,
    height: int = 200,
) -> FrameTrackingResult:
    detected = pixel_landmarks is not None
    return FrameTrackingResult(
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        frame_width=width,
        frame_height=height,
        face_detected=detected,
        status=TrackingStatus.DETECTED if detected else TrackingStatus.NO_FACE,
        num_landmarks=EXPECTED_LANDMARK_COUNT if detected else 0,
        normalized_landmarks=None,
        pixel_landmarks=pixel_landmarks,
        bounding_box=None,
        processing_time_ms=1.0,
        processing_fps=1000.0,
    )


def _place_polygon(
    lms: np.ndarray, indices: tuple[int, ...], x1: int, y1: int, x2: int, y2: int
) -> None:
    """Place landmark indices evenly on a rectangle perimeter."""
    n = len(indices)
    for i, idx in enumerate(indices):
        angle = 2.0 * np.pi * i / n
        cx = (x1 + x2) / 2.0 + ((x2 - x1) / 2.0) * np.cos(angle)
        cy = (y1 + y2) / 2.0 + ((y2 - y1) / 2.0) * np.sin(angle)
        lms[idx] = [cx, cy]


def test_exact_rgb_recovery_on_synthetic_colored_rois() -> None:
    lms = np.zeros((EXPECTED_LANDMARK_COUNT, 2), dtype=np.float64)
    _place_polygon(lms, FOREHEAD_LANDMARK_INDICES, 60, 20, 140, 60)
    _place_polygon(lms, LEFT_CHEEK_LANDMARK_INDICES, 120, 100, 170, 150)
    _place_polygon(lms, RIGHT_CHEEK_LANDMARK_INDICES, 30, 100, 80, 150)

    frame_bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    # Paint distinct BGR colors so RGB recovery is exact
    frame_bgr[20:61, 60:141] = (50, 150, 200)    # RGB: (200, 150, 50)
    frame_bgr[100:151, 120:171] = (60, 180, 120) # RGB: (120, 180, 60)
    frame_bgr[100:151, 30:81] = (80, 140, 160)   # RGB: (160, 140, 80)

    extractor = ROIExtractor()
    res = extractor.process_frame(frame_bgr, _make_tracking_result(lms))

    assert res.face_detected is True
    assert res.illumination_valid is True
    np.testing.assert_allclose(res.forehead_rgb, [200.0, 150.0, 50.0], atol=1.0)
    np.testing.assert_allclose(res.left_cheek_rgb, [120.0, 180.0, 60.0], atol=1.0)
    np.testing.assert_allclose(res.right_cheek_rgb, [160.0, 140.0, 80.0], atol=1.0)
    assert np.isfinite(res.combined_rgb).all()
    assert res.overexposed_ratio == pytest.approx(0.0)
    assert res.underexposed_ratio == pytest.approx(0.0)


def test_out_of_bounds_polygon_clipping() -> None:
    lms = np.zeros((EXPECTED_LANDMARK_COUNT, 2), dtype=np.float64)
    _place_polygon(lms, FOREHEAD_LANDMARK_INDICES, -50, -30, 60, 40)
    _place_polygon(lms, LEFT_CHEEK_LANDMARK_INDICES, 150, 150, 260, 250)
    _place_polygon(lms, RIGHT_CHEEK_LANDMARK_INDICES, 20, 100, 80, 160)

    frame_bgr = np.full((200, 200, 3), 128, dtype=np.uint8)
    extractor = ROIExtractor()
    res = extractor.process_frame(frame_bgr, _make_tracking_result(lms))

    assert res.polygons is not None
    for poly in res.polygons.values():
        assert (poly[:, 0] >= 0).all() and (poly[:, 0] < 200).all()
        assert (poly[:, 1] >= 0).all() and (poly[:, 1] < 200).all()
    np.testing.assert_allclose(res.combined_rgb, [128.0, 128.0, 128.0], atol=0.5)


def test_illumination_over_and_under_exposure_flags() -> None:
    lms = np.zeros((EXPECTED_LANDMARK_COUNT, 2), dtype=np.float64)
    _place_polygon(lms, FOREHEAD_LANDMARK_INDICES, 60, 20, 140, 60)
    _place_polygon(lms, LEFT_CHEEK_LANDMARK_INDICES, 120, 100, 170, 150)
    _place_polygon(lms, RIGHT_CHEEK_LANDMARK_INDICES, 30, 100, 80, 150)

    extractor = ROIExtractor(ROIExtractionConfig())

    over_frame = np.full((200, 200, 3), 252, dtype=np.uint8)
    over_res = extractor.process_frame(over_frame, _make_tracking_result(lms))
    assert over_res.illumination_valid is False
    assert over_res.overexposed_ratio == pytest.approx(1.0)

    under_frame = np.full((200, 200, 3), 10, dtype=np.uint8)
    under_res = extractor.process_frame(under_frame, _make_tracking_result(lms))
    assert under_res.illumination_valid is False
    assert under_res.underexposed_ratio == pytest.approx(1.0)


def test_missing_face_propagates_nan_and_exports_npz(tmp_path: Path) -> None:
    lms = np.zeros((EXPECTED_LANDMARK_COUNT, 2), dtype=np.float64)
    _place_polygon(lms, FOREHEAD_LANDMARK_INDICES, 60, 20, 140, 60)
    _place_polygon(lms, LEFT_CHEEK_LANDMARK_INDICES, 120, 100, 170, 150)
    _place_polygon(lms, RIGHT_CHEEK_LANDMARK_INDICES, 30, 100, 80, 150)

    frame_bgr = np.full((200, 200, 3), 120, dtype=np.uint8)
    extractor = ROIExtractor()

    r0 = extractor.process_frame(
        frame_bgr, _make_tracking_result(lms, frame_index=0, timestamp_ms=0)
    )
    r1 = extractor.process_frame(
        frame_bgr, _make_tracking_result(None, frame_index=1, timestamp_ms=33)
    )

    assert r1.face_detected is False
    assert r1.illumination_valid is False
    assert np.isnan(r1.forehead_rgb).all()
    assert np.isnan(r1.combined_rgb).all()
    assert np.isnan(r1.mean_luminance)

    npz_path = tmp_path / "roi_signals.npz"
    with ROISignalExporter(npz_path) as exporter:
        exporter.write_frame(r0)
        exporter.write_frame(r1)

    with np.load(npz_path) as archive:
        assert list(archive["frame_indices"]) == [0, 1]
        assert list(archive["timestamps_ms"]) == [0, 33]
        assert list(archive["face_detected"]) == [True, False]
        assert archive["forehead"].shape == (2, 3)
        assert np.isfinite(archive["forehead"][0]).all()
        assert np.isnan(archive["forehead"][1]).all()
        assert np.isnan(archive["combined"][1]).all()

