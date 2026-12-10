"""Tests for compressed NumPy (.npz) and CSV tracking exporters."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from roboscope.config import EXPECTED_LANDMARK_COUNT, FaceTrackerConfig
from roboscope.exporters import SUMMARY_CSV_FIELDNAMES, TrackingExporters
from roboscope.face_tracker import FaceLandmarkerTracker
from tests.helpers import ScriptedFakeLandmarker, make_fake_mediapipe_face


def test_exporters_preserve_order_and_nan_for_missing_faces(
    tmp_path: Path, dummy_bgr_frame: np.ndarray
) -> None:
    face = make_fake_mediapipe_face()
    fake_detector = ScriptedFakeLandmarker([[face], [], [face]])
    npz_path = tmp_path / "landmarks.npz"
    csv_path = tmp_path / "tracking_summary.csv"

    with (
        FaceLandmarkerTracker(
            FaceTrackerConfig(), detector_factory=lambda _cfg: fake_detector
        ) as tracker,
        TrackingExporters(npz_path, csv_path) as exporters,
    ):
        for idx, ts in enumerate((0, 33, 66)):
            res = tracker.process_frame(dummy_bgr_frame, frame_index=idx, timestamp_ms=ts)
            exporters.write_frame(res)

    assert npz_path.is_file()
    with np.load(npz_path) as archive:
        assert list(archive["frame_indices"]) == [0, 1, 2]
        assert list(archive["timestamps_ms"]) == [0, 33, 66]
        assert archive["face_detected"].dtype == bool
        assert list(archive["face_detected"]) == [True, False, True]

        bboxes = archive["bounding_boxes"]
        assert bboxes.shape == (3, 6)
        assert bboxes.dtype == np.float32
        assert np.isfinite(bboxes[0]).all()
        assert np.isnan(bboxes[1]).all()
        assert np.isfinite(bboxes[2]).all()

        lms = archive["landmarks"]
        assert lms.shape == (3, EXPECTED_LANDMARK_COUNT, 5)
        assert lms.dtype == np.float32
        assert np.isfinite(lms[0]).all()
        assert np.isnan(lms[1]).all()
        assert np.isfinite(lms[2]).all()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == SUMMARY_CSV_FIELDNAMES
        rows = list(reader)

    assert len(rows) == 3
    assert [int(r["frame_index"]) for r in rows] == [0, 1, 2]
    assert [int(r["timestamp_ms"]) for r in rows] == [0, 33, 66]
    assert rows[1]["face_detected"] == "False"
    assert rows[1]["num_landmarks"] == "0"
    assert rows[1]["bbox_x_min"] == ""
    assert rows[2]["status"] == "REACQUIRED"
