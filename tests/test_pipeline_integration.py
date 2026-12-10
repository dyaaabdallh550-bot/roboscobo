"""Integration tests using the real MediaPipe FaceLandmarker model and pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from roboscope.config import (
    DEFAULT_MODEL_PATH,
    EXPECTED_LANDMARK_COUNT,
    FaceTrackerConfig,
    PipelineConfig,
)
from roboscope.data_types import TrackingStatus
from roboscope.face_tracker import FaceLandmarkerTracker
from roboscope.pipeline import iter_video_tracking, run_face_tracking_pipeline
from roboscope.video_io import AnnotatedVideoWriter
from tests.helpers import ScriptedFakeLandmarker, make_fake_mediapipe_face


def _write_test_video(path: Path, frames: list[np.ndarray], fps: float = 20.0) -> None:
    height, width = frames[0].shape[:2]
    with AnnotatedVideoWriter(path, fps=fps, frame_size=(width, height)) as writer:
        for frame in frames:
            writer.write(frame)


def test_real_mediapipe_model_loads_and_runs_video_mode(tmp_path: Path) -> None:
    if not DEFAULT_MODEL_PATH.is_file():
        pytest.skip("models/face_landmarker.task not present")

    blank_frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(5)]
    video_path = tmp_path / "no_face.mp4"
    _write_test_video(video_path, blank_frames, fps=20.0)

    out_dir = tmp_path / "out"
    summary = run_face_tracking_pipeline(
        PipelineConfig(
            input_video=video_path,
            output_dir=out_dir,
            tracker=FaceTrackerConfig(model_path=DEFAULT_MODEL_PATH),
        )
    )

    assert summary.total_frames == 5
    assert summary.detected_frames == 0
    assert summary.missing_frames == 5
    assert Path(summary.output_video).is_file()
    assert Path(summary.landmarks_npz).is_file()
    assert Path(summary.tracking_summary_csv).is_file()

    with np.load(summary.landmarks_npz) as archive:
        assert list(archive["frame_indices"]) == [0, 1, 2, 3, 4]
        assert list(archive["face_detected"]) == [False] * 5
        assert archive["landmarks"].shape == (5, EXPECTED_LANDMARK_COUNT, 5)
        assert np.isnan(archive["landmarks"]).all()


def test_pipeline_end_to_end_and_reusable_iterator(tmp_path: Path) -> None:
    frames = [np.full((240, 320, 3), 30, dtype=np.uint8) for _ in range(6)]
    video_path = tmp_path / "patient.avi"
    _write_test_video(video_path, frames, fps=24.0)

    face = make_fake_mediapipe_face()
    scripted = [[], [face], [face], [], [face], [face]]

    # 1. Verify reusable generator for downstream modules (#2, #3, #4, #6, #15, #16)
    iter_detector = ScriptedFakeLandmarker(scripted)
    cfg = PipelineConfig(input_video=video_path, output_dir=tmp_path / "out")
    streamed = list(
        iter_video_tracking(
            cfg,
            tracker_factory=lambda c: FaceLandmarkerTracker(
                c.tracker, detector_factory=lambda _tc: iter_detector
            ),
        )
    )
    assert len(streamed) == 6
    assert [res.status for _, res in streamed] == [
        TrackingStatus.NO_FACE,
        TrackingStatus.DETECTED,
        TrackingStatus.DETECTED,
        TrackingStatus.FACE_LOST,
        TrackingStatus.REACQUIRED,
        TrackingStatus.DETECTED,
    ]
    assert all(
        res.num_landmarks == EXPECTED_LANDMARK_COUNT
        for _, res in streamed
        if res.face_detected
    )

    # 2. Verify full pipeline export (annotated video, JSONL, CSV) + frame_hooks
    hook_calls: list[int] = []
    pipe_detector = ScriptedFakeLandmarker(scripted)
    tracker = FaceLandmarkerTracker(
        cfg.tracker, detector_factory=lambda _tc: pipe_detector
    )
    summary = run_face_tracking_pipeline(
        cfg,
        frame_hooks=[lambda _frame, res: hook_calls.append(res.frame_index)],
        tracker=tracker,
    )

    assert hook_calls == [0, 1, 2, 3, 4, 5]
    assert summary.total_frames == 6
    assert summary.detected_frames == 4
    assert summary.missing_frames == 2
    assert summary.loss_events == 1
    assert summary.reacquisition_events == 1
    assert Path(summary.output_video).is_file()

    # Check exported video readable and frame count preserved
    cap = cv2.VideoCapture(summary.output_video)
    exported_count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        exported_count += 1
    cap.release()
    assert exported_count == 6

    with Path(summary.tracking_summary_csv).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    timestamps = [int(r["timestamp_ms"]) for r in rows]
    assert all(b > a for a, b in zip(timestamps, timestamps[1:]))
