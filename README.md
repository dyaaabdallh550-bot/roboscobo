# RoboScope — Feature #1: Face Detection & Tracking

Modular foundation for the RoboScope Camera Health Analysis pipeline using the **MediaPipe Face Landmarker Tasks API** (`RunningMode.VIDEO`, 478 facial landmarks) for prerecorded RGB videos (`.mp4`, `.avi`, `.mov`).

## Project Structure

- `main.py` — CLI entry point (`python main.py --input path/to/video.mp4`).
- `roboscope/config.py` — Configuration dataclasses (`FaceTrackerConfig`, `VisualizationConfig`, `PipelineConfig`).
- `roboscope/data_types.py` — Shared data contracts (`FrameTrackingResult`, `FaceBoundingBox`, `TrackingStatus`, `TrackingSessionSummary`).
- `roboscope/model_manager.py` — Checksum-verified `face_landmarker.task` download and validation.
- `roboscope/face_tracker.py` — Sequential single-patient MediaPipe `FaceLandmarker` tracker (`VIDEO` mode, 478 landmarks, bounding box, missing-face & reacquisition state machine).
- `roboscope/video_io.py` — Sequential video reader/writer preserving original frame order and strictly monotonic timestamps.
- `roboscope/visualization.py` — Overlays for bounding box, 478 facial + iris landmarks, detection status, frame index, and processing FPS.
- `roboscope/exporters.py` — Streaming `tracking_summary.csv` and compressed `landmarks.npz` (`frame_indices`, `timestamps_ms`, `face_detected`, `bounding_boxes`, and `(N_frames, 478, 5)` float32 landmarks with `NaN` for missing frames).
- `roboscope/pipeline.py` — Pipeline runner and `iter_video_tracking(...)` generator for downstream modules (#2, #3, #4, #6, #15, #16).

## Usage

```bash
python main.py --input path/to/video.mp4
```

If `models/face_landmarker.task` is not yet present locally, pass `--download-model` on first run:

```bash
python main.py --input path/to/video.mp4 --download-model
```

Outputs written to `outputs/` (or `--output-dir`):
1. `<stem>_annotated.<ext>` — Annotated output video.
2. `landmarks.npz` — Compressed NumPy archive containing `frame_indices`, `timestamps_ms`, `face_detected`, `bounding_boxes`, and `(N_frames, 478, 5)` float32 array (`norm_x, norm_y, norm_z, pixel_x, pixel_y`, with `NaN` for missing-face frames).
3. `tracking_summary.csv` — Per-frame detection status, bounding box, landmark count, and timing metrics.


# roboscobo
measure Heart Rate project
