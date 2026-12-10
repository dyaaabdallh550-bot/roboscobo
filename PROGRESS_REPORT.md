# RoboScope — Technical Progress & Validation Report

**Project:** RoboScope (Camera-Based Health Analysis Pipeline)  
**Date:** December 5, 2026  
**Scope:** Features #1 (Face Detection & Tracking), #3 (ROI Extraction & Illumination), #7 (Heart Rate Estimation), #8 (Blood Volume Pulse Extraction), and #11 (Signal Quality Assessment)

---

## 1. System Overview & Architecture

RoboScope is a modular, single-pass computer vision and biomedical signal processing pipeline for non-contact physiological monitoring from RGB video. Rather than running redundant face detectors per feature, RoboScope extracts **478 facial landmarks** once per frame and streams them to downstream modules.

### End-to-End Pipeline Flow
```text
Video Input (.mp4 / .avi / .mov / Live Webcam --camera)
   │
   ▼
[1] Sequential Video Ingestion (roboscope/video_io.py)
   │  Preserves frame order & strictly monotonic millisecond timestamps
   ▼
[2] Face Detection & Tracking (roboscope/face_tracker.py)
   │  MediaPipe FaceLandmarker (Tasks API, VIDEO mode, 478 landmarks)
   │  State machine: NO_FACE -> DETECTED -> FACE_LOST -> REACQUIRED
   ▼
[3] Facial ROI Extraction & Illumination (roboscope/roi_extraction.py)
   │  Forehead, Left Cheek, Right Cheek, and Combined Skin ROI
   │  BGR -> RGB & YCrCb luminance, exposure & uniformity checks
   ▼
[4] Cardiac rPPG Signal Processing (roboscope/rppg_cardiac.py)
   │  Uniform resampling -> POS / CHROM / GREEN BVP -> Butterworth Bandpass
   │  -> Welch PSD Heart Rate (BPM) & Frequency-Domain SNR / Quality Score
   ▼
[5] Visualization & Export (roboscope/visualization.py, exporters.py)
      • Annotated video (*_annotated.<ext>)
      • landmarks.npz, tracking_summary.csv
      • roi_signals.npz, cardiac_metrics.npz, cardiac_summary.json
```

### Core Modules in `roboscope/`
| File | Role |
| :--- | :--- |
| [main.py](file:///D:/GP/main.py) | CLI entry point supporting prerecorded videos (`--input`), live webcam (`--camera`, `--duration`), `--extract-roi`, `--draw-roi`, `--extract-hr`, `--rppg-method`, and `--ground-truth` evaluation. |
| [roboscope/config.py](file:///D:/GP/roboscope/config.py) | Immutable configuration dataclasses (`FaceTrackerConfig`, `VisualizationConfig`, `ROIExtractionConfig`, `CardiacRPPGConfig`, `PipelineConfig`). |
| [roboscope/data_types.py](file:///D:/GP/roboscope/data_types.py) | Shared data contracts (`FrameTrackingResult`, `FaceBoundingBox`, `TrackingStatus`, `ROISignalResult`, `TrackingSessionSummary`). |
| [roboscope/model_manager.py](file:///D:/GP/roboscope/model_manager.py) | Local validation and SHA-256 checksum-verified download of `models/face_landmarker.task`. |
| [roboscope/face_tracker.py](file:///D:/GP/roboscope/face_tracker.py) | MediaPipe `FaceLandmarker` (`RunningMode.VIDEO`) wrapper, 478-landmark NumPy projection, bounding box calculation, and missing-face/reacquisition tracking. |
| [roboscope/video_io.py](file:///D:/GP/roboscope/video_io.py) | `SequentialVideoReader` (`.mp4`, `.avi`, `.mov`), `WebcamVideoReader` (live `cv2.VideoCapture`), and `AnnotatedVideoWriter`. |
| [roboscope/roi_extraction.py](file:///D:/GP/roboscope/roi_extraction.py) | Anatomical polygon masking for Forehead, Left Cheek, Right Cheek, and Combined Skin ROI, plus luminance and exposure quality metrics. |
| [roboscope/rppg_cardiac.py](file:///D:/GP/roboscope/rppg_cardiac.py) | `POS`, `CHROM`, and `GREEN` BVP extraction, zero-phase Butterworth bandpass filtering, Welch PSD Heart Rate estimation, and SNR-based signal quality scoring. |
| [roboscope/visualization.py](file:///D:/GP/roboscope/visualization.py) | Renders bounding boxes, 478 landmarks (+ iris highlights), optional ROI polygons, tracking status, frame index, and processing FPS. |
| [roboscope/exporters.py](file:///D:/GP/roboscope/exporters.py) | Exports compressed NumPy archives (`landmarks.npz`, `roi_signals.npz`, `cardiac_metrics.npz`), `tracking_summary.csv`, and `cardiac_summary.json`. |
| [roboscope/pipeline.py](file:///D:/GP/roboscope/pipeline.py) | Single-pass orchestrator (`run_face_tracking_pipeline`) and reusable `iter_video_tracking(...)` generator for downstream modules. |

---

## 2. Signal Processing & Algorithms Implemented

### A. Facial ROI Tracking & Illumination (Feature #3)
- **Anatomical Polygons:** Using MediaPipe's 478-landmark mesh, three skin regions are defined and clipped strictly to frame boundaries:
  - **Forehead:** Indices `(109, 10, 338, 297, 336, 9, 107, 67)` (excluding eyebrows and hairline).
  - **Left Cheek:** Indices `(280, 346, 347, 348, 349, 350, 357, 411, 425, 266)`.
  - **Right Cheek:** Indices `(50, 117, 118, 119, 120, 121, 128, 187, 205, 36)`.
  - **Combined Skin ROI:** Binary union mask of all three regions.
- **Illumination & Exposure Metrics:** Per frame, `mean_luminance` (YCrCb `Y` channel), `illumination_uniformity`, `overexposed_ratio` (`> 245`), `underexposed_ratio` (`< 25`), and `illumination_valid` are computed. Missing-face frames propagate `NaN` rather than fabricating values.

### B. BVP Extraction & Filtering (Feature #8)
1. **Uniform Resampling:** Actual sampling rate $f_s$ is estimated from median $\Delta t$ of `timestamps_ms`, and valid RGB samples are linearly interpolated onto a uniform time grid.
2. **BVP Algorithms (1.6 s sliding overlap-add windows):**
   - **POS (Plane-Orthogonal-to-Skin, Wang et al., 2017):** Temporal normalization $C_n(t) = C(t)/\mu(C) - 1$, projection $S_1 = G_n - B_n$, $S_2 = G_n + B_n - 2R_n$, $\alpha = \sigma(S_1)/\sigma(S_2)$, $h = S_1 + \alpha S_2$.
   - **CHROM (Chrominance-based, De Haan & Jeanne, 2013):** $X_s = 3R_n - 2G_n$, $Y_s = 1.5R_n + G_n - 1.5B_n$, $S = X_s - (\sigma(X_s)/\sigma(Y_s)) Y_s$.
   - **GREEN:** Normalized and linearly detrended green channel.
3. **Bandpass Filtering:** Zero-phase 4th-order Butterworth bandpass filter (`scipy.signal.butter` + `filtfilt`) over **0.7 Hz – 3.5 Hz** (42–210 BPM).

### C. Heart Rate (Feature #7) & Signal Quality (Feature #11)
- **Heart Rate (BPM):** Estimated via **Welch Power Spectral Density (`scipy.signal.welch`)** with zero-padding ($\le 0.25\text{ BPM}$ bin resolution) both overall and across sliding windows (10 s window, 1 s step): $\text{BPM} = 60 \times f_{\text{peak}}$.
- **SNR & Quality Score:** Frequency-domain **SNR (dB)** compares spectral power within $\pm 0.15\text{ Hz}$ of $f_{\text{peak}}$ and its first harmonic ($2 f_{\text{peak}}$) against remaining noise power in `[0.7, 3.5] Hz`. This is combined with `valid_face_ratio` and `valid_illumination_ratio` into `quality_score` $\in [0, 1]$ and boolean `is_reliable`.

### D. Feature Implementation Status
- **Implemented:** #1 Face Detection & Tracking (plus `--camera` live capture), #3 ROI Extraction & Illumination, #7 Heart Rate Estimation, #8 Blood Volume Pulse (POS, CHROM, GREEN), #11 Signal Quality Assessment.
- **Planned:** #2 Head Pose Estimation, #4 Face Quality Assessment, #6 Eye Detection & Gaze Estimation, #9 HRV/PRV, #10 Cardiac Workload, #12–#14 Respiration, #15–#16 Skin Color & Pallor.

---

## 3. Validation & Benchmark Methodology (UBFC-rPPG)

To validate physiological accuracy objectively before hardware integration, we benchmarked RoboScope offline against **UBFC-rPPG Dataset 2** (`test_ubfc\vid.avi`), which pairs uncompressed 640×480 facial video with synchronized contact pulse oximeter ground truth (`ground_truth.txt`: row 0 = PPG, row 1 = HR BPM, row 2 = timestamps).

**CLI Command Executed:**
```powershell
py -3.12 main.py --input test_ubfc\vid.avi --extract-hr --rppg-method pos
```
*(When `ground_truth.txt` is supplied via `--ground-truth path\to\ground_truth.txt`, `main.py` automatically interpolates ground-truth HR onto the pipeline's sliding window timestamps and reports **MAE** and **RMSE** in BPM.)*

---

## 4. Engineering Challenges Solved

- **OpenCV 5.1.0 `CAP_FFMPEG` Crash on Uncompressed `.avi`:**
  - *Symptom:* Running `main.py` on `test_ubfc\vid.avi` exited with code `1` and zero terminal output.
  - *Root Cause:* OpenCV 5.1.0's default `CAP_FFMPEG` backend threw an unhandled native C++ exception (`Unknown C++ exception from OpenCV code`) on `cap.read()` for UBFC-rPPG's uncompressed `.avi` stream.
  - *Resolution:* Updated `SequentialVideoReader.open()` in [roboscope/video_io.py](file:///D:/GP/roboscope/video_io.py) to open `.avi` files with `cv2.CAP_MSMF` (Windows Media Foundation) first, buffering the probed first frame so frame `0` is preserved, and added `cv2.error` handling in [main.py](file:///D:/GP/main.py).

---

## 5. Quantitative Test Results & Performance Metrics

### UBFC-rPPG Benchmark (`test_ubfc\vid.avi`, POS Method)
| Metric | Measured Result |
| :--- | :--- |
| **Total Frames Processed** | `2,032 / 2,032` (0 missing frames, 0 loss events) |
| **Mean Processing Speed** | `111.64 FPS` |
| **Estimated Overall Heart Rate** | `112.00 BPM` |
| **Ground-Truth Mean Heart Rate** | `~111.30 BPM` (error `~0.70 BPM`) |
| **Cardiac SNR** | `3.07 dB` |
| **Signal Quality Score** | `0.538` |
| **Reliable Flag** | `True` |

### Automated Test Suite (`py -3.12 -m pytest -v`)
- **24 / 24 unit and integration tests passing** (`5.12s`), covering:
  - MediaPipe model checksum verification & `VIDEO` mode inference
  - 478-landmark extraction, bounding boxes, monotonic timestamps, and missing-face/reacquisition state transitions
  - `.mp4`, `.avi`, `.mov`, and mocked webcam capture (`WebcamVideoReader`)
  - Synthetic ROI RGB recovery, polygon clipping, and exposure flags
  - 72 BPM recovery within $\pm 1.5\text{ BPM}$ for `POS`, `CHROM`, and `GREEN`, plus white-noise unreliability and CLI export verification

---

## 6. Next Steps
1. Run full frame-by-frame **MAE** and **RMSE** evaluation using `--ground-truth` across multiple UBFC-rPPG subjects.
2. Benchmark **POS vs. CHROM vs. GREEN** accuracy and SNR across subjects and motion/illumination conditions.
3. Implement remaining pipeline features (#2 Head Pose, #9 HRV/PRV, #12–#14 Respiration) and integrate the target UVC camera hardware.

