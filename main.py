"""CLI entry point for RoboScope Feature #1: Face Detection & Tracking."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from roboscope.config import (
    DEFAULT_MODEL_PATH,
    SUPPORTED_VIDEO_EXTENSIONS,
    CardiacRPPGConfig,
    FaceTrackerConfig,
    PipelineConfig,
    VisualizationConfig,
)
from roboscope.pipeline import run_face_tracking_pipeline


def _probability(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("confidence must be between 0.0 and 1.0")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RoboScope Feature #1: MediaPipe Face Detection & Tracking for prerecorded videos"
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--input",
        type=Path,
        default=None,
        help=f"Path to prerecorded RGB video ({', '.join(SUPPORTED_VIDEO_EXTENSIONS)})",
    )
    source_group.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Webcam device index (e.g., 0) for live capture",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=20.0,
        help="Capture duration in seconds when using --camera (default: 20.0)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for landmarks.npz, tracking_summary.csv, and annotated video (default: outputs)",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=None,
        help="Optional explicit path for the annotated output video",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to MediaPipe face_landmarker.task model (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Download and SHA-256 verify face_landmarker.task if missing",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=_probability,
        default=0.5,
        help="Minimum face detection confidence in [0, 1] (default: 0.5)",
    )
    parser.add_argument(
        "--min-presence-confidence",
        type=_probability,
        default=0.5,
        help="Minimum face presence confidence in [0, 1] (default: 0.5)",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=_probability,
        default=0.5,
        help="Minimum face tracking confidence in [0, 1] (default: 0.5)",
    )
    parser.add_argument(
        "--no-bbox",
        action="store_true",
        help="Disable drawing the face bounding box on the annotated video",
    )
    parser.add_argument(
        "--no-landmarks",
        action="store_true",
        help="Disable drawing the 478 facial landmarks on the annotated video",
    )
    parser.add_argument(
        "--extract-roi",
        action="store_true",
        help="Extract Forehead, Left/Right Cheek, and Combined RGB + illumination to roi_signals.npz",
    )
    parser.add_argument(
        "--draw-roi",
        action="store_true",
        help="Draw the 3 facial ROI polygons on the annotated output video (requires --extract-roi or --extract-hr)",
    )
    parser.add_argument(
        "--extract-hr",
        "--extract-vitals",
        dest="extract_hr",
        action="store_true",
        help="Run cardiac & respiratory rPPG analysis (BVP, HR, HRV, Workload, Respiration, RSA)",
    )
    parser.add_argument(
        "--rppg-method",
        choices=("pos", "chrom", "green"),
        default="pos",
        help="Cardiac rPPG BVP extraction algorithm (default: pos)",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=None,
        help="Optional path to 3-row UBFC-rPPG ground_truth.txt (row 0: PPG, row 1: HR BPM, row 2: timestamps)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live preview window during processing (press 'q' to quit)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    tracker_cfg = FaceTrackerConfig(
        model_path=args.model_path,
        num_faces=1,
        min_face_detection_confidence=args.min_detection_confidence,
        min_face_presence_confidence=args.min_presence_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    viz_cfg = VisualizationConfig(
        draw_bounding_box=not args.no_bbox,
        draw_landmarks=not args.no_landmarks,
        draw_roi_polygons=args.draw_roi,
    )
    pipeline_cfg = PipelineConfig(
        input_video=args.input,
        camera_index=args.camera,
        duration_sec=args.duration,
        output_dir=args.output_dir,
        output_video=args.output_video,
        tracker=tracker_cfg,
        visualization=viz_cfg,
        cardiac=CardiacRPPGConfig(method=args.rppg_method),
        extract_roi=args.extract_roi,
        extract_hr=args.extract_hr,
        show_preview=args.show,
        auto_download_model=args.download_model,
    )

    try:
        summary = run_face_tracking_pipeline(pipeline_cfg)
    except (FileNotFoundError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")

    print("RoboScope Face Detection & Tracking complete:")
    print(f"  Input video:          {summary.input_video}")
    print(f"  Annotated video:      {summary.output_video}")
    print(f"  Landmarks NPZ:        {summary.landmarks_npz}")
    print(f"  Tracking summary CSV: {summary.tracking_summary_csv}")
    print(f"  Total frames:         {summary.total_frames}")
    print(f"  Detected frames:      {summary.detected_frames}")
    print(f"  Missing frames:       {summary.missing_frames}")
    print(f"  Loss events:          {summary.loss_events}")
    print(f"  Reacquisition events: {summary.reacquisition_events}")
    print(f"  Mean processing FPS:  {summary.mean_processing_fps}")
    if summary.roi_signals_npz is not None:
        print(f"  ROI signals NPZ:      {summary.roi_signals_npz}")
    if summary.cardiac_summary_json is not None:
        print(f"  Cardiac metrics NPZ:  {summary.cardiac_metrics_npz}")
        print(f"  Cardiac summary JSON: {summary.cardiac_summary_json}")
        print(f"  Overall Heart Rate:   {summary.overall_bpm:.2f} BPM")
        print(f"  Cardiac SNR:          {summary.cardiac_snr_db:.2f} dB")
        print(f"  Signal Quality Score: {summary.cardiac_quality_score:.3f}")
        print(f"  Reliable:             {summary.cardiac_is_reliable}")
        print(f"  HRV Valid:            {summary.hrv_valid}")
        if summary.sdnn_ms is not None and np.isfinite(summary.sdnn_ms):
            print(
                f"  HRV (SDNN / RMSSD):   {summary.sdnn_ms:.2f} ms / "
                f"{summary.rmssd_ms:.2f} ms (pNN50: {summary.pnn50_pct:.1f}%)"
            )
        if summary.stress_index is not None and np.isfinite(summary.stress_index):
            print(
                f"  Stress / Workload:    {summary.stress_index:.3f} / "
                f"{summary.cardiac_workload:.3f}"
            )
        if summary.resp_rate_brpm is not None and np.isfinite(summary.resp_rate_brpm):
            print(
                f"  Respiration Rate:     {summary.resp_rate_brpm:.2f} BrPM "
                f"(SNR: {summary.resp_snr_db:.2f} dB, RSA: {summary.rsa_amplitude_ms:.2f} ms)"
            )
        if summary.vitals_summary_json is not None:
            print(f"  Face/Skin NPZ:        {summary.face_skin_metrics_npz}")
            print(f"  Vitals summary JSON:  {summary.vitals_summary_json}")
            print(
                f"  Face Quality / ITA:   {summary.mean_face_quality:.3f} / "
                f"{summary.mean_ita_deg:.1f} deg"
            )
            print(
                f"  Pallor Score:         {summary.mean_pallor_score:.3f} "
                f"(Detected: {summary.pallor_detected})"
            )
            print(
                f"  Blinks / PERCLOS:     {summary.blink_count} ({summary.blink_rate_bpm:.1f}/min) "
                f"| PERCLOS: {summary.perclos:.3f}"
            )
            print(
                f"  Gaze / Micro-Motion:  {summary.mean_gaze_stability:.3f} / "
                f"{summary.mean_facial_micro_motion:.5f}"
            )

        if args.ground_truth is not None:
            if not args.ground_truth.is_file():
                parser.exit(1, f"Error: Ground truth file not found: {args.ground_truth}\n")
            gt = np.loadtxt(args.ground_truth)
            if gt.ndim != 2 or gt.shape[0] < 3:
                parser.exit(1, "Error: ground_truth.txt must have at least 3 rows (PPG, HR, timestamps)\n")
            gt_hr = gt[1].astype(np.float64)
            gt_t = gt[2].astype(np.float64)
            gt_t_rel = gt_t - gt_t[0]

            with np.load(summary.cardiac_metrics_npz) as archive:
                win_t = archive["window_times_s"].astype(np.float64)
                win_bpm = archive["window_bpms"].astype(np.float64)

            if win_t.size > 0:
                gt_interp = np.interp(win_t, gt_t_rel, gt_hr)
                valid = np.isfinite(win_bpm) & np.isfinite(gt_interp)
                err = win_bpm[valid] - gt_interp[valid]
                mae = float(np.mean(np.abs(err)))
                rmse = float(np.sqrt(np.mean(err**2)))
            else:
                gt_mean = float(np.mean(gt_hr))
                mae = abs(float(summary.overall_bpm) - gt_mean)
                rmse = mae
            print(f"  GT Mean Heart Rate:   {float(np.mean(gt_hr)):.2f} BPM")
            print(f"  HR MAE:               {mae:.2f} BPM")
            print(f"  HR RMSE:              {rmse:.2f} BPM")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

