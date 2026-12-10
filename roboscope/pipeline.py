
"""End-to-end video tracking pipeline and reusable frame iterator for RoboScope."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator, Sequence

import cv2
import numpy as np

from roboscope.config import PipelineConfig
from roboscope.data_types import FrameTrackingResult, TrackingSessionSummary
from roboscope.exporters import (
    FaceSkinExporter,
    ROISignalExporter,
    TrackingExporters,
    export_cardiac_results,
    export_vitals_summary,
)
from roboscope.face_dynamics import FaceDynamicsAnalyzer
from roboscope.face_tracker import FaceLandmarkerTracker
from roboscope.roi_extraction import ROIExtractor
from roboscope.rppg_cardiac import analyze_cardiac_rppg
from roboscope.skin_analysis import SkinAnalyzer
from roboscope.video_io import (
    AnnotatedVideoWriter,
    SequentialVideoReader,
    VideoFrame,
    WebcamVideoReader,
)
from roboscope.visualization import draw_tracking_overlay

FrameHook = Callable[[np.ndarray, FrameTrackingResult], None]


def resolve_output_paths(config: PipelineConfig) -> tuple[Path, Path, Path]:
    """Compute output video, landmarks NPZ, and summary CSV paths."""
    if config.input_video is not None:
        stem = config.input_video.stem
        ext = config.input_video.suffix.lower()
    else:
        stem = f"camera_{config.camera_index}"
        ext = ".mp4"
    output_dir = Path(config.output_dir)
    if config.output_video is not None:
        output_video = Path(config.output_video)
    else:
        output_video = output_dir / f"{stem}_annotated{ext}"
    landmarks_npz = output_dir / "landmarks.npz"
    summary_csv = output_dir / "tracking_summary.csv"
    return output_video, landmarks_npz, summary_csv


def _create_reader(
    config: PipelineConfig,
    webcam_frame_callback: Callable[[np.ndarray, float, float], None] | None = None,
) -> SequentialVideoReader | WebcamVideoReader:
    if config.camera_index is not None:
        return WebcamVideoReader(
            config.camera_index,
            duration_sec=config.duration_sec,
            frame_callback=webcam_frame_callback,
        )
    assert config.input_video is not None
    return SequentialVideoReader(config.input_video)


def iter_video_tracking(
    config: PipelineConfig,
    *,
    tracker_factory: Callable[..., FaceLandmarkerTracker] | None = None,
) -> Iterator[tuple[VideoFrame, FrameTrackingResult]]:
    """Yield ``(VideoFrame, FrameTrackingResult)`` sequentially for downstream modules.

    Future RoboScope features (#2, #3, #4, #6, #15, #16) can iterate over this
    generator to receive both the original frame and the 478 landmarks without
    instantiating a second MediaPipe detector.
    """
    make_tracker = tracker_factory or (
        lambda cfg: FaceLandmarkerTracker(
            cfg.tracker, auto_download_model=cfg.auto_download_model
        )
    )

    with _create_reader(config) as reader, make_tracker(config) as tracker:
        for video_frame in reader.iter_frames():
            result = tracker.process_frame(
                video_frame.image_bgr,
                frame_index=video_frame.frame_index,
                timestamp_ms=video_frame.timestamp_ms,
            )
            yield video_frame, result


def run_face_tracking_pipeline(
    config: PipelineConfig,
    *,
    frame_hooks: Sequence[FrameHook] = (),
    tracker: FaceLandmarkerTracker | None = None,
    webcam_frame_callback: Callable[[np.ndarray, float, float], None] | None = None,
) -> TrackingSessionSummary:
    """Process a prerecorded RGB video and export annotated video, JSONL, and CSV."""
    output_video_path, npz_path, csv_path = resolve_output_paths(config)
    owned_tracker = tracker is None
    active_tracker = tracker or FaceLandmarkerTracker(
        config.tracker,
        auto_download_model=config.auto_download_model,
    )
    active_tracker.reset_state()

    fps_samples: list[float] = []

    need_roi = config.extract_roi or config.extract_hr
    roi_extractor = ROIExtractor(config.roi) if need_roi else None
    roi_npz_path = Path(config.output_dir) / "roi_signals.npz" if config.extract_roi else None
    roi_exporter = ROISignalExporter(roi_npz_path) if roi_npz_path is not None else None

    hr_timestamps: list[int] = []
    hr_face_detected: list[bool] = []
    hr_illum_valid: list[bool] = []
    hr_rgb_series: list[np.ndarray] = []

    face_dynamics = FaceDynamicsAnalyzer() if config.extract_hr else None
    skin_analyzer = SkinAnalyzer() if config.extract_hr else None
    face_skin_npz_path = (
        Path(config.output_dir) / "face_skin_metrics.npz" if config.extract_hr else None
    )
    face_skin_exporter = (
        FaceSkinExporter(face_skin_npz_path) if face_skin_npz_path is not None else None
    )
    face_qualities: list[float] = []
    ita_values: list[float] = []
    pallor_scores: list[float] = []
    gaze_stabilities: list[float] = []
    micro_motions: list[float] = []
    blink_count = 0
    closed_eye_frames = 0
    eye_detected_frames = 0

    try:
        active_tracker.open()
        if roi_exporter is not None:
            roi_exporter.open()
        if face_skin_exporter is not None:
            face_skin_exporter.open()
        with _create_reader(config, webcam_frame_callback=webcam_frame_callback) as reader:
            assert reader.metadata is not None
            metadata = reader.metadata
            frame_size = (metadata.width, metadata.height)

            with (
                AnnotatedVideoWriter(
                    output_video_path, metadata.fps, frame_size
                ) as writer,
                TrackingExporters(npz_path, csv_path) as exporters,
            ):
                for video_frame in reader.iter_frames():
                    result = active_tracker.process_frame(
                        video_frame.image_bgr,
                        frame_index=video_frame.frame_index,
                        timestamp_ms=video_frame.timestamp_ms,
                    )
                    fps_samples.append(result.processing_fps)

                    roi_result = None
                    if roi_extractor is not None:
                        roi_result = roi_extractor.process_frame(
                            video_frame.image_bgr, result
                        )
                        if roi_exporter is not None:
                            roi_exporter.write_frame(roi_result)
                        if config.extract_hr:
                            hr_timestamps.append(roi_result.timestamp_ms)
                            hr_face_detected.append(roi_result.face_detected)
                            hr_illum_valid.append(roi_result.illumination_valid)
                            roi_attr = f"{config.cardiac.roi_source}_rgb"
                            hr_rgb_series.append(getattr(roi_result, roi_attr))

                            if (
                                face_dynamics is not None
                                and skin_analyzer is not None
                                and face_skin_exporter is not None
                            ):
                                face_res = face_dynamics.process_frame(
                                    video_frame.image_bgr,
                                    result,
                                    illumination_valid=roi_result.illumination_valid,
                                )
                                skin_res = skin_analyzer.process_frame(
                                    video_frame.image_bgr, roi_result
                                )
                                face_skin_exporter.write_frame(face_res, skin_res)
                                if face_res.face_detected:
                                    face_qualities.append(face_res.face_quality_score)
                                    eye_detected_frames += 1
                                    if face_res.is_blink:
                                        blink_count += 1
                                    if face_res.eye_closed:
                                        closed_eye_frames += 1
                                    if np.isfinite(face_res.gaze_stability):
                                        gaze_stabilities.append(face_res.gaze_stability)
                                    if np.isfinite(face_res.facial_micro_motion):
                                        micro_motions.append(face_res.facial_micro_motion)
                                if np.isfinite(skin_res.ita_deg):
                                    ita_values.append(skin_res.ita_deg)
                                if np.isfinite(skin_res.pallor_score):
                                    pallor_scores.append(skin_res.pallor_score)

                    for hook in frame_hooks:
                        hook(video_frame.image_bgr, result)

                    exporters.write_frame(result)
                    annotated = draw_tracking_overlay(
                        video_frame.image_bgr,
                        result,
                        config.visualization,
                        total_frames_hint=metadata.frame_count_hint,
                        roi_result=roi_result,
                    )
                    writer.write(annotated)

                    if config.show_preview:
                        cv2.imshow("RoboScope - Face Detection & Tracking", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

        if config.show_preview:
            cv2.destroyAllWindows()

        cardiac_metrics_path: Path | None = None
        cardiac_summary_path: Path | None = None
        vitals_summary_path: Path | None = None
        cardiac_result = None
        mean_face_q = float(np.mean(face_qualities)) if face_qualities else float("nan")
        mean_ita = float(np.mean(ita_values)) if ita_values else float("nan")
        mean_pallor = float(np.mean(pallor_scores)) if pallor_scores else float("nan")
        pallor_flag = bool(np.isfinite(mean_pallor) and mean_pallor >= 0.65)
        mean_gaze_stab = float(np.mean(gaze_stabilities)) if gaze_stabilities else float("nan")
        mean_micro = float(np.mean(micro_motions)) if micro_motions else float("nan")
        perclos = float(closed_eye_frames / eye_detected_frames) if eye_detected_frames else 0.0
        dur_min = (
            max(1e-3, (hr_timestamps[-1] - hr_timestamps[0]) / 60000.0)
            if len(hr_timestamps) >= 2
            else 1.0
        )
        blink_rate_bpm = float(blink_count / dur_min)

        if config.extract_hr and hr_rgb_series:
            cardiac_result = analyze_cardiac_rppg(
                np.stack(hr_rgb_series, axis=0),
                hr_timestamps,
                hr_face_detected,
                hr_illum_valid,
                config=config.cardiac,
            )
            cardiac_metrics_path = Path(config.output_dir) / "cardiac_metrics.npz"
            cardiac_summary_path = Path(config.output_dir) / "cardiac_summary.json"
            vitals_summary_path = Path(config.output_dir) / "vitals_summary.json"
            export_cardiac_results(
                cardiac_result, cardiac_metrics_path, cardiac_summary_path
            )
            export_vitals_summary(
                vitals_summary_path,
                cardiac_result,
                mean_face_quality=mean_face_q,
                mean_ita_deg=mean_ita,
                mean_pallor_score=mean_pallor,
                pallor_detected=pallor_flag,
                blink_count=blink_count,
                blink_rate_bpm=blink_rate_bpm,
                perclos=perclos,
                mean_gaze_stability=mean_gaze_stab,
                mean_facial_micro_motion=mean_micro,
            )

        mean_fps = (
            sum(fps_samples) / len(fps_samples) if fps_samples else 0.0
        )
        return TrackingSessionSummary(
            input_video=str(config.input_video)
            if config.input_video is not None
            else f"camera:{config.camera_index}",
            output_video=str(output_video_path),
            landmarks_npz=str(npz_path),
            tracking_summary_csv=str(csv_path),
            total_frames=active_tracker.total_frames,
            detected_frames=active_tracker.detected_frames,
            missing_frames=active_tracker.missing_frames,
            loss_events=active_tracker.loss_events,
            reacquisition_events=active_tracker.reacquisition_events,
            source_fps=metadata.fps,
            mean_processing_fps=round(mean_fps, 2),
            roi_signals_npz=str(roi_npz_path) if roi_npz_path is not None else None,
            cardiac_metrics_npz=str(cardiac_metrics_path)
            if cardiac_metrics_path is not None
            else None,
            cardiac_summary_json=str(cardiac_summary_path)
            if cardiac_summary_path is not None
            else None,
            overall_bpm=cardiac_result.overall_bpm if cardiac_result else None,
            cardiac_snr_db=cardiac_result.snr_db if cardiac_result else None,
            cardiac_quality_score=cardiac_result.quality_score
            if cardiac_result
            else None,
            cardiac_is_reliable=cardiac_result.is_reliable
            if cardiac_result
            else None,
            sdnn_ms=cardiac_result.sdnn_ms if cardiac_result else None,
            rmssd_ms=cardiac_result.rmssd_ms if cardiac_result else None,
            pnn50_pct=cardiac_result.pnn50_pct if cardiac_result else None,
            hrv_valid=cardiac_result.hrv_valid if cardiac_result else None,
            stress_index=cardiac_result.stress_index if cardiac_result else None,
            cardiac_workload=cardiac_result.cardiac_workload if cardiac_result else None,
            resp_rate_brpm=cardiac_result.resp_rate_brpm if cardiac_result else None,
            resp_snr_db=cardiac_result.resp_snr_db if cardiac_result else None,
            rsa_amplitude_ms=cardiac_result.rsa_amplitude_ms if cardiac_result else None,
            face_skin_metrics_npz=str(face_skin_npz_path)
            if face_skin_npz_path is not None
            else None,
            vitals_summary_json=str(vitals_summary_path)
            if vitals_summary_path is not None
            else None,
            mean_face_quality=mean_face_q if config.extract_hr else None,
            mean_ita_deg=mean_ita if config.extract_hr else None,
            mean_pallor_score=mean_pallor if config.extract_hr else None,
            pallor_detected=pallor_flag if config.extract_hr else None,
            blink_count=blink_count if config.extract_hr else None,
            blink_rate_bpm=blink_rate_bpm if config.extract_hr else None,
            perclos=perclos if config.extract_hr else None,
            mean_gaze_stability=mean_gaze_stab if config.extract_hr else None,
            mean_facial_micro_motion=mean_micro if config.extract_hr else None,
        )
    finally:
        if face_skin_exporter is not None:
            face_skin_exporter.close()
        if roi_exporter is not None:
            roi_exporter.close()
        if owned_tracker:
            active_tracker.close()

