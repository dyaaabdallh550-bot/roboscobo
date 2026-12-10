"""RoboScope Feature #1: Face Detection & Tracking public package API."""

from roboscope.config import (
    DEFAULT_MODEL_PATH,
    EXPECTED_LANDMARK_COUNT,
    SUPPORTED_VIDEO_EXTENSIONS,
    FaceTrackerConfig,
    PipelineConfig,
    VisualizationConfig,
)
from roboscope.data_types import (
    FaceBoundingBox,
    FrameTrackingResult,
    TrackingSessionSummary,
    TrackingStatus,
)
from roboscope.exporters import SUMMARY_CSV_FIELDNAMES, TrackingExporters
from roboscope.face_tracker import (
    FaceLandmarkerTracker,
    compute_bounding_box,
    compute_pixel_landmarks,
    extract_primary_face_landmarks,
)
from roboscope.model_manager import (
    MODEL_SHA256,
    MODEL_URL,
    download_face_landmarker_model,
    ensure_model_exists,
)
from roboscope.pipeline import (
    iter_video_tracking,
    resolve_output_paths,
    run_face_tracking_pipeline,
)
from roboscope.video_io import (
    AnnotatedVideoWriter,
    SequentialVideoReader,
    VideoFrame,
    VideoMetadata,
    validate_video_path,
)
from roboscope.visualization import draw_tracking_overlay

__all__ = [
    "AnnotatedVideoWriter",
    "DEFAULT_MODEL_PATH",
    "EXPECTED_LANDMARK_COUNT",
    "FaceBoundingBox",
    "FaceLandmarkerTracker",
    "FaceTrackerConfig",
    "FrameTrackingResult",
    "MODEL_SHA256",
    "MODEL_URL",
    "PipelineConfig",
    "SUMMARY_CSV_FIELDNAMES",
    "SUPPORTED_VIDEO_EXTENSIONS",
    "SequentialVideoReader",
    "TrackingExporters",
    "TrackingSessionSummary",
    "TrackingStatus",
    "VideoFrame",
    "VideoMetadata",
    "VisualizationConfig",
    "compute_bounding_box",
    "compute_pixel_landmarks",
    "download_face_landmarker_model",
    "draw_tracking_overlay",
    "ensure_model_exists",
    "extract_primary_face_landmarks",
    "iter_video_tracking",
    "resolve_output_paths",
    "run_face_tracking_pipeline",
    "validate_video_path",
]

