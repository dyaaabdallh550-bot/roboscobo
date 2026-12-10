"""Configuration dataclasses for RoboScope Feature #1 (Face Detection & Tracking)."""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_PATH = Path("models/face_landmarker.task")
SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")
EXPECTED_LANDMARK_COUNT = 478


@dataclass(frozen=True)
class FaceTrackerConfig:
    """Configuration for MediaPipe Face Landmarker in VIDEO mode."""

    model_path: Path = DEFAULT_MODEL_PATH
    num_faces: int = 1
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    def __post_init__(self) -> None:
        if self.num_faces < 1:
            raise ValueError("num_faces must be at least 1")
        for field_name in (
            "min_face_detection_confidence",
            "min_face_presence_confidence",
            "min_tracking_confidence",
        ):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be between 0.0 and 1.0")


@dataclass(frozen=True)
class VisualizationConfig:
    """Visual overlay options for annotated output videos."""

    draw_bounding_box: bool = True
    draw_landmarks: bool = True
    draw_iris_highlights: bool = True
    draw_status_hud: bool = True
    draw_roi_polygons: bool = False
    landmark_radius: int = 1
    iris_radius: int = 2


@dataclass(frozen=True)
class ROIExtractionConfig:
    """Configuration for facial ROI extraction and illumination quality checks."""

    overexposure_threshold: int = 245
    underexposure_threshold: int = 25
    max_overexposed_ratio: float = 0.15
    max_underexposed_ratio: float = 0.15
    min_luminance: float = 40.0
    max_luminance: float = 220.0
    min_roi_pixels: int = 10


@dataclass(frozen=True)
class CardiacRPPGConfig:
    """Configuration for cardiac rPPG (BVP, SNR quality, and Heart Rate)."""

    method: str = "pos"
    roi_source: str = "combined"
    bandpass_low_hz: float = 0.7
    bandpass_high_hz: float = 3.5
    bandpass_order: int = 4
    overlap_window_sec: float = 1.6
    hr_window_sec: float = 10.0
    hr_step_sec: float = 1.0
    snr_harmonic_band_hz: float = 0.15
    min_valid_fraction: float = 0.7
    min_quality_score: float = 0.45
    min_ibi_ms: float = 300.0
    max_ibi_ms: float = 1500.0
    ibi_jump_ratio: float = 0.20
    min_hrv_beats: int = 5
    resp_low_hz: float = 0.1
    resp_high_hz: float = 0.5
    rsa_low_hz: float = 0.15
    rsa_high_hz: float = 0.4

    def __post_init__(self) -> None:
        if self.method.lower() not in {"pos", "chrom", "green"}:
            raise ValueError("method must be one of: pos, chrom, green")
        if self.roi_source not in {"combined", "forehead", "left_cheek", "right_cheek"}:
            raise ValueError(
                "roi_source must be one of: combined, forehead, left_cheek, right_cheek"
            )
        if not 0.0 < self.bandpass_low_hz < self.bandpass_high_hz:
            raise ValueError("bandpass_low_hz must be positive and < bandpass_high_hz")


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration for processing a prerecorded RGB video or live webcam."""

    input_video: Path | None = None
    camera_index: int | None = None
    duration_sec: float = 20.0
    output_dir: Path = Path("outputs")
    output_video: Path | None = None
    tracker: FaceTrackerConfig = FaceTrackerConfig()
    visualization: VisualizationConfig = VisualizationConfig()
    roi: ROIExtractionConfig = ROIExtractionConfig()
    cardiac: CardiacRPPGConfig = CardiacRPPGConfig()
    extract_roi: bool = False
    extract_hr: bool = False
    show_preview: bool = False
    auto_download_model: bool = False

    def __post_init__(self) -> None:
        if (self.input_video is None) == (self.camera_index is None):
            raise ValueError("Specify exactly one of input_video or camera_index")
        if self.duration_sec <= 0:
            raise ValueError("duration_sec must be greater than zero")

