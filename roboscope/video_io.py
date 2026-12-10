"""Video reading and writing utilities supporting MP4, AVI, and MOV."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np

from roboscope.config import SUPPORTED_VIDEO_EXTENSIONS


@dataclass(frozen=True)
class VideoMetadata:
    """Properties of an opened prerecorded video."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count_hint: int


@dataclass(frozen=True)
class VideoFrame:
    """A sequentially read video frame with preserved order and monotonic timestamp."""

    frame_index: int
    timestamp_ms: int
    image_bgr: np.ndarray


def validate_video_path(video_path: Path) -> Path:
    """Validate that the input video exists and uses a supported extension."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input video not found: {path}")
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise ValueError(
            f"Unsupported video format '{path.suffix}'. Supported formats: {supported}"
        )
    return path


class SequentialVideoReader:
    """Read prerecorded RGB/BGR videos sequentially without dropping frames."""

    def __init__(self, video_path: Path, default_fps: float = 30.0) -> None:
        self.video_path = validate_video_path(video_path)
        self._default_fps = default_fps
        self._cap: cv2.VideoCapture | None = None
        self.metadata: VideoMetadata | None = None

    def open(self) -> SequentialVideoReader:
        if self._cap is not None:
            return self
        if self.video_path.suffix.lower() == ".avi":
            cap = cv2.VideoCapture(str(self.video_path), cv2.CAP_MSMF)
            if not cap.isOpened():
                cap = cv2.VideoCapture(str(self.video_path))
        else:
            cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {self.video_path}")

        self._buffered_first_frame: np.ndarray | None = None
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise RuntimeError(f"Unable to read frames from video file: {self.video_path}")

        self._buffered_first_frame = first_frame

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else self._default_fps
        frame_count_hint = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        self._cap = cap
        self.metadata = VideoMetadata(
            path=self.video_path,
            width=width,
            height=height,
            fps=fps,
            frame_count_hint=frame_count_hint,
        )
        return self

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> SequentialVideoReader:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def iter_frames(self) -> Iterator[VideoFrame]:
        """Yield every frame in original order with strictly increasing timestamps."""
        if self._cap is None or self.metadata is None:
            raise RuntimeError("SequentialVideoReader is not open")

        fps = self.metadata.fps
        frame_index = 0
        previous_timestamp_ms = -1

        while True:
            if self._buffered_first_frame is not None:
                received, frame = True, self._buffered_first_frame
                self._buffered_first_frame = None
            else:
                received, frame = self._cap.read()
            if not received:
                break

            pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
            nominal_ms = round(frame_index * 1000.0 / fps)

            # Use container presentation timestamp when valid and advancing;
            # otherwise fall back to nominal frame-index timing and guarantee strict monotonicity.
            if (
                math.isfinite(pos_msec)
                and pos_msec >= 0.0
                and round(pos_msec) > previous_timestamp_ms
            ):
                raw_ts = round(pos_msec)
            else:
                raw_ts = nominal_ms

            timestamp_ms = max(previous_timestamp_ms + 1, raw_ts)
            previous_timestamp_ms = timestamp_ms

            yield VideoFrame(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                image_bgr=frame,
            )
            frame_index += 1


class WebcamVideoReader:
    """Read frames sequentially from a live webcam for a configured duration."""

    def __init__(
        self,
        camera_index: int = 1,
        duration_sec: float = 20.0,
        default_fps: float = 30.0,
        capture_factory: Callable[[int], Any] | None = None,
        warmup_frames: int = 60,
        frame_callback: Callable[[np.ndarray, float, float], None] | None = None,
    ) -> None:
        if camera_index < 0:
            raise ValueError("camera_index must be non-negative")
        if duration_sec <= 0:
            raise ValueError("duration_sec must be greater than zero")
        self.camera_index = int(camera_index)
        self.duration_sec = float(duration_sec)
        self._default_fps = default_fps
        self._capture_factory = capture_factory
        self._warmup_frames = int(warmup_frames) if capture_factory is None else 0
        self._frame_callback = frame_callback
        self._cap: Any = None
        self.metadata: VideoMetadata | None = None

    def open(self) -> WebcamVideoReader:
        if self._cap is not None:
            return self
        if self._capture_factory is not None:
            cap = self._capture_factory(self.camera_index)
        else:
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_MSMF)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open camera index {self.camera_index}")

        # Configure 720p @ 30 FPS uncompressed YUY2
        for prop, val in (
            (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2")),
            (cv2.CAP_PROP_FRAME_WIDTH, 1280),
            (cv2.CAP_PROP_FRAME_HEIGHT, 720),
            (cv2.CAP_PROP_FPS, 30),
        ):
            try:
                cap.set(prop, val)
            except Exception:
                pass

        # Warm up 60 frames (~2s) so auto-exposure adjusts brightness on the face first
        warmup_ok = False
        for _ in range(self._warmup_frames):
            ok, _ = cap.read()
            if ok:
                warmup_ok = True
        if self._warmup_frames > 0 and not warmup_ok:
            cap.release()
            raise RuntimeError(
                f"Camera index {self.camera_index} opened but failed to deliver frames. "
                "Try switching Camera Index (e.g. 0 vs 1)."
            )

        # Lock exposure and white balance after warm-up
        for prop, val in (
            (cv2.CAP_PROP_AUTO_EXPOSURE, 0.25),
            (cv2.CAP_PROP_AUTO_WB, 0),
        ):
            try:
                cap.set(prop, val)
            except Exception:
                pass

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else self._default_fps

        self._cap = cap
        self.metadata = VideoMetadata(
            path=Path(f"camera_{self.camera_index}"),
            width=width,
            height=height,
            fps=fps,
            frame_count_hint=0,
        )
        return self

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> WebcamVideoReader:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def iter_frames(self) -> Iterator[VideoFrame]:
        """Yield webcam frames with real monotonic millisecond timestamps."""
        if self._cap is None or self.metadata is None:
            raise RuntimeError("WebcamVideoReader is not open")

        start_time = time.perf_counter()
        frame_index = 0
        previous_timestamp_ms = -1

        while True:
            now = time.perf_counter()
            if frame_index > 0 and (now - start_time) >= self.duration_sec:
                break

            received, frame = self._cap.read()
            if not received:
                break

            now = time.perf_counter()
            elapsed_sec = now - start_time
            raw_ts = int(elapsed_sec * 1000.0)
            timestamp_ms = max(previous_timestamp_ms + 1, raw_ts)
            previous_timestamp_ms = timestamp_ms

            if self._frame_callback is not None and (frame_index % 2 == 0):
                self._frame_callback(frame, elapsed_sec, self.duration_sec)

            yield VideoFrame(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                image_bgr=frame,
            )
            frame_index += 1


def _candidate_fourccs(output_path: Path) -> tuple[str, ...]:
    ext = output_path.suffix.lower()
    if ext == ".avi":
        return ("MJPG", "XVID", "mp4v")
    if ext == ".mov":
        return ("mp4v", "avc1", "MJPG")
    return ("mp4v", "avc1", "MJPG", "XVID")


class AnnotatedVideoWriter:
    """OpenCV VideoWriter wrapper with codec fallback and safe resource cleanup."""

    def __init__(
        self,
        output_path: Path,
        fps: float,
        frame_size: tuple[int, int],
    ) -> None:
        self.output_path = Path(output_path)
        self.fps = fps if math.isfinite(fps) and fps > 0.0 else 30.0
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self._writer: cv2.VideoWriter | None = None

    def open(self) -> AnnotatedVideoWriter:
        if self._writer is not None:
            return self
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        for codec in _candidate_fourccs(self.output_path):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(
                str(self.output_path),
                fourcc,
                self.fps,
                self.frame_size,
            )
            if writer.isOpened():
                self._writer = writer
                return self
            writer.release()

        raise RuntimeError(
            f"Failed to initialize VideoWriter for '{self.output_path}' "
            f"with size={self.frame_size}, fps={self.fps}"
        )

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._writer is None:
            raise RuntimeError("AnnotatedVideoWriter is not open")
        self._writer.write(frame_bgr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> AnnotatedVideoWriter:
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

