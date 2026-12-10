"""Unit and integration tests for cardiac rPPG (BVP #8, Quality #11, HR #7)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from main import main as cli_main
from roboscope.config import CardiacRPPGConfig
from roboscope.rppg_cardiac import analyze_cardiac_rppg
from roboscope.video_io import AnnotatedVideoWriter


def _make_synthetic_rppg_rgb(
    *,
    duration_sec: float = 20.0,
    fs: float = 30.0,
    bpm: float = 72.0,
    noise_std: float = 0.05,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a realistic skin RGB time-series with a 1.2 Hz (72 BPM) pulse + drift."""
    rng = np.random.default_rng(seed)
    n_frames = int(duration_sec * fs)
    t = np.arange(n_frames, dtype=np.float64) / fs
    timestamps_ms = np.rint(t * 1000.0).astype(np.int64)

    pulse = np.sin(2.0 * np.pi * (bpm / 60.0) * t)
    # Slow illumination drift (0.15 Hz, below cardiac band)
    drift = 1.5 * np.sin(2.0 * np.pi * 0.15 * t)

    # Skin baseline RGB with physiological pulsatile weights (strongest in G)
    r = 160.0 + 0.4 * pulse + drift + rng.normal(0.0, noise_std, n_frames)
    g = 120.0 + 1.2 * pulse + drift + rng.normal(0.0, noise_std, n_frames)
    b = 95.0 + 0.3 * pulse + drift + rng.normal(0.0, noise_std, n_frames)

    rgb = np.stack([r, g, b], axis=1)
    face_detected = np.ones(n_frames, dtype=bool)
    illum_valid = np.ones(n_frames, dtype=bool)
    return rgb, timestamps_ms, face_detected, illum_valid


@pytest.mark.parametrize("method", ["pos", "chrom", "green"])
def test_bpm_recovery_on_synthetic_72bpm_signal(method: str) -> None:
    rgb, ts_ms, face_det, illum_ok = _make_synthetic_rppg_rgb(bpm=72.0)
    res = analyze_cardiac_rppg(
        rgb,
        ts_ms,
        face_det,
        illum_ok,
        config=CardiacRPPGConfig(method=method),
    )

    assert res.method == method
    assert res.overall_bpm == pytest.approx(72.0, abs=1.5)
    assert res.snr_db > 3.0
    assert res.quality_score > 0.5
    assert res.is_reliable is True
    assert res.window_bpms.size > 0


def test_white_noise_and_missing_faces_marked_unreliable() -> None:
    rng = np.random.default_rng(123)
    n_frames = 450
    ts_ms = np.arange(n_frames, dtype=np.int64) * 33
    noise_rgb = 128.0 + rng.normal(0.0, 5.0, size=(n_frames, 3))
    face_det = np.ones(n_frames, dtype=bool)

    noise_res = analyze_cardiac_rppg(noise_rgb, ts_ms, face_det)
    assert noise_res.is_reliable is False

    # Excessive missing-face frames (80% missing)
    mostly_missing = np.zeros(n_frames, dtype=bool)
    mostly_missing[:90] = True
    missing_res = analyze_cardiac_rppg(noise_rgb, ts_ms, mostly_missing)
    assert missing_res.is_reliable is False
    assert missing_res.valid_face_ratio == pytest.approx(0.2)


def test_cli_extract_hr_exports_cardiac_files(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    out_dir = tmp_path / "out"
    with AnnotatedVideoWriter(video_path, fps=20.0, frame_size=(160, 120)) as writer:
        for _ in range(10):
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))

    exit_code = cli_main(
        [
            "--input",
            str(video_path),
            "--output-dir",
            str(out_dir),
            "--extract-hr",
            "--rppg-method",
            "pos",
        ]
    )
    assert exit_code == 0

    metrics_npz = out_dir / "cardiac_metrics.npz"
    summary_json = out_dir / "cardiac_summary.json"
    assert metrics_npz.is_file()
    assert summary_json.is_file()

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["method"] == "pos"
    assert summary["is_reliable"] is False

    with np.load(metrics_npz) as archive:
        for key in (
            "filtered_bvp",
            "timestamps_uniform_ms",
            "fs",
            "window_times_s",
            "window_bpms",
            "window_snrs_db",
            "window_quality_scores",
            "ibi_ms",
            "resp_waveform",
        ):
            assert key in archive


def test_hrv_and_respiration_recovery_on_modulated_signal() -> None:
    fs = 30.0
    duration_sec = 30.0
    n_frames = int(duration_sec * fs)
    t = np.arange(n_frames, dtype=np.float64) / fs
    ts_ms = np.rint(t * 1000.0).astype(np.int64)

    # 75 BPM (1.25 Hz) carrier modulated by 15 BrPM (0.25 Hz) respiratory envelope
    resp_mod = 1.0 + 0.45 * np.sin(2.0 * np.pi * 0.25 * t)
    pulse = resp_mod * np.sin(2.0 * np.pi * 1.25 * t)

    r = 160.0 + 0.4 * pulse
    g = 120.0 + 1.2 * pulse
    b = 95.0 + 0.3 * pulse
    rgb = np.stack([r, g, b], axis=1)

    res = analyze_cardiac_rppg(
        rgb,
        ts_ms,
        np.ones(n_frames, dtype=bool),
        np.ones(n_frames, dtype=bool),
        config=CardiacRPPGConfig(method="pos"),
    )

    assert res.hrv_valid is True
    assert res.ibi_ms.size >= 20
    assert res.mean_ibi_ms == pytest.approx(800.0, abs=25.0)
    assert np.isfinite(res.sdnn_ms) and res.sdnn_ms >= 0.0
    assert np.isfinite(res.rmssd_ms) and res.rmssd_ms >= 0.0
    assert 0.0 <= res.stress_index <= 1.0
    assert 0.0 <= res.cardiac_workload <= 1.0
    assert res.resp_rate_brpm == pytest.approx(15.0, abs=2.0)

