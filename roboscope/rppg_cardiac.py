"""Cardiac rPPG signal processing: BVP (#8), Signal Quality (#11), and Heart Rate (#7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import signal

from roboscope.config import CardiacRPPGConfig


@dataclass(frozen=True)
class CardiacAnalysisResult:
    """Complete cardiac rPPG analysis output for a session."""

    method: str
    fs: float
    overall_bpm: float
    snr_db: float
    quality_score: float
    is_reliable: bool
    valid_face_ratio: float
    valid_illumination_ratio: float
    timestamps_uniform_ms: np.ndarray
    filtered_bvp: np.ndarray
    window_times_s: np.ndarray
    window_bpms: np.ndarray
    window_snrs_db: np.ndarray
    window_quality_scores: np.ndarray
    ibi_ms: np.ndarray
    mean_ibi_ms: float
    sdnn_ms: float
    rmssd_ms: float
    pnn50_pct: float
    stress_index: float
    cardiac_workload: float
    hrv_valid: bool
    resp_waveform: np.ndarray
    resp_rate_brpm: float
    resp_snr_db: float
    rsa_amplitude_ms: float

    def to_summary_dict(self) -> dict[str, object]:
        """Serialize session-level and per-window metrics for ``cardiac_summary.json``."""
        windows = [
            {
                "time_s": round(float(t), 3),
                "bpm": round(float(b), 2) if np.isfinite(b) else None,
                "snr_db": round(float(s), 3) if np.isfinite(s) else None,
                "quality_score": round(float(q), 4) if np.isfinite(q) else None,
            }
            for t, b, s, q in zip(
                self.window_times_s,
                self.window_bpms,
                self.window_snrs_db,
                self.window_quality_scores,
            )
        ]
        return {
            "method": self.method,
            "fs_hz": round(float(self.fs), 3),
            "overall_bpm": round(float(self.overall_bpm), 2)
            if np.isfinite(self.overall_bpm)
            else None,
            "snr_db": round(float(self.snr_db), 3)
            if np.isfinite(self.snr_db)
            else None,
            "quality_score": round(float(self.quality_score), 4),
            "is_reliable": bool(self.is_reliable),
            "valid_face_ratio": round(float(self.valid_face_ratio), 4),
            "valid_illumination_ratio": round(float(self.valid_illumination_ratio), 4),
            "hrv": {
                "hrv_valid": bool(self.hrv_valid),
                "num_clean_beats": int(self.ibi_ms.size),
                "mean_ibi_ms": round(float(self.mean_ibi_ms), 2)
                if np.isfinite(self.mean_ibi_ms)
                else None,
                "sdnn_ms": round(float(self.sdnn_ms), 2)
                if np.isfinite(self.sdnn_ms)
                else None,
                "rmssd_ms": round(float(self.rmssd_ms), 2)
                if np.isfinite(self.rmssd_ms)
                else None,
                "pnn50_pct": round(float(self.pnn50_pct), 2)
                if np.isfinite(self.pnn50_pct)
                else None,
                "stress_index": round(float(self.stress_index), 4)
                if np.isfinite(self.stress_index)
                else None,
                "cardiac_workload": round(float(self.cardiac_workload), 4)
                if np.isfinite(self.cardiac_workload)
                else None,
            },
            "respiration": {
                "resp_rate_brpm": round(float(self.resp_rate_brpm), 2)
                if np.isfinite(self.resp_rate_brpm)
                else None,
                "resp_snr_db": round(float(self.resp_snr_db), 3)
                if np.isfinite(self.resp_snr_db)
                else None,
                "rsa_amplitude_ms": round(float(self.rsa_amplitude_ms), 2)
                if np.isfinite(self.rsa_amplitude_ms)
                else None,
            },
            "windows": windows,
        }


def _extract_bvp_pos(rgb: np.ndarray, fs: float, window_sec: float) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (POS) BVP extraction (Wang et al., 2017)."""
    n_samples = rgb.shape[0]
    win_len = max(4, min(n_samples, int(round(window_sec * fs))))
    bvp = np.zeros(n_samples, dtype=np.float64)
    eps = 1e-8

    for start in range(0, n_samples - win_len + 1):
        end = start + win_len
        seg = rgb[start:end]
        means = np.mean(seg, axis=0)
        means = np.where(np.abs(means) < eps, 1.0, means)
        cn = seg / means - 1.0

        r_n, g_n, b_n = cn[:, 0], cn[:, 1], cn[:, 2]
        s1 = g_n - b_n
        s2 = g_n + b_n - 2.0 * r_n
        alpha = np.std(s1) / (np.std(s2) + eps)
        h = s1 + alpha * s2
        h = h - np.mean(h)
        bvp[start:end] += h

    return bvp


def _extract_bvp_chrom(rgb: np.ndarray, fs: float, window_sec: float) -> np.ndarray:
    """Chrominance-based (CHROM) BVP extraction (De Haan & Jeanne, 2013)."""
    n_samples = rgb.shape[0]
    win_len = max(4, min(n_samples, int(round(window_sec * fs))))
    bvp = np.zeros(n_samples, dtype=np.float64)
    eps = 1e-8

    for start in range(0, n_samples - win_len + 1):
        end = start + win_len
        seg = rgb[start:end]
        means = np.mean(seg, axis=0)
        means = np.where(np.abs(means) < eps, 1.0, means)
        cn = seg / means - 1.0

        r_n, g_n, b_n = cn[:, 0], cn[:, 1], cn[:, 2]
        x_s = 3.0 * r_n - 2.0 * g_n
        y_s = 1.5 * r_n + g_n - 1.5 * b_n
        alpha = np.std(x_s) / (np.std(y_s) + eps)
        s = x_s - alpha * y_s
        s = s - np.mean(s)
        bvp[start:end] += s

    return bvp


def _extract_bvp_green(rgb: np.ndarray) -> np.ndarray:
    """Normalized and linearly detrended green-channel BVP extraction."""
    g = rgb[:, 1].astype(np.float64)
    mean_g = float(np.mean(g))
    if abs(mean_g) < 1e-8:
        return np.zeros_like(g)
    g_norm = g / mean_g - 1.0
    return signal.detrend(g_norm, type="linear")


def _bandpass_filter(
    bvp: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    order: int,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter."""
    nyq = 0.5 * fs
    eff_high = min(high_hz, 0.95 * nyq)
    if eff_high <= low_hz or bvp.size < 16:
        return bvp - np.mean(bvp)

    b, a = signal.butter(order, [low_hz, eff_high], btype="bandpass", fs=fs)
    padlen = min(3 * max(len(a), len(b)), bvp.size - 1)
    return signal.filtfilt(b, a, bvp, padlen=padlen)


def _estimate_hr_and_snr(
    bvp_segment: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    harmonic_band_hz: float,
) -> tuple[float, float]:
    """Estimate BPM and frequency-domain SNR (dB) via Welch PSD."""
    if bvp_segment.size < 16 or np.allclose(bvp_segment, 0.0):
        return float("nan"), float("-inf")

    # Zero-pad to guarantee <= 0.25 BPM bin resolution
    nfft = max(256, int(np.ceil(fs * 60.0 / 0.25)))
    nperseg = min(bvp_segment.size, max(16, int(round(fs * 8.0))))
    freqs, psd = signal.welch(
        bvp_segment,
        fs=fs,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        nfft=nfft,
    )

    band_mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(band_mask):
        return float("nan"), float("-inf")

    band_freqs = freqs[band_mask]
    band_psd = psd[band_mask]
    peak_idx = int(np.argmax(band_psd))
    peak_freq_hz = float(band_freqs[peak_idx])
    bpm = 60.0 * peak_freq_hz

    fundamental_mask = np.abs(band_freqs - peak_freq_hz) <= harmonic_band_hz
    harmonic_mask = np.abs(band_freqs - 2.0 * peak_freq_hz) <= harmonic_band_hz
    signal_mask = fundamental_mask | harmonic_mask

    signal_power = float(np.sum(band_psd[signal_mask]))
    noise_power = float(np.sum(band_psd[~signal_mask]))
    eps = 1e-12
    snr_db = float(10.0 * np.log10((signal_power + eps) / (noise_power + eps)))
    return bpm, snr_db


def _compute_quality_score(
    snr_db: float,
    valid_face_ratio: float,
    valid_illum_ratio: float,
) -> float:
    """Combine SNR (dB), face detection ratio, and illumination validity into [0, 1]."""
    if not np.isfinite(snr_db):
        return 0.0
    snr_norm = float(np.clip((snr_db + 5.0) / 15.0, 0.0, 1.0))
    return float(
        np.clip(
            snr_norm * (0.5 + 0.5 * valid_face_ratio) * (0.5 + 0.5 * valid_illum_ratio),
            0.0,
            1.0,
        )
    )


def _extract_ibi_and_hrv(
    filtered_bvp: np.ndarray,
    ts_uniform: np.ndarray,
    fs: float,
    overall_bpm: float,
    is_reliable: bool,
    cfg: CardiacRPPGConfig,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float, float, bool]:
    """Detect systolic peaks with quadratic refinement and compute time-domain HRV."""
    if filtered_bvp.size < 16 or fs <= 0.0:
        empty = np.empty((0,), dtype=np.float32)
        nan = float("nan")
        return empty, empty, nan, nan, nan, nan, nan, nan, False

    min_dist = max(1, int(round((cfg.min_ibi_ms / 1000.0) * fs)))
    prominence = max(1e-6, 0.25 * float(np.std(filtered_bvp)))
    peaks, _ = signal.find_peaks(filtered_bvp, distance=min_dist, prominence=prominence)

    if peaks.size < 2:
        empty = np.empty((0,), dtype=np.float32)
        nan = float("nan")
        return empty, empty, nan, nan, nan, nan, nan, nan, False

    # Quadratic parabolic sub-sample peak refinement
    dt_ms = 1000.0 / fs
    refined_times_ms: list[float] = []
    for idx in peaks:
        if 0 < idx < filtered_bvp.size - 1:
            y0, y1, y2 = (
                float(filtered_bvp[idx - 1]),
                float(filtered_bvp[idx]),
                float(filtered_bvp[idx + 1]),
            )
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
        else:
            delta = 0.0
        refined_times_ms.append(float(ts_uniform[0]) + (float(idx) + delta) * dt_ms)

    peak_times = np.asarray(refined_times_ms, dtype=np.float64)
    raw_ibis = np.diff(peak_times)

    # Filter physiological range and local-median ectopic jumps
    range_mask = (raw_ibis >= cfg.min_ibi_ms) & (raw_ibis <= cfg.max_ibi_ms)
    valid_range_ibis = raw_ibis[range_mask]
    if valid_range_ibis.size == 0:
        empty = np.empty((0,), dtype=np.float32)
        nan = float("nan")
        return empty, empty, nan, nan, nan, nan, nan, nan, False

    local_med = float(np.median(valid_range_ibis))
    clean_mask = range_mask & (
        np.abs(raw_ibis - local_med) <= cfg.ibi_jump_ratio * local_med
    )
    clean_ibis = raw_ibis[clean_mask]
    clean_ibi_times = peak_times[1:][clean_mask]

    if clean_ibis.size < 2:
        empty = clean_ibis.astype(np.float32)
        nan = float("nan")
        return empty, clean_ibi_times, nan, nan, nan, nan, nan, nan, False

    mean_ibi = float(np.mean(clean_ibis))
    sdnn = float(np.std(clean_ibis, ddof=1))
    diff_ibis = np.diff(clean_ibis)
    rmssd = float(np.sqrt(np.mean(diff_ibis**2)))
    pnn50 = float(100.0 * np.mean(np.abs(diff_ibis) > 50.0))

    bpm_eff = overall_bpm if np.isfinite(overall_bpm) else (60000.0 / mean_ibi)
    stress_index = float(np.clip((100.0 / (rmssd + 10.0)) * (bpm_eff / 75.0) / 2.0, 0.0, 1.0))
    cardiac_workload = float(np.clip((bpm_eff - 40.0) / 140.0, 0.0, 1.0))
    hrv_valid = bool(is_reliable and clean_ibis.size >= cfg.min_hrv_beats)

    return (
        clean_ibis.astype(np.float32),
        clean_ibi_times,
        mean_ibi,
        sdnn,
        rmssd,
        pnn50,
        stress_index,
        cardiac_workload,
        hrv_valid,
    )


def _extract_respiration_and_rsa(
    filtered_bvp: np.ndarray,
    ts_uniform: np.ndarray,
    fs: float,
    clean_ibis: np.ndarray,
    clean_ibi_times: np.ndarray,
    cfg: CardiacRPPGConfig,
) -> tuple[np.ndarray, float, float, float]:
    """Extract respiratory waveform (0.1-0.5 Hz), BrPM, SNR, and RSA amplitude."""
    if filtered_bvp.size < 32 or fs <= 0.0:
        return (
            np.zeros_like(filtered_bvp, dtype=np.float32),
            float("nan"),
            float("-inf"),
            float("nan"),
        )

    # Amplitude modulation (Hilbert envelope) of BVP
    envelope = np.abs(signal.hilbert(filtered_bvp))
    envelope = signal.detrend(envelope, type="linear")

    b_resp, a_resp = signal.butter(
        2, [cfg.resp_low_hz, min(cfg.resp_high_hz, 0.45 * fs)], btype="bandpass", fs=fs
    )
    padlen = min(3 * max(len(a_resp), len(b_resp)), envelope.size - 1)
    resp_waveform = signal.filtfilt(b_resp, a_resp, envelope, padlen=padlen)

    nfft = max(256, int(np.ceil(fs * 60.0 / 0.25)))
    nperseg = min(resp_waveform.size, max(32, int(round(fs * 12.0))))
    freqs, psd = signal.welch(
        resp_waveform, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft
    )
    band_mask = (freqs >= cfg.resp_low_hz) & (freqs <= cfg.resp_high_hz)
    if np.any(band_mask):
        bf = freqs[band_mask]
        bp = psd[band_mask]
        peak_f = float(bf[int(np.argmax(bp))])
        resp_rate_brpm = 60.0 * peak_f
        sig_mask = np.abs(bf - peak_f) <= 0.05
        sig_p = float(np.sum(bp[sig_mask]))
        noise_p = float(np.sum(bp[~sig_mask]))
        resp_snr_db = float(10.0 * np.log10((sig_p + 1e-12) / (noise_p + 1e-12)))
    else:
        resp_rate_brpm = float("nan")
        resp_snr_db = float("-inf")

    # RSA amplitude: HF power (0.15 - 0.4 Hz) of interpolated IBI tachogram
    rsa_amplitude_ms = float("nan")
    if clean_ibis.size >= 6 and clean_ibi_times.size == clean_ibis.size:
        ibi_uniform = np.interp(ts_uniform, clean_ibi_times, clean_ibis.astype(np.float64))
        ibi_detrended = signal.detrend(ibi_uniform, type="linear")
        f_rsa, p_rsa = signal.welch(
            ibi_detrended, fs=fs, nperseg=min(ibi_detrended.size, max(32, int(round(fs * 10.0)))), nfft=nfft
        )
        rsa_mask = (f_rsa >= cfg.rsa_low_hz) & (f_rsa <= cfg.rsa_high_hz)
        if np.any(rsa_mask):
            df = float(f_rsa[1] - f_rsa[0]) if f_rsa.size > 1 else 1.0
            hf_power = float(np.sum(p_rsa[rsa_mask]) * df)
            rsa_amplitude_ms = float(np.sqrt(max(0.0, hf_power)))

    return (
        resp_waveform.astype(np.float32),
        resp_rate_brpm,
        resp_snr_db,
        rsa_amplitude_ms,
    )


def analyze_cardiac_rppg(
    rgb_series: np.ndarray,
    timestamps_ms: Sequence[int] | np.ndarray,
    face_detected: Sequence[bool] | np.ndarray,
    illumination_valid: Sequence[bool] | np.ndarray | None = None,
    config: CardiacRPPGConfig | None = None,
) -> CardiacAnalysisResult:
    """Run BVP extraction, bandpass filtering, Welch HR, and SNR quality assessment."""
    cfg = config or CardiacRPPGConfig()
    method = cfg.method.lower()

    rgb = np.asarray(rgb_series, dtype=np.float64)
    ts = np.asarray(timestamps_ms, dtype=np.float64)
    face_mask = np.asarray(face_detected, dtype=bool)
    illum_mask = (
        np.asarray(illumination_valid, dtype=bool)
        if illumination_valid is not None
        else face_mask.copy()
    )

    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("rgb_series must have shape (N_frames, 3)")
    if ts.shape[0] != rgb.shape[0] or face_mask.shape[0] != rgb.shape[0]:
        raise ValueError("timestamps_ms and face_detected must match rgb_series length")

    valid_mask = face_mask & np.all(np.isfinite(rgb), axis=1)
    valid_face_ratio = float(np.mean(valid_mask)) if valid_mask.size else 0.0
    valid_illum_ratio = (
        float(np.mean(illum_mask & valid_mask)) if valid_mask.size else 0.0
    )

    if np.count_nonzero(valid_mask) < 4 or ts.size < 4:
        return CardiacAnalysisResult(
            method=method,
            fs=0.0,
            overall_bpm=float("nan"),
            snr_db=float("-inf"),
            quality_score=0.0,
            is_reliable=False,
            valid_face_ratio=valid_face_ratio,
            valid_illumination_ratio=valid_illum_ratio,
            timestamps_uniform_ms=ts.astype(np.int64),
            filtered_bvp=np.zeros(ts.shape[0], dtype=np.float32),
            window_times_s=np.empty((0,), dtype=np.float32),
            window_bpms=np.empty((0,), dtype=np.float32),
            window_snrs_db=np.empty((0,), dtype=np.float32),
            window_quality_scores=np.empty((0,), dtype=np.float32),
            ibi_ms=np.empty((0,), dtype=np.float32),
            mean_ibi_ms=float("nan"),
            sdnn_ms=float("nan"),
            rmssd_ms=float("nan"),
            pnn50_pct=float("nan"),
            stress_index=float("nan"),
            cardiac_workload=float("nan"),
            hrv_valid=False,
            resp_waveform=np.zeros(ts.shape[0], dtype=np.float32),
            resp_rate_brpm=float("nan"),
            resp_snr_db=float("-inf"),
            rsa_amplitude_ms=float("nan"),
        )

    dt_ms = np.diff(ts)
    median_dt_ms = float(np.median(dt_ms[dt_ms > 0])) if np.any(dt_ms > 0) else 33.333
    fs = 1000.0 / median_dt_ms

    n_uniform = max(4, int(round((ts[-1] - ts[0]) / median_dt_ms)) + 1)
    ts_uniform = np.linspace(ts[0], ts[-1], n_uniform, dtype=np.float64)

    rgb_uniform = np.empty((n_uniform, 3), dtype=np.float64)
    for ch in range(3):
        rgb_uniform[:, ch] = np.interp(ts_uniform, ts[valid_mask], rgb[valid_mask, ch])

    if method == "pos":
        raw_bvp = _extract_bvp_pos(rgb_uniform, fs, cfg.overlap_window_sec)
    elif method == "chrom":
        raw_bvp = _extract_bvp_chrom(rgb_uniform, fs, cfg.overlap_window_sec)
    else:
        raw_bvp = _extract_bvp_green(rgb_uniform)

    filtered_bvp = _bandpass_filter(
        raw_bvp,
        fs,
        cfg.bandpass_low_hz,
        cfg.bandpass_high_hz,
        cfg.bandpass_order,
    )

    overall_bpm, overall_snr_db = _estimate_hr_and_snr(
        filtered_bvp,
        fs,
        cfg.bandpass_low_hz,
        cfg.bandpass_high_hz,
        cfg.snr_harmonic_band_hz,
    )
    overall_quality = _compute_quality_score(
        overall_snr_db, valid_face_ratio, valid_illum_ratio
    )
    is_reliable = (
        valid_face_ratio >= cfg.min_valid_fraction
        and overall_quality >= cfg.min_quality_score
        and np.isfinite(overall_snr_db)
        and overall_snr_db >= 0.0
    )

    # Sliding-window HR & quality
    win_samples = max(16, int(round(cfg.hr_window_sec * fs)))
    step_samples = max(1, int(round(cfg.hr_step_sec * fs)))
    win_times: list[float] = []
    win_bpms: list[float] = []
    win_snrs: list[float] = []
    win_quals: list[float] = []

    if n_uniform >= win_samples:
        for start in range(0, n_uniform - win_samples + 1, step_samples):
            end = start + win_samples
            w_bpm, w_snr = _estimate_hr_and_snr(
                filtered_bvp[start:end],
                fs,
                cfg.bandpass_low_hz,
                cfg.bandpass_high_hz,
                cfg.snr_harmonic_band_hz,
            )
            w_t0, w_t1 = ts_uniform[start], ts_uniform[end - 1]
            in_win = (ts >= w_t0) & (ts <= w_t1)
            w_face_ratio = float(np.mean(valid_mask[in_win])) if np.any(in_win) else 0.0
            w_illum_ratio = (
                float(np.mean((illum_mask & valid_mask)[in_win]))
                if np.any(in_win)
                else 0.0
            )
            w_qual = _compute_quality_score(w_snr, w_face_ratio, w_illum_ratio)

            win_times.append(float((w_t1 - ts_uniform[0]) / 1000.0))
            win_bpms.append(w_bpm)
            win_snrs.append(w_snr)
            win_quals.append(w_qual)

    (
        ibi_ms,
        ibi_times_ms,
        mean_ibi_ms,
        sdnn_ms,
        rmssd_ms,
        pnn50_pct,
        stress_index,
        cardiac_workload,
        hrv_valid,
    ) = _extract_ibi_and_hrv(
        filtered_bvp, ts_uniform, fs, overall_bpm, is_reliable, cfg
    )
    resp_waveform, resp_rate_brpm, resp_snr_db, rsa_amplitude_ms = (
        _extract_respiration_and_rsa(
            filtered_bvp, ts_uniform, fs, ibi_ms, ibi_times_ms, cfg
        )
    )

    return CardiacAnalysisResult(
        method=method,
        fs=float(fs),
        overall_bpm=float(overall_bpm),
        snr_db=float(overall_snr_db),
        quality_score=float(overall_quality),
        is_reliable=bool(is_reliable),
        valid_face_ratio=valid_face_ratio,
        valid_illumination_ratio=valid_illum_ratio,
        timestamps_uniform_ms=np.rint(ts_uniform).astype(np.int64),
        filtered_bvp=filtered_bvp.astype(np.float32),
        window_times_s=np.asarray(win_times, dtype=np.float32),
        window_bpms=np.asarray(win_bpms, dtype=np.float32),
        window_snrs_db=np.asarray(win_snrs, dtype=np.float32),
        window_quality_scores=np.asarray(win_quals, dtype=np.float32),
        ibi_ms=ibi_ms,
        mean_ibi_ms=mean_ibi_ms,
        sdnn_ms=sdnn_ms,
        rmssd_ms=rmssd_ms,
        pnn50_pct=pnn50_pct,
        stress_index=stress_index,
        cardiac_workload=cardiac_workload,
        hrv_valid=hrv_valid,
        resp_waveform=resp_waveform,
        resp_rate_brpm=resp_rate_brpm,
        resp_snr_db=resp_snr_db,
        rsa_amplitude_ms=rsa_amplitude_ms,
    )

