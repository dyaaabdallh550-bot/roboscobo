"""RoboScope Medical Dashboard — Non-Contact Camera Health Analysis."""

from __future__ import annotations

import csv
import io
import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from roboscope.config import CardiacRPPGConfig, PipelineConfig
from roboscope.pipeline import run_face_tracking_pipeline

st.set_page_config(
    page_title="RoboScobe | Non-Contact Vital Signs",
    page_icon="🩺",
    layout="wide",
)


def _fmt(value: float | None, suffix: str = "", decimals: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return "--"
    return f"{value:.{decimals}f}{suffix}"


def _metric_card(
    col: Any,
    abbr: str,
    label: str,
    value: str,
    caption: str,
    badge_text: str | None = None,
    badge_color: str | None = None,
) -> None:
    badge_html = ""
    if badge_text and badge_color:
        badge_html = (
            f"<div style='display:inline-block;margin-top:4px;padding:2px 8px;"
            f"border-radius:999px;font-size:0.72rem;font-weight:600;"
            f"background:{badge_color}22;color:{badge_color};border:1px solid {badge_color}55;'>"
            f"{badge_text}</div>"
        )
    with col:
        with st.container(border=True):
            st.markdown(
                f"<div style='font-size:0.75rem;font-weight:700;letter-spacing:0.06em;"
                f"color:#94a3b8;text-transform:uppercase;'>{abbr} "
                f"<span style='font-weight:400;text-transform:none;'>· {label}</span></div>"
                f"<div style='font-size:1.55rem;font-weight:700;margin:4px 0 2px 0;"
                f"color:#ffffff;'>{value}</div>"
                f"<div style='font-size:0.75rem;color:#94a3b8;'>{caption}</div>"
                f"{badge_html}",
                unsafe_allow_html=True,
            )


def _build_csv_bytes(summary: dict[str, Any]) -> bytes:
    hrv = summary.get("hrv", {})
    resp = summary.get("respiration", {})
    skin = summary.get("face_and_skin", {})
    eye = summary.get("eye_and_dynamics", {})

    flat = {
        "method": summary.get("method"),
        "overall_bpm": summary.get("overall_bpm"),
        "quality_score": summary.get("quality_score"),
        "is_reliable": summary.get("is_reliable"),
        "rmssd_ms": hrv.get("rmssd_ms"),
        "sdnn_ms": hrv.get("sdnn_ms"),
        "stress_index": hrv.get("stress_index"),
        "cardiac_workload": hrv.get("cardiac_workload"),
        "resp_rate_brpm": resp.get("resp_rate_brpm"),
        "rsa_amplitude_ms": resp.get("rsa_amplitude_ms"),
        "pallor_detected": skin.get("pallor_detected"),
        "pallor_score": skin.get("mean_pallor_score"),
        "ita_deg": skin.get("mean_ita_deg"),
        "blink_rate_bpm": eye.get("blink_rate_bpm"),
        "perclos": eye.get("perclos"),
        "gaze_stability": eye.get("mean_gaze_stability"),
    }
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(flat.keys()))
    writer.writeheader()
    writer.writerow(flat)
    return buf.getvalue().encode("utf-8")


def _plot_waveform(
    t_sec: np.ndarray,
    y: np.ndarray,
    *,
    title: str,
    y_label: str,
    color: str,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=y,
            mode="lines",
            line=dict(color=color, width=2),
            name=title,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title=y_label,
        template="plotly_white",
        height=280,
        margin=dict(l=40, r=20, t=42, b=36),
    )
    return fig


def main() -> None:
    st.title("🩺 RoboScobe — Non-Contact Vital Signs")
    st.caption("Camera-based physiological monitoring powered by MediaPipe & rPPG")

    with st.sidebar:
        st.header("Session Configuration")
        input_mode = st.radio(
            "Input Source",
            options=["Local File Path", "Upload Video File", "Live Webcam Capture"],
            index=0,
        )
        rppg_method = st.selectbox(
            "rPPG Algorithm",
            options=["POS", "CHROM", "GREEN"],
            index=0,
        )

        uploaded_file = None
        local_video_path = ""
        camera_index = 0
        duration_sec = 60.0

        if input_mode == "Local File Path":
            default_local = (
                "test_ubfc\\vid.avi" if Path("test_ubfc/vid.avi").is_file() else ""
            )
            local_video_path = st.text_input(
                "Video File Path (.mp4, .avi, .mov)",
                value=default_local,
            )
        elif input_mode == "Upload Video File":
            uploaded_file = st.file_uploader(
                "Select patient video",
                type=["mp4", "avi", "mov"],
            )
        else:
            camera_index = int(
                st.selectbox("Camera Index", options=[0, 1, 2], index=0)
            )
            duration_sec = float(
                st.slider("Duration (seconds)", min_value=15, max_value=120, value=60)
            )

        run_clicked = st.button("Run Analysis", type="primary", use_container_width=True)

    if run_clicked:
        if input_mode == "Local File Path" and not Path(local_video_path).is_file():
            st.warning("Please enter a valid local video file path.")
            return
        if input_mode == "Upload Video File" and uploaded_file is None:
            st.warning("Please upload a `.mp4`, `.avi`, or `.mov` video file first.")
            return

        if input_mode == "Live Webcam Capture":
            status_placeholder = st.empty()
            progress_bar = st.progress(0.0)
            preview_placeholder = st.empty()
            status_placeholder.info(
                f"Opening Camera {camera_index} and warming up auto-exposure (~2s)..."
            )

            def _on_webcam_frame(
                bgr_frame: np.ndarray, elapsed_sec: float, total_sec: float
            ) -> None:
                rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                cv2.ellipse(
                    rgb,
                    (w // 2, h // 2),
                    (int(w * 0.16), int(h * 0.30)),
                    0,
                    0,
                    360,
                    (56, 189, 248),
                    2,
                )
                preview_placeholder.image(rgb, channels="RGB", width=520)
                status_placeholder.info(
                    f"Recording: {elapsed_sec:.1f}s / {total_sec:.0f}s"
                )
                progress_bar.progress(min(1.0, elapsed_sec / max(1e-3, total_sec)))

            cfg = PipelineConfig(
                camera_index=camera_index,
                duration_sec=duration_sec,
                output_dir=Path("outputs"),
                cardiac=CardiacRPPGConfig(method=rppg_method.lower()),
                extract_hr=True,
            )
            try:
                run_face_tracking_pipeline(
                    cfg, webcam_frame_callback=_on_webcam_frame
                )
            except Exception as exc:
                st.error(f"Camera error: {exc}")
                return
            finally:
                preview_placeholder.empty()
                status_placeholder.empty()
                progress_bar.empty()
        else:
            with st.spinner("Analyzing facial landmarks, skin perfusion, and vital signs..."):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    out_dir = Path("outputs")
                    if input_mode == "Local File Path":
                        cfg = PipelineConfig(
                            input_video=Path(local_video_path),
                            output_dir=out_dir,
                            cardiac=CardiacRPPGConfig(method=rppg_method.lower()),
                            extract_hr=True,
                        )
                    else:
                        assert uploaded_file is not None
                        suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
                        video_path = tmp_path / f"uploaded{suffix}"
                        video_path.write_bytes(uploaded_file.getbuffer())
                        cfg = PipelineConfig(
                            input_video=video_path,
                            output_dir=out_dir,
                            cardiac=CardiacRPPGConfig(method=rppg_method.lower()),
                            extract_hr=True,
                        )
                    run_face_tracking_pipeline(cfg)

    summary_path = Path("outputs/vitals_summary.json")
    metrics_path = Path("outputs/cardiac_metrics.npz")

    if not summary_path.is_file() or not metrics_path.is_file():
        st.info("Configure an input source in the sidebar and click **Run Analysis** to begin.")
        return

    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    is_reliable = bool(summary.get("is_reliable", False))
    quality_score = summary.get("quality_score", 0.0)

    if is_reliable:
        st.success(
            f"**Signal Reliability: Reliable** — Overall Signal Quality Score: {quality_score:.2f}"
        )
    else:
        st.warning(
            f"**Signal Reliability: Low Signal Quality** — Quality Score: {quality_score:.2f}. "
            "Ensure even lighting and minimal head movement."
        )

    hrv = summary.get("hrv", {})
    resp = summary.get("respiration", {})
    skin = summary.get("face_and_skin", {})
    eye = summary.get("eye_and_dynamics", {})

    st.subheader("Cardiac & Autonomic")
    r1 = st.columns(4)
    hr_val = summary.get("overall_bpm")
    if hr_val is not None and np.isfinite(hr_val):
        if hr_val > 100.0:
            hr_badge, hr_color = "Elevated / Tachycardia (> 100 BPM)", "#ef4444"
        elif hr_val < 60.0:
            hr_badge, hr_color = "Low / Bradycardia (< 60 BPM)", "#f59e0b"
        else:
            hr_badge, hr_color = "Normal (60–100 BPM)", "#22c55e"
    else:
        hr_badge, hr_color = None, None
    _metric_card(
        st.columns(1)[0],
        "HR",
        "Heart Rate",
        _fmt(hr_val, " BPM", 1),
        "Normal: 60–100 BPM",
        badge_text=hr_badge,
        badge_color=hr_color,
    )

    with np.load(metrics_path) as archive:
        ts_ms = archive["timestamps_uniform_ms"].astype(np.float64)
        t_sec = (ts_ms - ts_ms[0]) / 1000.0 if ts_ms.size > 0 else ts_ms
        bvp = archive["filtered_bvp"].astype(np.float64)

    st.plotly_chart(
        _plot_waveform(
            t_sec,
            bvp,
            title="Blood Volume Pulse (BVP)",
            y_label="Amplitude",
            color="#e63946",
        ),
        use_container_width=True,
    )
    return

    # --- Additional sections kept intact below ---
    rmssd_str = _fmt(hrv.get("rmssd_ms"), "", 1)
    sdnn_str = _fmt(hrv.get("sdnn_ms"), "", 1)
    _metric_card(r1[1], "HRV", "RMSSD / SDNN", f"{rmssd_str} / {sdnn_str} ms", "Normal RMSSD: 20–80 ms")
    _metric_card(r1[2], "STRESS", "Stress Index", _fmt(hrv.get("stress_index"), "", 2), "Range: 0.00–1.00")
    _metric_card(r1[3], "WORKLOAD", "Cardiac Load", _fmt(hrv.get("cardiac_workload"), "", 2), "Range: 0.00–1.00")

    st.subheader("Respiration & Skin")
    r2 = st.columns(4)
    _metric_card(r2[0], "RR", "Resp. Rate", _fmt(resp.get("resp_rate_brpm"), " BrPM", 1), "Normal: 12–20 BrPM")
    _metric_card(r2[1], "RSA", "Resp. Sinus Arrhythmia", _fmt(resp.get("rsa_amplitude_ms"), " ms", 1), "HF IBI modulation")
    pallor_detected = bool(skin.get("pallor_detected", False))
    pallor_status = "Pallor" if pallor_detected else "Normal"
    _metric_card(
        r2[2],
        "PALLOR",
        "Facial Pallor",
        f"{pallor_status} ({_fmt(skin.get('mean_pallor_score'), '', 3)})",
        "Threshold: < 0.650",
    )
    _metric_card(r2[3], "SKIN TONE", "ITA Angle", _fmt(skin.get("mean_ita_deg"), "°", 1), "CIE L*a*b* typology")

    st.subheader("Focus & Ocular")
    r3 = st.columns(4)
    _metric_card(r3[0], "BLINK RATE", "Blinks / Min", _fmt(eye.get("blink_rate_bpm"), " /min", 1), "Normal: 10–20 /min")
    perclos = eye.get("perclos")
    _metric_card(
        r3[1],
        "PERCLOS",
        "Drowsiness",
        _fmt(perclos * 100.0 if perclos is not None else None, "%", 1),
        "Alert: < 15.0%",
    )
    gaze_stab = eye.get("mean_gaze_stability")
    _metric_card(
        r3[2],
        "GAZE FOCUS",
        "Gaze Stability",
        _fmt(gaze_stab * 100.0 if gaze_stab is not None else None, "%", 1),
        "Higher = steadier focus",
    )
    rel_label = "Reliable" if is_reliable else "Low"
    _metric_card(
        r3[3],
        "SIGNAL QUALITY",
        "rPPG Quality",
        f"{quality_score:.2f} ({rel_label})",
        "Reliable: >= 0.45",
    )

    st.subheader("Interactive Vital Waveforms")
    with np.load(metrics_path) as archive:
        ts_ms = archive["timestamps_uniform_ms"].astype(np.float64)
        t_sec = (ts_ms - ts_ms[0]) / 1000.0 if ts_ms.size > 0 else ts_ms
        bvp = archive["filtered_bvp"].astype(np.float64)
        resp_wave = archive["resp_waveform"].astype(np.float64)

    w1, w2 = st.columns(2)
    with w1:
        st.plotly_chart(
            _plot_waveform(
                t_sec,
                bvp,
                title="Blood Volume Pulse (BVP)",
                y_label="Amplitude",
                color="#e63946",
            ),
            use_container_width=True,
        )
    with w2:
        st.plotly_chart(
            _plot_waveform(
                t_sec,
                resp_wave,
                title="Respiration Waveform",
                y_label="Amplitude",
                color="#1d3557",
            ),
            use_container_width=True,
        )

    st.subheader("Export Session Summary")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Download JSON Summary",
            data=json.dumps(summary, indent=2).encode("utf-8"),
            file_name="roboscope_vitals_summary.json",
            mime="application/json",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="Download CSV Summary",
            data=_build_csv_bytes(summary),
            file_name="roboscope_vitals_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()

