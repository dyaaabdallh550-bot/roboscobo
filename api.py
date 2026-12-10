"""FastAPI backend for RoboScope — exposes /analyze for web frontends."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from roboscope.config import CardiacRPPGConfig, PipelineConfig
from roboscope.pipeline import run_face_tracking_pipeline

app = FastAPI(title="RoboScope API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    method: str = Form("pos"),
) -> dict[str, Any]:
    """Analyze an uploaded .mp4/.avi/.mov video and return Heart Rate, BVP, and vitals."""
    method_clean = method.lower().strip()
    if method_clean not in {"pos", "chrom", "green"}:
        raise HTTPException(status_code=400, detail="method must be pos, chrom, or green")

    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov"}:
        raise HTTPException(status_code=400, detail="Unsupported format. Use .mp4, .avi, or .mov")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        video_path = tmp_path / f"input{suffix}"
        out_dir = tmp_path / "out"

        with video_path.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                handle.write(chunk)

        cfg = PipelineConfig(
            input_video=video_path,
            output_dir=out_dir,
            cardiac=CardiacRPPGConfig(method=method_clean),
            extract_hr=True,
        )
        try:
            run_face_tracking_pipeline(cfg)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

        summary = json.loads((out_dir / "vitals_summary.json").read_text(encoding="utf-8"))
        with np.load(out_dir / "cardiac_metrics.npz") as archive:
            ts_ms = archive["timestamps_uniform_ms"].astype(np.float64)
            t_sec = ((ts_ms - ts_ms[0]) / 1000.0).tolist() if ts_ms.size > 0 else []
            bvp = archive["filtered_bvp"].astype(np.float64).tolist()

    return {
        "heart_rate_bpm": summary.get("overall_bpm"),
        "is_reliable": summary.get("is_reliable"),
        "quality_score": summary.get("quality_score"),
        "timestamps_s": t_sec,
        "bvp_waveform": bvp,
        "vitals_summary": summary,
    }

