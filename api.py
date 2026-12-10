"""FastAPI backend for RoboScope — exposes /analyze for web frontends."""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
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


_JOBS: dict[str, dict[str, Any]] = {}


def _run_job(job_id: str, video_path: Path, out_dir: Path, method_clean: str, job_dir: Path) -> None:
    try:
        cfg = PipelineConfig(
            input_video=video_path,
            output_dir=out_dir,
            cardiac=CardiacRPPGConfig(method=method_clean),
            extract_hr=True,
        )
        run_face_tracking_pipeline(cfg)

        summary = json.loads((out_dir / "vitals_summary.json").read_text(encoding="utf-8"))
        with np.load(out_dir / "cardiac_metrics.npz") as archive:
            ts_ms = archive["timestamps_uniform_ms"].astype(np.float64)
            t_sec = ((ts_ms - ts_ms[0]) / 1000.0).tolist() if ts_ms.size > 0 else []
            bvp = archive["filtered_bvp"].astype(np.float64).tolist()

        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "completed",
            "heart_rate_bpm": summary.get("overall_bpm"),
            "is_reliable": summary.get("is_reliable"),
            "quality_score": summary.get("quality_score"),
            "timestamps_s": t_sec,
            "bvp_waveform": bvp,
            "vitals_summary": summary,
        }
    except Exception as exc:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/upload")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    method: str = Form("pos"),
) -> dict[str, str]:
    """Save uploaded video, start background analysis, and return job_id immediately."""
    method_clean = method.lower().strip()
    if method_clean not in {"pos", "chrom", "green"}:
        raise HTTPException(status_code=400, detail="method must be pos, chrom, or green")

    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov"}:
        raise HTTPException(status_code=400, detail="Unsupported format. Use .mp4, .avi, or .mov")

    job_id = uuid.uuid4().hex
    job_dir = Path(tempfile.mkdtemp(prefix=f"roboscope_{job_id}_"))
    video_path = job_dir / f"input{suffix}"
    out_dir = job_dir / "out"

    with video_path.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            handle.write(chunk)

    _JOBS[job_id] = {"job_id": job_id, "status": "processing"}
    background_tasks.add_task(_run_job, job_id, video_path, out_dir, method_clean, job_dir)
    return {"job_id": job_id, "status": "processing"}


@app.get("/result/{job_id}")
def get_result(job_id: str) -> dict[str, Any]:
    """Poll background analysis status and retrieve results when completed."""
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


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

