"""Starlette ASGI web server for SarcasTone Studio."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path
from typing import Any, Dict

import numpy as np
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from sarcastone.config import DELIVERABLES_DIR, SAMPLES_DIR, STATIC_DIR, WEB_DIR
from sarcastone.corpus import read_wav_mono
from sarcastone.inference import SarcasToneEngine, load_eval_results, load_showcase_samples

_engine: SarcasToneEngine | None = None


def get_engine() -> SarcasToneEngine:
    global _engine
    if _engine is None:
        _engine = SarcasToneEngine()
    return _engine


def _decode_wav_bytes(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    buf = io.BytesIO(raw_bytes)
    with wave.open(buf, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sr


async def index(request: Request) -> Response:
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        return JSONResponse({"error": "Frontend not found"}, status_code=404)
    return FileResponse(html_path)


async def health(request: Request) -> JSONResponse:
    try:
        get_engine()
        return JSONResponse({"status": "ready", "model": "SarcasToneNet v1.0"})
    except Exception as exc:
        return JSONResponse({"status": "error", "detail": str(exc)}, status_code=500)


async def list_samples(request: Request) -> JSONResponse:
    return JSONResponse({"samples": load_showcase_samples()})


async def get_sample_wav(request: Request) -> Response:
    filename = request.path_params["filename"]
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".wav"):
        return JSONResponse({"error": "Invalid sample filename"}, status_code=400)
    target = SAMPLES_DIR / filename
    if not target.exists():
        return JSONResponse({"error": "Sample not found"}, status_code=404)
    return FileResponse(target, media_type="audio/wav")


async def get_evaluation(request: Request) -> JSONResponse:
    return JSONResponse(load_eval_results())


async def analyze_sample(request: Request) -> JSONResponse:
    try:
        body: Dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    sample_id = str(body.get("sample_id", "")).strip()
    if not sample_id or "/" in sample_id or "\\" in sample_id or ".." in sample_id:
        return JSONResponse({"error": "Invalid sample_id"}, status_code=400)

    samples = {s["uid"]: s for s in load_showcase_samples()}
    if sample_id not in samples:
        return JSONResponse({"error": "Sample not found"}, status_code=404)

    wav_file = SAMPLES_DIR / f"{sample_id}.wav"
    if not wav_file.exists():
        return JSONResponse({"error": "Sample audio missing"}, status_code=404)

    text_input = str(body.get("text_override") or samples[sample_id]["text"])
    sig, sr = read_wav_mono(wav_file)
    result = get_engine().analyze(text_input, sig, sr)
    result["sample_meta"] = samples[sample_id]
    return JSONResponse(result)


async def analyze_upload(request: Request) -> JSONResponse:
    try:
        form = await request.form()
    except Exception as exc:
        return JSONResponse({"error": f"Failed to parse form data: {exc}"}, status_code=400)

    text_input = str(form.get("text", "")).strip()
    audio_file = form.get("audio")
    if audio_file is None:
        return JSONResponse({"error": "Missing WAV audio upload."}, status_code=400)

    raw_bytes = await audio_file.read()
    if len(raw_bytes) < 44:
        return JSONResponse({"error": "Audio file is empty or too short."}, status_code=400)

    try:
        sig, sr = _decode_wav_bytes(raw_bytes)
    except Exception as exc:
        return JSONResponse(
            {"error": f"Could not decode PCM WAV audio ({exc}). Ensure recording or file is standard PCM WAV."},
            status_code=400,
        )

    result = get_engine().analyze(text_input, sig, sr)
    return JSONResponse(result)


async def list_deliverables(request: Request) -> JSONResponse:
    items = []
    descriptions = {
        "SarcasTone_IEEE_Paper.pdf": ("IEEE Research Paper (PDF)", "Two-column IEEE format paper with architecture, equations, and 5-fold results."),
        "SarcasTone_IEEE_Paper.docx": ("IEEE Research Paper (Word .docx)", "Editable Microsoft Word manuscript in IEEE two-column layout."),
        "SarcasTone_Presentation.pptx": ("Presentation Slides (.pptx)", "11-slide widescreen academic presentation deck."),
        "SarcasTone_Slides.html": ("Interactive Presentation Deck (Web)", "Clean editorial slide presentation viewable directly in browser."),
    }
    if DELIVERABLES_DIR.exists():
        for fname, (title, desc) in descriptions.items():
            fpath = DELIVERABLES_DIR / fname
            if fpath.exists():
                items.append(
                    {
                        "filename": fname,
                        "title": title,
                        "description": desc,
                        "size_kb": round(fpath.stat().st_size / 1024.0, 1),
                        "url": f"/deliverables/{fname}",
                    }
                )
    return JSONResponse({"deliverables": items})


async def download_deliverable(request: Request) -> Response:
    filename = request.path_params["filename"]
    if "/" in filename or "\\" in filename or ".." in filename:
        return JSONResponse({"error": "Invalid filename"}, status_code=400)
    target = DELIVERABLES_DIR / filename
    if not target.exists():
        return JSONResponse({"error": "Deliverable not found"}, status_code=404)
    return FileResponse(target, filename=filename if not filename.endswith(".html") else None)


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/samples", list_samples, methods=["GET"]),
    Route("/api/samples/{filename:str}", get_sample_wav, methods=["GET"]),
    Route("/api/evaluation", get_evaluation, methods=["GET"]),
    Route("/api/analyze/sample", analyze_sample, methods=["POST"]),
    Route("/api/analyze/upload", analyze_upload, methods=["POST"]),
    Route("/api/deliverables", list_deliverables, methods=["GET"]),
    Route("/deliverables/{filename:str}", download_deliverable, methods=["GET"]),
    Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
