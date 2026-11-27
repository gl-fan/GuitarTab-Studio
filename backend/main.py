from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .audio_utils import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, find_ffmpeg_binary
from .exporters import export_ascii_tab, export_midi_bytes, export_musicxml
from .pipeline import TranscriptionManager
from .schemas import (
    RecalculateRequest,
    TUNING_PRESETS,
    TaskStatus,
    TranscribeOptions,
    TranscribeUrlRequest,
)
from .stem_separator import get_gpu_info

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
WORKSPACE_DIR = ROOT_DIR / "workspace_tasks"

app = FastAPI(title="GuitarTab Studio API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

manager = TranscriptionManager(WORKSPACE_DIR)


@app.get("/api/system")
def system_info():
    ffmpeg_ok = True
    ffmpeg_path = ""
    try:
        ffmpeg_path = find_ffmpeg_binary("ffmpeg")
    except Exception:
        ffmpeg_ok = False

    return {
        "gpu": get_gpu_info(),
        "ffmpeg_ok": ffmpeg_ok,
        "ffmpeg_path": ffmpeg_path,
        "url_import_ok": True,
        "tuning_presets": [
            {"key": k, "name": v["name"], "labels": v["labels"]}
            for k, v in TUNING_PRESETS.items()
        ],
        "supported_extensions": sorted(AUDIO_EXTENSIONS | VIDEO_EXTENSIONS),
    }


@app.get("/api/tasks", response_model=list[TaskStatus])
def list_tasks():
    return manager.list_tasks()


@app.post("/api/transcribe", response_model=TaskStatus)
async def create_transcription_task(
    file: UploadFile = File(...),
    mode: str = Form("full_mix"),
    tuning: str = Form("standard"),
    capo: int = Form(-1),
    time_signature: str = Form("4/4"),
    min_note_duration_ms: int = Form(60),
    confidence_threshold: float = Form(0.32),
    simplify: bool = Form(False),
):
    filename = file.filename or "audio.wav"
    ext = Path(filename).suffix.lower()
    if ext not in (AUDIO_EXTENSIONS | VIDEO_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {ext}。请上传常见音频或视频文件（如 MP3, WAV, FLAC, MP4, MKV）。",
        )

    options = TranscribeOptions(
        mode=mode if mode in ("full_mix", "guitar_only") else "full_mix",
        tuning=tuning if tuning in TUNING_PRESETS else "standard",
        capo=capo,
        time_signature=time_signature if time_signature in ("4/4", "3/4", "6/8") else "4/4",
        min_note_duration_ms=min_note_duration_ms,
        confidence_threshold=confidence_threshold,
        simplify=simplify,
    )

    tmp_dir = WORKSPACE_DIR / "_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext, dir=tmp_dir) as tmp:
        while chunk := await file.read(1024 * 1024):
            tmp.write(chunk)
        tmp_path = Path(tmp.name)

    return manager.submit_task(tmp_path, filename, options)


@app.post("/api/transcribe-url", response_model=TaskStatus)
def create_url_transcription_task(req: TranscribeUrlRequest):
    options = TranscribeOptions(
        mode=req.mode,
        tuning=req.tuning if req.tuning in TUNING_PRESETS else "standard",
        capo=req.capo,
        time_signature=req.time_signature,
        min_note_duration_ms=req.min_note_duration_ms,
        confidence_threshold=req.confidence_threshold,
        simplify=req.simplify,
    )
    try:
        return manager.submit_url_task(
            url=req.url,
            options=options,
            download_video=req.download_video,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/tasks/{task_id}", response_model=TaskStatus)
def get_task(task_id: str):
    task = manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="未找到该扒谱任务")
    return task


@app.post("/api/tasks/{task_id}/recalculate")
def recalculate_task(task_id: str, req: RecalculateRequest):
    try:
        return manager.recalculate_task(task_id, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str):
    if not manager.delete_task(task_id):
        raise HTTPException(status_code=404, detail="未找到该扒谱任务")
    return {"ok": True}


@app.get("/api/tasks/{task_id}/media/{stem}")
def get_media(task_id: str, stem: str):
    path = manager.get_media_file(task_id, stem)
    if not path:
        raise HTTPException(status_code=404, detail="请求的音轨或视频文件不存在")
    media_type = "video/mp4" if path.suffix.lower() == ".mp4" else "audio/wav"
    return FileResponse(path, media_type=media_type)


@app.get("/api/tasks/{task_id}/export/{fmt}")
def export_tab(task_id: str, fmt: str):
    task = manager.get_task(task_id)
    if not task or not task.result:
        raise HTTPException(status_code=404, detail="任务不存在或尚未完成")

    stem_name = Path(task.result.filename).stem
    safe_name = quote(stem_name)

    if fmt == "ascii":
        content = export_ascii_tab(task.result)
        return Response(
            content=content.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={
                "Content-Disposition": f"attachment; filename*=UTF-8''{safe_name}_tab.txt"
            },
        )
    if fmt == "midi":
        midi_bytes = export_midi_bytes(task.result)
        return Response(
            content=midi_bytes,
            media_type="audio/midi",
            headers={
                "Content-Disposition": f"attachment; filename*=UTF-8''{safe_name}_guitar.mid"
            },
        )
    if fmt == "musicxml":
        xml_str = export_musicxml(task.result)
        return Response(
            content=xml_str.encode("utf-8"),
            media_type="application/vnd.recordare.musicxml+xml; charset=utf-8",
            headers={
                "Content-Disposition": f"attachment; filename*=UTF-8''{safe_name}_tab.musicxml"
            },
        )

    raise HTTPException(status_code=400, detail="不支持的导出格式，请选择 ascii / midi / musicxml")


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return {"message": "GuitarTab Studio API is running. Frontend files not found."}
    return FileResponse(index_file)
