"""FastAPI backend for ReelsSwap Studio — local AI face swap for FB & Instagram."""

from __future__ import annotations

import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .character_compositor import HumanCutoutEngine
from .face_engine import FaceSwapEngine
from .models_manager import BASE_DIR, get_model_status
from .video_pipeline import get_ffmpeg_exe, probe_video, render_swapped_clip

WORKSPACE_DIR = BASE_DIR / "workspace_data"
STATIC_DIR = BASE_DIR / "static"

WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="ReelsSwap Studio", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

engine = FaceSwapEngine()
cutout_engine = HumanCutoutEngine()

_projects_lock = threading.Lock()
_projects: dict[str, dict[str, Any]] = {}

_jobs_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}

_prepare_lock = threading.Lock()
_prepare_state: dict[str, Any] = {
    "status": "idle",
    "progress": 0.0,
    "message": "Models not initialized yet",
    "error": None,
}


class DetectFacesRequest(BaseModel):
    start_sec: float = 0.0
    end_sec: float | None = None


class FaceMappingItem(BaseModel):
    cluster_id: str
    slot: str = "A"


class ExtraCharacterConfig(BaseModel):
    enabled: bool = False
    swap_slot: str = "A"  # "none", "A", or "B"
    x_pos: float = 0.72
    scale: float = 0.78
    enter_sec: float = 0.0
    flip_h: bool = False
    match_tone: bool = True


class SwapRequest(BaseModel):
    start_sec: float = 0.0
    end_sec: float | None = None
    target_mode: str = "selected"
    target_cluster_id: str | None = None
    face_mappings: list[FaceMappingItem] = []
    extra_character: ExtraCharacterConfig | None = None
    aspect_preset: str = "reels_9_16"
    framing_mode: str = "blur_bg"
    blend_alpha: float = 1.0
    sharpen_amount: float = 0.25
    hd_restore: bool = True
    ai_badge: bool = False
    cap_fps_30: bool = False


@app.on_event("startup")
def _prewarm_models_async() -> None:
    """Preload AI models in background on server start so first scan is instant."""
    def _warm() -> None:
        engine.ensure_loaded(with_gfpgan=True)
        cutout_engine.ensure_loaded()

    threading.Thread(target=_warm, daemon=True).start()


def _safe_project_dir(project_id: str) -> Path:
    if not project_id or any(c in project_id for c in ("/", "\\", "..")):
        raise HTTPException(status_code=400, detail="Invalid project ID")
    pdir = WORKSPACE_DIR / project_id
    if not pdir.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    return pdir


def _get_project(project_id: str) -> dict[str, Any]:
    with _projects_lock:
        proj = _projects.get(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project session expired or not found")
    return proj


@app.get("/", response_class=HTMLResponse)
def serve_home() -> FileResponse:
    """Serve the studio single-page frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    """Return hardware acceleration, FFmpeg, and AI model status."""
    status = get_model_status()
    status["ffmpeg_ready"] = bool(get_ffmpeg_exe())
    with _prepare_lock:
        status["prepare"] = dict(_prepare_state)
    return status


@app.post("/api/models/prepare")
def api_prepare_models() -> dict[str, Any]:
    """Start background download and warm-up of buffalo_l + inswapper_128.onnx."""
    with _prepare_lock:
        if _prepare_state["status"] == "running":
            return dict(_prepare_state)
        _prepare_state.update(
            {"status": "running", "progress": 1.0, "message": "Preparing AI models...", "error": None}
        )

    def _worker() -> None:
        try:
            engine.ensure_loaded(
                progress_cb=lambda pct, msg: _update_prepare_state("running", pct, msg, None)
            )
            _update_prepare_state("done", 100.0, "All AI models ready!", None)
        except Exception as exc:  # noqa: BLE001
            _update_prepare_state("error", 0.0, f"Model setup failed: {exc}", str(exc))

    threading.Thread(target=_worker, daemon=True).start()
    with _prepare_lock:
        return dict(_prepare_state)


def _update_prepare_state(status: str, progress: float, message: str, error: str | None) -> None:
    with _prepare_lock:
        _prepare_state.update(
            {
                "status": status,
                "progress": round(float(progress), 1),
                "message": message,
                "error": error,
            }
        )


@app.post("/api/projects/upload")
async def api_upload_video(video: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a series video clip, inspect metadata, and return project details."""
    ext = Path(video.filename or "clip.mp4").suffix.lower()
    if ext not in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}:
        raise HTTPException(status_code=400, detail=f"Unsupported video format: {ext}")

    project_id = uuid.uuid4().hex[:12]
    pdir = WORKSPACE_DIR / project_id
    pdir.mkdir(parents=True, exist_ok=True)

    video_filename = f"source_clip{ext}"
    video_path = pdir / video_filename
    with video_path.open("wb") as out:
        shutil.copyfileobj(video.file, out)

    try:
        info = probe_video(video_path)
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(pdir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    proj = {
        "project_id": project_id,
        "video_path": video_path,
        "video_filename": video_filename,
        "original_name": video.filename or video_filename,
        "source_image_path": None,
        "source_faces": {},
        "extra_char": None,
        "video_info": {
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "frame_count": info.frame_count,
            "duration_sec": info.duration_sec,
            "has_audio": info.has_audio,
        },
        "clusters": {},
    }
    with _projects_lock:
        _projects[project_id] = proj

    return {
        "project_id": project_id,
        "original_name": proj["original_name"],
        "video_url": f"/api/files/{project_id}/{video_filename}",
        "video_info": proj["video_info"],
    }


@app.post("/api/projects/{project_id}/source-face")
async def api_upload_source_face(
    project_id: str,
    face_image: UploadFile = File(...),
    slot: str = Form("A"),
) -> dict[str, Any]:
    """Upload a replacement face photo (slot 'A' or 'B') and verify a face is detectable."""
    proj = _get_project(project_id)
    pdir = _safe_project_dir(project_id)
    slot_key = "B" if slot.upper() == "B" else "A"

    ext = Path(face_image.filename or "face.jpg").suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        raise HTTPException(status_code=400, detail=f"Unsupported image format: {ext}")

    img_filename = f"source_face_{slot_key}{ext}"
    img_path = pdir / img_filename
    with img_path.open("wb") as out:
        shutil.copyfileobj(face_image.file, out)

    try:
        face = engine.extract_source_face(img_path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with _projects_lock:
        proj["source_faces"][slot_key] = img_path
        if slot_key == "A":
            proj["source_image_path"] = img_path

    return {
        "ok": True,
        "slot": slot_key,
        "face_url": f"/api/files/{project_id}/{img_filename}?t={int(time.time())}",
        "det_score": round(float(face.det_score), 3),
    }


@app.post("/api/projects/{project_id}/extra-character")
async def api_upload_extra_character(
    project_id: str,
    character_media: UploadFile = File(...),
) -> dict[str, Any]:
    """Upload a full-body Male/Female character clip or photo to composite into the scene."""
    proj = _get_project(project_id)
    pdir = _safe_project_dir(project_id)

    ext = Path(character_media.filename or "char.mp4").suffix.lower()
    is_image = ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    is_video = ext in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
    if not (is_image or is_video):
        raise HTTPException(status_code=400, detail=f"Unsupported character media format: {ext}")

    filename = f"extra_char{ext}"
    dest_path = pdir / filename
    with dest_path.open("wb") as out:
        shutil.copyfileobj(character_media.file, out)

    label = character_media.filename or filename
    if is_video:
        info = probe_video(dest_path)
        detail = f"{info.width}×{info.height} • {info.duration_sec}s video"
    else:
        detail = "Full-body photo"

    with _projects_lock:
        proj["extra_char"] = {
            "path": dest_path,
            "is_image": is_image,
            "filename": filename,
        }

    return {
        "ok": True,
        "is_image": is_image,
        "name": label,
        "detail": detail,
        "url": f"/api/files/{project_id}/{filename}?t={int(time.time())}",
    }


@app.post("/api/projects/{project_id}/detect-faces")
def api_detect_faces(project_id: str, req: DetectFacesRequest) -> dict[str, Any]:
    """Scan the selected clip segment and return detected character thumbnails."""
    proj = _get_project(project_id)
    pdir = _safe_project_dir(project_id)
    thumb_dir = pdir / "faces"
    if thumb_dir.exists():
        shutil.rmtree(thumb_dir, ignore_errors=True)
    thumb_dir.mkdir(parents=True, exist_ok=True)

    clusters = engine.detect_video_characters(
        proj["video_path"],
        thumb_dir,
        start_sec=req.start_sec,
        end_sec=req.end_sec,
    )

    cluster_map: dict[str, np.ndarray] = {}
    items: list[dict[str, Any]] = []
    ts = int(time.time() * 1000)
    for cl in clusters:
        cluster_map[cl.cluster_id] = cl.embedding
        items.append(
            {
                "cluster_id": cl.cluster_id,
                "appearances": cl.appearances,
                "best_score": cl.best_score,
                "thumbnail_url": f"/api/files/{project_id}/faces/{cl.thumbnail_path.name}?t={ts}",
            }
        )

    with _projects_lock:
        proj["clusters"] = cluster_map

    return {"faces": items}


@app.post("/api/projects/{project_id}/swap")
def api_start_swap(project_id: str, req: SwapRequest) -> dict[str, Any]:
    """Launch background video face-swap and FB/IG Reels export job."""
    proj = _get_project(project_id)
    pdir = _safe_project_dir(project_id)

    source_faces: dict[str, Path] = proj.get("source_faces", {})
    source_image_path: Path | None = source_faces.get("A") or proj.get("source_image_path")

    raw_mappings: list[tuple[np.ndarray, Path]] | None = None
    target_emb: np.ndarray | None = None

    extra_cfg: dict[str, Any] | None = None
    if req.extra_character and req.extra_character.enabled:
        extra_media = proj.get("extra_char")
        if not extra_media or not Path(extra_media["path"]).exists():
            raise HTTPException(
                status_code=400,
                detail="Please upload a character video or full-body photo for Extra Character mode.",
            )
        swap_slot = req.extra_character.swap_slot.upper()
        face_img_path = None
        swap_char_face = swap_slot in {"A", "B"}
        if swap_char_face:
            face_img_path = source_faces.get(swap_slot)
            if not face_img_path or not face_img_path.exists():
                raise HTTPException(
                    status_code=400,
                    detail=f"Extra Character is set to use Face {swap_slot}. Please upload Face {swap_slot} first.",
                )
        extra_cfg = {
            "enabled": True,
            "path": extra_media["path"],
            "is_image": extra_media["is_image"],
            "swap_face": swap_char_face,
            "face_image_path": face_img_path,
            "x_pos": req.extra_character.x_pos,
            "scale": req.extra_character.scale,
            "enter_sec": req.extra_character.enter_sec,
            "flip_h": req.extra_character.flip_h,
            "match_tone": req.extra_character.match_tone,
        }

    if req.target_mode == "none":
        if not extra_cfg:
            raise HTTPException(
                status_code=400,
                detail="Select a face swap target OR enable Add Extra Character.",
            )
    elif req.target_mode == "selected" and req.face_mappings:
        raw_mappings = []
        for item in req.face_mappings:
            t_emb = proj["clusters"].get(item.cluster_id)
            slot_key = "B" if item.slot.upper() == "B" else "A"
            s_path = source_faces.get(slot_key)
            if t_emb is None:
                raise HTTPException(status_code=400, detail=f"Character {item.cluster_id} not found. Re-scan faces.")
            if not s_path or not s_path.exists():
                raise HTTPException(status_code=400, detail=f"Please upload Face {slot_key} photo first.")
            raw_mappings.append((t_emb, s_path))
    elif req.target_mode == "selected":
        if not source_image_path or not source_image_path.exists():
            raise HTTPException(status_code=400, detail="Please upload Face A photo first.")
        if not req.target_cluster_id:
            raise HTTPException(
                status_code=400,
                detail="Please detect and assign at least one target character face, or choose Largest/All faces.",
            )
        target_emb = proj["clusters"].get(req.target_cluster_id)
        if target_emb is None:
            raise HTTPException(
                status_code=400,
                detail="Selected character face was not found. Re-scan faces for this trim range.",
            )
    else:
        if not source_image_path or not source_image_path.exists():
            raise HTTPException(status_code=400, detail="Please upload Face A photo first.")

    job_id = uuid.uuid4().hex[:12]
    output_filename = f"reels_swap_{job_id}.mp4"
    output_path = pdir / output_filename
    preview_filename = f"preview_{job_id}.jpg"
    preview_path = pdir / preview_filename
    cancel_event = threading.Event()

    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "project_id": project_id,
            "status": "queued",
            "progress": 0.0,
            "message": "Queued for rendering...",
            "stats": {},
            "preview_url": None,
            "output_url": None,
            "output_filename": output_filename,
            "error": None,
            "cancel_event": cancel_event,
        }

    def _update_job(pct: float, msg: str, stats: dict[str, object]) -> None:
        with _jobs_lock:
            job = _jobs.get(job_id)
            if not job:
                return
            job["status"] = "running"
            job["progress"] = round(float(pct), 1)
            job["message"] = msg
            if stats:
                job["stats"] = stats
            if preview_path.exists():
                job["preview_url"] = f"/api/files/{project_id}/{preview_filename}?t={int(time.time() * 1000)}"

    def _worker() -> None:
        try:
            render_swapped_clip(
                engine=engine,
                cutout_engine=cutout_engine,
                video_path=proj["video_path"],
                source_image_path=source_image_path,
                output_path=output_path,
                preview_path=preview_path,
                start_sec=req.start_sec,
                end_sec=req.end_sec,
                target_mode=req.target_mode,
                target_embedding=target_emb,
                raw_mappings=raw_mappings,
                extra_character=extra_cfg,
                aspect_preset=req.aspect_preset,
                framing_mode=req.framing_mode,
                blend_alpha=max(0.1, min(1.0, req.blend_alpha)),
                sharpen_amount=max(0.0, min(1.0, req.sharpen_amount)),
                hd_restore=req.hd_restore,
                ai_badge=req.ai_badge,
                cap_fps_30=req.cap_fps_30,
                progress_cb=_update_job,
                cancel_event=cancel_event,
            )
            with _jobs_lock:
                job = _jobs[job_id]
                job["status"] = "done"
                job["progress"] = 100.0
                job["message"] = "Export ready for Facebook & Instagram!"
                job["output_url"] = f"/api/files/{project_id}/{output_filename}"
        except Exception as exc:  # noqa: BLE001
            with _jobs_lock:
                job = _jobs[job_id]
                job["status"] = "cancelled" if cancel_event.is_set() else "error"
                job["error"] = str(exc)
                job["message"] = str(exc)

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> dict[str, Any]:
    """Poll face-swap job progress, live preview, and output URL."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {k: v for k, v in job.items() if k != "cancel_event"}


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> dict[str, Any]:
    """Signal a running swap job to cancel."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        job["cancel_event"].set()
    return {"ok": True}


@app.get("/api/files/{project_id}/{subpath:path}")
def api_serve_project_file(project_id: str, subpath: str, download: int = 0) -> FileResponse:
    """Safely serve uploaded clips, thumbnails, previews, and exported MP4s."""
    pdir = _safe_project_dir(project_id).resolve()
    target = (pdir / subpath).resolve()
    if pdir not in target.parents and target != pdir:
        raise HTTPException(status_code=403, detail="Forbidden path")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    if download:
        return FileResponse(
            target,
            filename=target.name,
            media_type="application/octet-stream",
        )
    return FileResponse(target)
