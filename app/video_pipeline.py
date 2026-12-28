"""Video probing, frame-by-frame face swapping, and FB/IG Reels FFmpeg export."""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import imageio_ffmpeg
import numpy as np

from .character_compositor import HumanCutoutEngine, composite_character
from .face_engine import FaceSwapEngine

ASPECT_PRESETS: dict[str, tuple[int, int] | None] = {
    "reels_9_16": (1080, 1920),
    "youtube_16_9": (1920, 1080),
    "portrait_4_5": (1080, 1350),
    "square_1_1": (1080, 1080),
    "original": None,
}


@dataclass
class VideoInfo:
    """Basic metadata about an uploaded video clip."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    has_audio: bool


def get_ffmpeg_exe() -> str:
    """Return path to a working ffmpeg executable."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _detect_audio_stream(ffmpeg_exe: str, video_path: Path) -> bool:
    """Return True if the video file contains at least one audio stream."""
    proc = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(re.search(r"Stream #\d+:\d+.*: Audio:", proc.stderr or ""))


def probe_video(video_path: Path) -> VideoInfo:
    """Inspect video dimensions, FPS, duration, and audio presence."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open video file. Make sure it is a valid MP4/MOV/MKV/WebM clip.")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = round(frame_count / fps, 2) if frame_count > 0 else 0.0
    finally:
        if char_cap is not None:
            char_cap.release()
        cap.release()

    if width <= 0 or height <= 0:
        raise ValueError("Video stream has invalid dimensions.")

    has_audio = _detect_audio_stream(get_ffmpeg_exe(), video_path)
    return VideoInfo(
        width=width,
        height=height,
        fps=round(fps, 3),
        frame_count=frame_count,
        duration_sec=duration_sec,
        has_audio=has_audio,
    )


def _draw_ai_badge(frame_bgr: np.ndarray, label: str = "AI Face Swap") -> np.ndarray:
    """Overlay a subtle, Reels-safe AI disclosure pill in the top-left corner."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.85, w / 1200.0))
    thickness = max(1, int(round(scale * 2)))
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)

    margin_x = max(16, int(w * 0.025))
    margin_y = max(16, int(h * 0.025))
    pad_x = 12
    pad_y = 8
    x1, y1 = margin_x, margin_y
    x2, y2 = x1 + tw + pad_x * 2, y1 + th + pad_y * 2 + baseline

    overlay = out.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 20, 28), -1)
    cv2.addWeighted(overlay, 0.62, out, 0.38, 0, out)
    cv2.rectangle(out, (x1, y1), (x2, y2), (120, 140, 255), 1)
    cv2.putText(
        out,
        label,
        (x1 + pad_x, y1 + pad_y + th),
        font,
        scale,
        (242, 245, 255),
        thickness,
        cv2.LINE_AA,
    )
    return out


def _build_video_filter(aspect_preset: str, framing_mode: str) -> str:
    """Build an FFmpeg -vf filter string for Facebook/Instagram aspect formatting."""
    target = ASPECT_PRESETS.get(aspect_preset)
    if target is None:
        return "scale=trunc(iw/2)*2:trunc(ih/2)*2"

    tw, th = target
    if framing_mode == "center_crop":
        return (
            f"scale={tw}:{th}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={tw}:{th},setsar=1"
        )

    # Default 'blur_bg': blurred darkened canvas behind crisp centered clip.
    return (
        f"split=2[bg][fg];"
        f"[bg]scale={tw}:{th}:force_original_aspect_ratio=increase,"
        f"crop={tw}:{th},boxblur=24:2,eq=brightness=-0.12[bg_blur];"
        f"[fg]scale={tw}:{th}:force_original_aspect_ratio=decrease:flags=lanczos[fg_fit];"
        f"[bg_blur][fg_fit]overlay=(W-w)/2:(H-h)/2,setsar=1"
    )


def render_swapped_clip(
    engine: FaceSwapEngine,
    cutout_engine: HumanCutoutEngine | None,
    video_path: Path,
    source_image_path: Path | None,
    output_path: Path,
    preview_path: Path,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    target_mode: str = "selected",
    target_embedding: np.ndarray | None = None,
    raw_mappings: list[tuple[np.ndarray, Path]] | None = None,
    extra_character: dict[str, object] | None = None,
    aspect_preset: str = "reels_9_16",
    framing_mode: str = "blur_bg",
    blend_alpha: float = 1.0,
    sharpen_amount: float = 0.25,
    hd_restore: bool = True,
    ai_badge: bool = False,
    cap_fps_30: bool = False,
    progress_cb: Callable[[float, str, dict[str, object]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Trim, face-swap, format for FB/IG, and mux audio into a ready-to-post MP4."""
    info = probe_video(video_path)
    start_sec = max(0.0, float(start_sec))
    effective_end = (
        min(info.duration_sec, float(end_sec))
        if end_sec is not None and end_sec > start_sec
        else info.duration_sec
    )
    clip_duration = max(0.1, effective_end - start_sec)

    if progress_cb:
        progress_cb(2.0, "Loading AI models & analyzing source face...", {})

    engine.ensure_loaded(
        progress_cb=lambda pct, msg: progress_cb(
            2.0 + (pct * 0.13),
            msg,
            {},
        )
        if progress_cb
        else None,
        with_gfpgan=hd_restore,
    )

    compiled_mappings: list[tuple[np.ndarray, object, np.ndarray]] | None = None
    source_face = None
    source_latent = None
    if raw_mappings:
        compiled_mappings = []
        for t_emb, s_img_path in raw_mappings:
            s_face = engine.extract_source_face(s_img_path)
            s_lat = engine.compute_source_latent(s_face)
            compiled_mappings.append((t_emb, s_face, s_lat))
        source_face = compiled_mappings[0][1]
        source_latent = compiled_mappings[0][2]
    elif target_mode != "none":
        if source_image_path is None:
            raise ValueError("Source face image is required.")
        source_face = engine.extract_source_face(source_image_path)
        source_latent = engine.compute_source_latent(source_face)

    # Prepare optional extra full-body character (video or static image)
    char_is_image = False
    char_static_bgr: np.ndarray | None = None
    char_static_alpha: np.ndarray | None = None
    char_cap: cv2.VideoCapture | None = None
    char_fps = 25.0
    char_swap_face = None
    char_swap_latent = None

    if extra_character and extra_character.get("enabled"):
        if cutout_engine is None:
            raise RuntimeError("HumanCutoutEngine is required for extra character compositing.")
        cutout_engine.ensure_loaded(
            progress_cb=lambda pct, msg: progress_cb(12.0, msg, {}) if progress_cb else None
        )
        char_path = Path(str(extra_character["path"]))
        if extra_character.get("swap_face") and extra_character.get("face_image_path"):
            char_swap_face = engine.extract_source_face(Path(str(extra_character["face_image_path"])))
            char_swap_latent = engine.compute_source_latent(char_swap_face)

        if bool(extra_character.get("is_image")):
            char_is_image = True
            img = cv2.imread(str(char_path))
            if img is None:
                raise ValueError("Could not read extra character image.")
            if char_swap_face is not None:
                img = engine.swap_frame(
                    img,
                    char_swap_face,
                    source_latent=char_swap_latent,
                    target_mode="largest",
                    blend_alpha=blend_alpha,
                    sharpen_amount=sharpen_amount,
                    hd_restore=hd_restore,
                )
            char_static_bgr = img
            char_static_alpha = cutout_engine.extract_alpha(img)
        else:
            char_cap = cv2.VideoCapture(str(char_path))
            if not char_cap.isOpened():
                raise ValueError("Could not open extra character video clip.")
            c_fps = float(char_cap.get(cv2.CAP_PROP_FPS) or 25.0)
            char_fps = c_fps if 1.0 < c_fps <= 120.0 else 25.0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open input video for processing.")

    ffmpeg_exe = get_ffmpeg_exe()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.with_suffix(".tmp.mp4")
    ffmpeg_log_path = output_path.with_suffix(".ffmpeg.log")

    src_fps = info.fps
    frame_stride = 2 if (cap_fps_30 and src_fps > 34.0) else 1
    out_fps = src_fps / frame_stride

    start_frame = int(start_sec * src_fps)
    end_frame = max(start_frame + 1, int(effective_end * src_fps))
    total_src_frames = max(1, end_frame - start_frame)
    expected_out_frames = max(1, (total_src_frames + frame_stride - 1) // frame_stride)

    vf_filter = _build_video_filter(aspect_preset, framing_mode)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{info.width}x{info.height}",
        "-r",
        f"{out_fps:.3f}",
        "-i",
        "-",
    ]
    if info.has_audio:
        cmd.extend(["-ss", f"{start_sec:.3f}", "-t", f"{clip_duration:.3f}", "-i", str(video_path)])

    cmd.extend(["-vf", vf_filter])
    if info.has_audio:
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "256k", "-shortest"])
    else:
        cmd.append("-an")

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_output),
        ]
    )

    log_file = ffmpeg_log_path.open("w", encoding="utf-8", errors="replace")
    ffmpeg_proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=log_file,
    )

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        t_start = time.perf_counter()
        processed = 0
        src_idx = start_frame

        while src_idx < end_frame:
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("Job cancelled by user.")

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if (src_idx - start_frame) % frame_stride == 0:
                if target_mode == "none" and not compiled_mappings:
                    swapped = frame
                else:
                    swapped = engine.swap_frame(
                        frame,
                        source_face,
                        source_latent=source_latent,
                        target_mode=target_mode,
                        target_embedding=target_embedding,
                        face_mappings=compiled_mappings,
                        blend_alpha=blend_alpha,
                        sharpen_amount=sharpen_amount,
                        hd_restore=hd_restore,
                    )

                if extra_character and extra_character.get("enabled"):
                    clip_t = (src_idx - start_frame) / src_fps
                    enter_sec = float(extra_character.get("enter_sec") or 0.0)
                    if clip_t >= enter_sec:
                        x_pos = float(extra_character.get("x_pos") or 0.72)
                        scale_pct = float(extra_character.get("scale") or 0.78)
                        flip_h = bool(extra_character.get("flip_h"))
                        match_tone = bool(extra_character.get("match_tone", True))

                        if char_is_image and char_static_bgr is not None and char_static_alpha is not None:
                            swapped = composite_character(
                                swapped,
                                char_static_bgr,
                                char_static_alpha,
                                x_center_pct=x_pos,
                                scale_pct=scale_pct,
                                flip_h=flip_h,
                                match_tone=match_tone,
                            )
                        elif char_cap is not None:
                            c_ok, c_frame = char_cap.read()
                            if not c_ok or c_frame is None:
                                char_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                c_ok, c_frame = char_cap.read()
                            if c_ok and c_frame is not None:
                                if char_swap_face is not None:
                                    c_frame = engine.swap_frame(
                                        c_frame,
                                        char_swap_face,
                                        source_latent=char_swap_latent,
                                        target_mode="largest",
                                        blend_alpha=blend_alpha,
                                        sharpen_amount=sharpen_amount,
                                        hd_restore=hd_restore,
                                    )
                                c_alpha = cutout_engine.extract_alpha(c_frame)
                                swapped = composite_character(
                                    swapped,
                                    c_frame,
                                    c_alpha,
                                    x_center_pct=x_pos,
                                    scale_pct=scale_pct,
                                    flip_h=flip_h,
                                    match_tone=match_tone,
                                )

                if ai_badge:
                    swapped = _draw_ai_badge(swapped)

                if ffmpeg_proc.stdin is None:
                    raise RuntimeError("FFmpeg input pipe closed unexpectedly.")
                ffmpeg_proc.stdin.write(swapped.tobytes())
                processed += 1

                if processed == 1 or processed % 15 == 0:
                    preview_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(
                        str(preview_path),
                        swapped,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
                    )

                if progress_cb and (processed == 1 or processed % 4 == 0 or src_idx + 1 >= end_frame):
                    elapsed = max(0.01, time.perf_counter() - t_start)
                    speed_fps = processed / elapsed
                    remaining_frames = max(0, expected_out_frames - processed)
                    eta_sec = remaining_frames / max(0.1, speed_fps)
                    pct = 15.0 + min(80.0, (processed / expected_out_frames) * 80.0)
                    progress_cb(
                        pct,
                        f"Swapping frame {processed}/{expected_out_frames} ({speed_fps:.1f} fps)",
                        {
                            "current_frame": processed,
                            "total_frames": expected_out_frames,
                            "fps_speed": round(speed_fps, 1),
                            "eta_sec": round(eta_sec, 1),
                        },
                    )

            src_idx += 1

        if ffmpeg_proc.stdin:
            ffmpeg_proc.stdin.close()
        if progress_cb:
            progress_cb(96.0, "Finalizing MP4 & syncing audio for FB/IG...", {})

        ret = ffmpeg_proc.wait()
        log_file.close()
        if ret != 0:
            err_tail = ""
            if ffmpeg_log_path.exists():
                err_tail = ffmpeg_log_path.read_text(encoding="utf-8", errors="replace")[-800:]
            raise RuntimeError(f"FFmpeg encoding failed (code {ret}): {err_tail}")

        tmp_output.replace(output_path)
        if ffmpeg_log_path.exists():
            ffmpeg_log_path.unlink(missing_ok=True)

        if progress_cb:
            progress_cb(100.0, "Export complete! Ready for Facebook & Instagram.", {})
        return output_path
    except Exception:
        if ffmpeg_proc.stdin and not ffmpeg_proc.stdin.closed:
            try:
                ffmpeg_proc.stdin.close()
            except OSError:
                pass
        if ffmpeg_proc.poll() is None:
            ffmpeg_proc.terminate()
            try:
                ffmpeg_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                ffmpeg_proc.kill()
        log_file.close()
        tmp_output.unlink(missing_ok=True)
        raise
    finally:
        if char_cap is not None:
            char_cap.release()
        cap.release()
