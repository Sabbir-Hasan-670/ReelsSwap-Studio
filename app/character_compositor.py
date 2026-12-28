"""AI human background cutout (RMBG-1.4) and full-body scene compositing."""

from __future__ import annotations

import threading
from typing import Any, Callable

import cv2
import numpy as np
import onnxruntime as ort

from .models_manager import ensure_rmbg_model, get_execution_providers


class HumanCutoutEngine:
    """Lazy-loading ONNX Runtime wrapper around BRIA RMBG-1.4 background removal."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: ort.InferenceSession | None = None
        self._input_name: str = "input"
        self._providers: list[Any] = get_execution_providers()

    def ensure_loaded(
        self,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> None:
        """Load rmbg_1_4.onnx on CUDA/CPU if not initialized."""
        with self._lock:
            if self._session is None:
                model_path = ensure_rmbg_model(progress_cb=progress_cb)
                if progress_cb:
                    progress_cb(98.0, "Initializing RMBG-1.4 character cutout engine...")
                self._session = ort.InferenceSession(str(model_path), providers=self._providers)
                self._input_name = self._session.get_inputs()[0].name

    def extract_alpha(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return a float32 alpha matte in [0.0, 1.0] matching frame_bgr height and width."""
        self.ensure_loaded()
        h, w = frame_bgr.shape[:2]
        resized = cv2.resize(frame_bgr, (1024, 1024), interpolation=cv2.INTER_LINEAR)
        rgb = resized[:, :, ::-1].astype(np.float32) * (1.0 / 255.0) - 0.5
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]

        pred = self._session.run(None, {self._input_name: inp})[0][0, 0]
        p_min = float(pred.min())
        p_max = float(pred.max())
        if p_max - p_min > 1e-6:
            pred = (pred - p_min) / (p_max - p_min)
        else:
            pred = np.zeros_like(pred)

        alpha = cv2.resize(pred.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        # Clean weak background noise and softly feather edges.
        alpha = np.clip((alpha - 0.08) / 0.88, 0.0, 1.0)
        return cv2.GaussianBlur(alpha, (3, 3), 0)


def _match_scene_lighting(
    fg_bgr: np.ndarray,
    alpha: np.ndarray,
    bg_region_bgr: np.ndarray,
    strength: float = 0.22,
) -> np.ndarray:
    """Nudge foreground brightness and color temperature subtly toward the background patch."""
    mask = alpha > 0.35
    if int(mask.sum()) < 50:
        return fg_bgr

    fg_f = fg_bgr.astype(np.float32)
    fg_mean = fg_f[mask].mean(axis=0)
    bg_mean = bg_region_bgr.astype(np.float32).mean(axis=(0, 1))
    shift = (bg_mean - fg_mean) * strength
    adjusted = np.clip(fg_f + shift[None, None, :], 0.0, 255.0)
    return adjusted.astype(np.uint8)


def composite_character(
    bg_bgr: np.ndarray,
    char_bgr: np.ndarray,
    alpha_mask: np.ndarray,
    *,
    x_center_pct: float = 0.72,
    scale_pct: float = 0.78,
    flip_h: bool = False,
    match_tone: bool = True,
) -> np.ndarray:
    """Composite a cut-out character onto bg_bgr anchored along the bottom edge."""
    bg_h, bg_w = bg_bgr.shape[:2]
    fg_img = cv2.flip(char_bgr, 1) if flip_h else char_bgr
    fg_alpha = cv2.flip(alpha_mask, 1) if flip_h else alpha_mask

    # Tighten horizontal/vertical bounds to non-transparent pixels for clean positioning.
    ys, xs = np.where(fg_alpha > 0.05)
    if len(xs) == 0 or len(ys) == 0:
        return bg_bgr
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    fg_img = fg_img[y1:y2, x1:x2]
    fg_alpha = fg_alpha[y1:y2, x1:x2]

    crop_h, crop_w = fg_img.shape[:2]
    target_h = max(32, int(round(bg_h * max(0.25, min(1.2, scale_pct)))))
    target_w = max(16, int(round(crop_w * (target_h / max(1, crop_h)))))

    fg_resized = cv2.resize(fg_img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    alpha_resized = cv2.resize(fg_alpha, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # Bottom-anchor character at horizontal x_center_pct.
    cx = int(round(bg_w * max(0.05, min(0.95, x_center_pct))))
    dst_x1 = cx - target_w // 2
    dst_y1 = bg_h - target_h
    dst_x2 = dst_x1 + target_w
    dst_y2 = bg_h

    # Clip against background canvas bounds.
    clip_x1 = max(0, dst_x1)
    clip_y1 = max(0, dst_y1)
    clip_x2 = min(bg_w, dst_x2)
    clip_y2 = min(bg_h, dst_y2)
    if clip_x2 <= clip_x1 or clip_y2 <= clip_y1:
        return bg_bgr

    src_x1 = clip_x1 - dst_x1
    src_y1 = clip_y1 - dst_y1
    src_x2 = src_x1 + (clip_x2 - clip_x1)
    src_y2 = src_y1 + (clip_y2 - clip_y1)

    fg_patch = fg_resized[src_y1:src_y2, src_x1:src_x2]
    a_patch = alpha_resized[src_y1:src_y2, src_x1:src_x2]
    bg_patch = bg_bgr[clip_y1:clip_y2, clip_x1:clip_x2]

    if match_tone:
        fg_patch = _match_scene_lighting(fg_patch, a_patch, bg_patch)

    a_3 = a_patch[:, :, None]
    out = bg_bgr.copy()
    blended = a_3 * fg_patch.astype(np.float32) + (1.0 - a_3) * bg_patch.astype(np.float32)
    out[clip_y1:clip_y2, clip_x1:clip_x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out
