"""Fast GPU-accelerated face detection, character clustering, swapping, and GFPGAN HD restoration."""

from __future__ import annotations

import concurrent.futures
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import imageio_ffmpeg
import insightface
import numpy as np
import onnxruntime as ort
from insightface.app.common import Face
from insightface.utils import face_align

from .models_manager import (
    INSIGHTFACE_ROOT,
    ensure_gfpgan_model,
    ensure_inswapper_model,
    get_execution_providers,
)


@dataclass
class FaceCluster:
    """Represents a recurring face/character detected across sampled clip frames."""

    cluster_id: str
    embedding: np.ndarray
    appearances: int
    thumbnail_path: Path
    best_score: float


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two unit-normalized face embeddings."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def _crop_face_thumbnail(frame_bgr: np.ndarray, bbox: np.ndarray, out_path: Path) -> None:
    """Save a padded square 192x192 thumbnail crop for a detected face."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1
    pad = max(bw, bh) * 0.28
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    half = max(bw, bh) * 0.5 + pad

    nx1 = max(0, int(cx - half))
    ny1 = max(0, int(cy - half))
    nx2 = min(w, int(cx + half))
    ny2 = min(h, int(cy + half))
    crop = frame_bgr[ny1:ny2, nx1:nx2]
    if crop.size == 0:
        crop = frame_bgr
    resized = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def _build_feathered_mask(size: int, margin_ratio: float = 0.09, blur_ratio: float = 0.08) -> np.ndarray:
    """Create a reusable soft-edged square mask in template space [0..1] float32 (S, S, 1)."""
    mask = np.zeros((size, size), dtype=np.float32)
    margin = max(2, int(size * margin_ratio))
    mask[margin : size - margin, margin : size - margin] = 1.0
    k = max(3, int(size * blur_ratio) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask[:, :, None]


def _paste_roi_fast(
    frame_bgr: np.ndarray,
    patch_bgr: np.ndarray,
    M: np.ndarray,
    template_mask: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Warp and blend a face patch only inside its frame bounding box (avoids full-frame float math)."""
    h, w = frame_bgr.shape[:2]
    size = patch_bgr.shape[0]
    IM = cv2.invertAffineTransform(M)

    corners = np.array(
        [[0.0, 0.0, 1.0], [size, 0.0, 1.0], [size, size, 1.0], [0.0, size, 1.0]],
        dtype=np.float32,
    )
    mapped = corners @ IM.T
    rx1 = max(0, int(np.floor(mapped[:, 0].min())) - 2)
    ry1 = max(0, int(np.floor(mapped[:, 1].min())) - 2)
    rx2 = min(w, int(np.ceil(mapped[:, 0].max())) + 2)
    ry2 = min(h, int(np.ceil(mapped[:, 1].max())) + 2)
    if rx2 <= rx1 or ry2 <= ry1:
        return frame_bgr

    roi_w = rx2 - rx1
    roi_h = ry2 - ry1
    IM_roi = IM.copy()
    IM_roi[0, 2] -= rx1
    IM_roi[1, 2] -= ry1

    warped_patch = cv2.warpAffine(
        patch_bgr,
        IM_roi,
        (roi_w, roi_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    warped_mask = cv2.warpAffine(
        template_mask,
        IM_roi,
        (roi_w, roi_h),
        flags=cv2.INTER_LINEAR,
        borderValue=0.0,
    )
    if alpha < 0.999:
        warped_mask = warped_mask * alpha
    warped_mask = warped_mask[:, :, None]

    roi_orig = frame_bgr[ry1:ry2, rx1:rx2]
    blended = (
        warped_mask * warped_patch.astype(np.float32)
        + (1.0 - warped_mask) * roi_orig.astype(np.float32)
    )
    frame_bgr[ry1:ry2, rx1:rx2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame_bgr


def _sharpen_roi(frame_bgr: np.ndarray, bbox: np.ndarray, amount: float) -> None:
    """Apply lightweight localized unsharp masking in-place around the swapped face."""
    if amount <= 0.0:
        return
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    rx1 = max(0, x1)
    ry1 = max(0, y1)
    rx2 = min(w, x2)
    ry2 = min(h, y2)
    if rx2 <= rx1 or ry2 <= ry1:
        return
    roi = frame_bgr[ry1:ry2, rx1:rx2]
    blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=1.1)
    frame_bgr[ry1:ry2, rx1:rx2] = cv2.addWeighted(roi, 1.0 + amount, blurred, -amount, 0)


class FaceSwapEngine:
    """Lazy-loading, thread-safe InsightFace + ROI paste + GFPGANv1.4 HD restoration engine."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._analyzer: Any | None = None
        self._swapper: Any | None = None
        self._gfpgan: ort.InferenceSession | None = None
        self._gfpgan_input_name: str = "input"
        self._providers: list[Any] = get_execution_providers()
        self._mask_128 = _build_feathered_mask(128, margin_ratio=0.07, blur_ratio=0.08)
        self._mask_512 = _build_feathered_mask(512, margin_ratio=0.08, blur_ratio=0.09)

    @property
    def providers(self) -> list[Any]:
        return self._providers

    def ensure_loaded(
        self,
        progress_cb: Callable[[float, str], None] | None = None,
        with_gfpgan: bool = True,
    ) -> None:
        """Load detection/recognition (only needed modules), inswapper_128, and optional GFPGANv1.4."""
        with self._lock:
            if self._analyzer is None:
                if progress_cb:
                    progress_cb(5.0, "Loading fast face detection & recognition (buffalo_l)...")
                INSIGHTFACE_ROOT.mkdir(parents=True, exist_ok=True)
                analyzer = insightface.app.FaceAnalysis(
                    name="buffalo_l",
                    root=str(INSIGHTFACE_ROOT),
                    providers=self._providers,
                    allowed_modules=["detection", "recognition"],
                )
                analyzer.prepare(ctx_id=0, det_size=(480, 480))
                self._analyzer = analyzer

            if self._swapper is None:
                model_path = ensure_inswapper_model(progress_cb=progress_cb)
                if progress_cb:
                    progress_cb(75.0, "Initializing inswapper_128 GPU engine...")
                self._swapper = insightface.model_zoo.get_model(
                    str(model_path),
                    providers=self._providers,
                )

            if with_gfpgan and self._gfpgan is None:
                gfpgan_path = ensure_gfpgan_model(progress_cb=progress_cb)
                if progress_cb:
                    progress_cb(95.0, "Initializing GFPGANv1.4 HD face restoration...")
                self._gfpgan = ort.InferenceSession(str(gfpgan_path), providers=self._providers)
                self._gfpgan_input_name = self._gfpgan.get_inputs()[0].name

    def _detect_faces_fast(self, frame_bgr: np.ndarray, need_embeddings: bool) -> list[Face]:
        """Detect faces; skip recognition embedding pass when not matching by character ID."""
        if need_embeddings:
            return self._analyzer.get(frame_bgr)

        bboxes, kpss = self._analyzer.det_model.detect(frame_bgr, max_num=0, metric="default")
        if bboxes is None or bboxes.shape[0] == 0:
            return []
        faces: list[Face] = []
        for i in range(bboxes.shape[0]):
            bbox = bboxes[i, 0:4]
            det_score = float(bboxes[i, 4])
            kps = kpss[i] if kpss is not None else None
            faces.append(Face(bbox=bbox, kps=kps, det_score=det_score))
        return faces

    def compute_source_latent(self, source_face: Face) -> np.ndarray:
        """Precompute normalized InSwapper identity latent vector once per job."""
        latent = source_face.normed_embedding.reshape((1, -1))
        latent = np.dot(latent, self._swapper.emap)
        latent /= np.linalg.norm(latent)
        return latent.astype(np.float32)

    def extract_source_face(self, image_path: Path) -> Face:
        """Detect and return the dominant face from a source portrait photo."""
        self.ensure_loaded(with_gfpgan=False)
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError("Could not read source face image file.")

        faces = self._analyzer.get(img)
        if not faces:
            raise ValueError(
                "No face detected in the uploaded photo. Please upload a clear front-facing photo."
            )

        return max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) * float(f.det_score),
        )

    def _sample_frames_fast(
        self,
        video_path: Path,
        start_sec: float,
        end_sec: float | None,
        sample_count: int,
    ) -> list[np.ndarray]:
        """Extract evenly spaced frames via parallel FFmpeg -ss seeks (fast even on all-I-frame clips)."""
        ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video clip.")
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = total_frames / fps if total_frames > 0 else 0.0
        finally:
            cap.release()

        s_sec = max(0.0, float(start_sec))
        e_sec = min(duration, float(end_sec)) if end_sec and end_sec > s_sec else duration
        if e_sec <= s_sec:
            e_sec = max(s_sec + 0.5, duration)

        timestamps = np.linspace(s_sec, max(s_sec, e_sec - 0.15), num=sample_count)
        frames: list[np.ndarray] = []

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            def _grab(idx_ts: tuple[int, float]) -> Path | None:
                idx, ts = idx_ts
                out_file = tmp_path / f"f_{idx:02d}.jpg"
                cmd = [
                    ffmpeg_exe,
                    "-y",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "4",
                    str(out_file),
                ]
                proc = subprocess.run(cmd, capture_output=True, check=False)
                return out_file if proc.returncode == 0 and out_file.exists() else None

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_grab, enumerate(timestamps)))

            for path in results:
                if path is not None:
                    img = cv2.imread(str(path))
                    if img is not None:
                        frames.append(img)

        return frames

    def detect_video_characters(
        self,
        video_path: Path,
        thumb_dir: Path,
        start_sec: float = 0.0,
        end_sec: float | None = None,
        sample_count: int = 12,
    ) -> list[FaceCluster]:
        """Sample frames in [start_sec, end_sec] and cluster unique characters rapidly."""
        self.ensure_loaded(with_gfpgan=False)
        sampled_frames = self._sample_frames_fast(video_path, start_sec, end_sec, sample_count)

        clusters: list[dict[str, Any]] = []
        for frame in sampled_frames:
            faces = self._analyzer.get(frame)
            for face in faces:
                if float(face.det_score) < 0.55:
                    continue
                emb = face.normed_embedding
                box_area = float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
                quality = box_area * float(face.det_score)

                best_match: dict[str, Any] | None = None
                best_sim = 0.44
                for cluster in clusters:
                    sim = _cosine_similarity(emb, cluster["embedding"])
                    if sim > best_sim:
                        best_sim = sim
                        best_match = cluster

                if best_match is None:
                    clusters.append(
                        {
                            "embedding": emb.copy(),
                            "sum_emb": emb.copy(),
                            "count": 1,
                            "best_quality": quality,
                            "best_score": float(face.det_score),
                            "best_frame": frame.copy(),
                            "best_bbox": face.bbox.copy(),
                        }
                    )
                else:
                    best_match["count"] += 1
                    best_match["sum_emb"] = best_match["sum_emb"] + emb
                    norm = np.linalg.norm(best_match["sum_emb"])
                    if norm > 1e-8:
                        best_match["embedding"] = best_match["sum_emb"] / norm
                    if quality > best_match["best_quality"]:
                        best_match["best_quality"] = quality
                        best_match["best_score"] = float(face.det_score)
                        best_match["best_frame"] = frame.copy()
                        best_match["best_bbox"] = face.bbox.copy()

        clusters.sort(key=lambda c: (c["count"], c["best_quality"]), reverse=True)
        results: list[FaceCluster] = []
        for idx, item in enumerate(clusters[:8], start=1):
            cid = f"face_{idx}"
            thumb_path = thumb_dir / f"{cid}.jpg"
            _crop_face_thumbnail(item["best_frame"], item["best_bbox"], thumb_path)
            results.append(
                FaceCluster(
                    cluster_id=cid,
                    embedding=item["embedding"],
                    appearances=int(item["count"]),
                    thumbnail_path=thumb_path,
                    best_score=round(float(item["best_score"]), 3),
                )
            )
        return results

    def _restore_face_gfpgan(self, frame_bgr: np.ndarray, kps: np.ndarray, blend_alpha: float) -> np.ndarray:
        """Run GFPGANv1.4 512x512 restoration on the swapped face crop and paste fast in ROI."""
        if self._gfpgan is None or kps is None:
            return frame_bgr

        crop_512, M_512 = face_align.norm_crop2(frame_bgr, kps, 512)
        inp = (crop_512[:, :, ::-1].astype(np.float32) * (1.0 / 127.5)) - 1.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        pred = self._gfpgan.run(None, {self._gfpgan_input_name: inp})[0][0]
        pred = np.clip(np.transpose(pred, (1, 2, 0)) * 0.5 + 0.5, 0.0, 1.0) * 255.0
        restored_512 = pred[:, :, ::-1].astype(np.uint8)
        return _paste_roi_fast(frame_bgr, restored_512, M_512, self._mask_512, alpha=blend_alpha)

    def swap_frame(
        self,
        frame_bgr: np.ndarray,
        source_face: Face,
        source_latent: np.ndarray | None = None,
        target_mode: str = "selected",
        target_embedding: np.ndarray | None = None,
        face_mappings: list[tuple[np.ndarray, Face, np.ndarray]] | None = None,
        similarity_threshold: float = 0.36,
        blend_alpha: float = 1.0,
        sharpen_amount: float = 0.25,
        hd_restore: bool = True,
    ) -> np.ndarray:
        """Swap one or multiple matched faces in a single BGR frame with ROI paste + optional GFPGAN HD."""
        need_emb = bool(face_mappings) or (target_mode == "selected" and target_embedding is not None)
        faces = self._detect_faces_fast(frame_bgr, need_embeddings=need_emb)
        if not faces:
            return frame_bgr

        # List of (target_face, source_latent) pairs to apply on this frame.
        swap_jobs: list[tuple[Face, np.ndarray]] = []

        if face_mappings:
            used_face_indices: set[int] = set()
            candidates: list[tuple[float, int, np.ndarray]] = []
            for f_idx, f in enumerate(faces):
                if float(f.det_score) < 0.42:
                    continue
                for target_emb, _src_face, src_lat in face_mappings:
                    sim = _cosine_similarity(f.normed_embedding, target_emb)
                    if sim >= similarity_threshold:
                        candidates.append((sim, f_idx, src_lat))
            candidates.sort(key=lambda item: item[0], reverse=True)
            used_latents: set[int] = set()
            for _sim, f_idx, src_lat in candidates:
                if f_idx in used_face_indices or id(src_lat) in used_latents:
                    continue
                used_face_indices.add(f_idx)
                used_latents.add(id(src_lat))
                swap_jobs.append((faces[f_idx], src_lat))
        else:
            if source_latent is None:
                source_latent = self.compute_source_latent(source_face)
            if target_mode == "all":
                for f in faces:
                    if float(f.det_score) >= 0.45:
                        swap_jobs.append((f, source_latent))
            elif target_mode == "largest" or target_embedding is None:
                best = max(
                    faces,
                    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                )
                if float(best.det_score) >= 0.45:
                    swap_jobs.append((best, source_latent))
            else:
                scored = [
                    (f, _cosine_similarity(f.normed_embedding, target_embedding))
                    for f in faces
                    if float(f.det_score) >= 0.42
                ]
                scored.sort(key=lambda item: item[1], reverse=True)
                if scored and scored[0][1] >= similarity_threshold:
                    swap_jobs.append((scored[0][0], source_latent))

        if not swap_jobs:
            return frame_bgr

        out_frame = frame_bgr.copy()
        for target_face, active_latent in swap_jobs:
            aimg, M = face_align.norm_crop2(out_frame, target_face.kps, 128)
            blob = cv2.dnn.blobFromImage(aimg, 1.0 / 255.0, (128, 128), (0.0, 0.0, 0.0), swapRB=True)
            pred = self._swapper.session.run(
                self._swapper.output_names,
                {self._swapper.input_names[0]: blob, self._swapper.input_names[1]: active_latent},
            )[0]
            bgr_fake = np.clip(255.0 * pred.transpose((0, 2, 3, 1))[0], 0, 255).astype(np.uint8)[:, :, ::-1]
            out_frame = _paste_roi_fast(out_frame, bgr_fake, M, self._mask_128, alpha=blend_alpha)

            if hd_restore and self._gfpgan is not None:
                out_frame = self._restore_face_gfpgan(out_frame, target_face.kps, blend_alpha=min(1.0, blend_alpha))

            if sharpen_amount > 0.0:
                _sharpen_roi(out_frame, target_face.bbox, sharpen_amount)

        return out_frame
