"""Model discovery, downloading, and caching for face detection, swapping, and restoration."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any, Callable

import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
INSIGHTFACE_ROOT = MODELS_DIR / "insightface"
BUFFALO_DIR = INSIGHTFACE_ROOT / "models" / "buffalo_l"
INSWAPPER_PATH = MODELS_DIR / "inswapper_128.onnx"
GFPGAN_PATH = MODELS_DIR / "GFPGANv1.4.onnx"
RMBG_PATH = MODELS_DIR / "rmbg_1_4.onnx"

INSWAPPER_URLS = (
    "https://huggingface.co/ModelsLab/inswapper/resolve/main/inswapper_128.onnx",
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
)

GFPGAN_URLS = (
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/facerestore_models/GFPGANv1.4.onnx",
    "https://huggingface.co/Neus/GFPGANv1.4/resolve/6c8b1d34e55aab387f249b3012c250618ffde303/GFPGANv1.4.onnx",
)

RMBG_URLS = (
    "https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx",
)

MIN_INSWAPPER_BYTES = 100 * 1024 * 1024
MIN_GFPGAN_BYTES = 100 * 1024 * 1024
MIN_RMBG_BYTES = 100 * 1024 * 1024


def get_execution_providers() -> list[Any]:
    """Return preferred ONNX Runtime execution providers with fast CUDA options."""
    available = ort.get_available_providers()
    providers: list[Any] = []
    if "CUDAExecutionProvider" in available:
        providers.append(
            (
                "CUDAExecutionProvider",
                {
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "cudnn_conv_use_max_workspace": "1",
                    "do_copy_in_default_stream": "1",
                },
            )
        )
    providers.append("CPUExecutionProvider")
    return providers


def is_gpu_available() -> bool:
    """Return True if CUDAExecutionProvider is supported."""
    return "CUDAExecutionProvider" in ort.get_available_providers()


def is_buffalo_ready() -> bool:
    """Return True if InsightFace buffalo_l detection & recognition models exist."""
    if not BUFFALO_DIR.exists():
        return False
    return (BUFFALO_DIR / "det_10g.onnx").exists() and (BUFFALO_DIR / "w600k_r50.onnx").exists()


def is_inswapper_ready() -> bool:
    """Return True if inswapper_128.onnx exists and looks complete."""
    return INSWAPPER_PATH.exists() and INSWAPPER_PATH.stat().st_size >= MIN_INSWAPPER_BYTES


def is_gfpgan_ready() -> bool:
    """Return True if GFPGANv1.4.onnx exists and looks complete."""
    return GFPGAN_PATH.exists() and GFPGAN_PATH.stat().st_size >= MIN_GFPGAN_BYTES


def is_rmbg_ready() -> bool:
    """Return True if rmbg_1_4.onnx exists and looks complete."""
    return RMBG_PATH.exists() and RMBG_PATH.stat().st_size >= MIN_RMBG_BYTES


def get_model_status() -> dict[str, object]:
    """Return current status of local AI models and GPU acceleration."""
    return {
        "inswapper_ready": is_inswapper_ready(),
        "buffalo_ready": is_buffalo_ready(),
        "gfpgan_ready": is_gfpgan_ready(),
        "rmbg_ready": is_rmbg_ready(),
        "inswapper_size_mb": round(INSWAPPER_PATH.stat().st_size / (1024 * 1024), 1)
        if INSWAPPER_PATH.exists()
        else 0.0,
        "gpu_available": is_gpu_available(),
        "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if is_gpu_available()
        else ["CPUExecutionProvider"],
    }


def download_file_with_progress(
    urls: tuple[str, ...],
    destination: Path,
    min_bytes: int,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Stream-download a model file from fallback URLs to a destination path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None

    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "ReelsSwapStudio/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb and total > 0:
                            pct = min(99.0, (downloaded / total) * 100.0)
                            mb_done = downloaded / (1024 * 1024)
                            mb_tot = total / (1024 * 1024)
                            progress_cb(
                                pct,
                                f"Downloading {destination.name} ({mb_done:.0f}/{mb_tot:.0f} MB)",
                            )
            if tmp_path.stat().st_size < min_bytes:
                raise RuntimeError("Downloaded file is smaller than expected.")
            tmp_path.replace(destination)
            if progress_cb:
                progress_cb(100.0, f"{destination.name} ready")
            return destination
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to download {destination.name}: {last_error}")


def ensure_inswapper_model(
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Ensure inswapper_128.onnx is cached locally and return its path."""
    if is_inswapper_ready():
        return INSWAPPER_PATH
    return download_file_with_progress(
        INSWAPPER_URLS,
        INSWAPPER_PATH,
        MIN_INSWAPPER_BYTES,
        progress_cb,
    )


def ensure_gfpgan_model(
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Ensure GFPGANv1.4.onnx is cached locally and return its path."""
    if is_gfpgan_ready():
        return GFPGAN_PATH
    return download_file_with_progress(
        GFPGAN_URLS,
        GFPGAN_PATH,
        MIN_GFPGAN_BYTES,
        progress_cb,
    )


def ensure_rmbg_model(
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Ensure rmbg_1_4.onnx is cached locally and return its path."""
    if is_rmbg_ready():
        return RMBG_PATH
    return download_file_with_progress(
        RMBG_URLS,
        RMBG_PATH,
        MIN_RMBG_BYTES,
        progress_cb,
    )
