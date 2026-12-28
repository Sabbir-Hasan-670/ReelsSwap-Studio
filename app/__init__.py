"""ReelsSwap Studio package initialization and Windows CUDA DLL registration."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def register_cuda_dlls() -> None:
    """Register NVIDIA CUDA/cuDNN DLL folders from the active venv on Windows."""
    if sys.platform != "win32":
        return

    venv_nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not venv_nvidia.exists():
        return

    extra_paths: list[str] = []
    for bin_dir in venv_nvidia.glob("*/bin"):
        if bin_dir.is_dir():
            bin_str = str(bin_dir)
            extra_paths.append(bin_str)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(bin_str)
                except OSError:
                    pass

    if extra_paths:
        current_path = os.environ.get("PATH", "")
        missing = [p for p in extra_paths if p not in current_path]
        if missing:
            os.environ["PATH"] = os.pathsep.join(missing) + os.pathsep + current_path


register_cuda_dlls()
