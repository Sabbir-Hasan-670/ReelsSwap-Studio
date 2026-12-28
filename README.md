# ReelsSwap Studio

Local AI face-swap, HD face restoration, and full-body character scene compositor for **Facebook Reels**, **Instagram Reels/Feed**, and **YouTube (16:9)** running locally on NVIDIA CUDA GPUs (with CPU fallback).

## Features

- **1 or 2 Face Swaps Simultaneously:** Upload Face A (and optional Face B), scan characters in the clip using parallel FFmpeg keyframe sampling, and assign each character to Face A, Face B, or Skip.
- **HD Face Restoration:** Optional `GFPGANv1.4` 512px neural restoration on CUDA GPU for sharp eyes, skin, and facial detail.
- **Add Extra Full-Body Character (Scene / Dance):** Upload any Male/Female character video or full-body photo—`RMBG-1.4` automatically removes the background (no green screen required), swaps the character's face, matches scene lighting, and composites them into your video.
- **Social Media Presets:** `9:16 Reels (1080×1920)`, `16:9 YouTube (1920×1080)`, `4:5 Feed (1080×1350)`, `1:1 Square`, and `Original`, with Blurred Background Fill or Center Zoom Crop and original audio preservation.
- **AI Transparency:** Optional subtle `"AI Face Swap"` label toggle.

## Setup (Windows + NVIDIA GPU)

1. Install [`uv`](https://docs.astral.sh/uv/) and create a Python 3.11 virtual environment:

   ```powershell
   uv venv .venv --python 3.11
   uv pip install --python .venv\Scripts\python.exe -r requirements.txt
   ```

2. Start the studio:

   ```powershell
   .\start.ps1
   ```

   Or manually:

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

3. Open **http://127.0.0.1:8000** in your browser. Required ONNX models (`buffalo_l`, `inswapper_128.onnx`, `GFPGANv1.4.onnx`, `rmbg_1_4.onnx`) are downloaded automatically into `models/` on first use.

## Responsible Use

- Enable Facebook/Instagram/YouTube's **"Made with AI" / "Altered media"** disclosure when posting realistic face-swapped edits.
- Respect copyright and consent; do not create misleading impersonation or non-consensual content.
