# Ref2v Studio — MiniMax-H3 Optimized Inference & WebUI

Hardware-tuned **MiniMax-H3 Ref2VA** setup, presets, custom CUDA ConvRot-256 VAE quantizer, PowerShell CLI runners, and lightweight local WebUI powered by [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) (`v0.5.23+ cu134`).

Optimized for **6 GB VRAM laptops (RTX 4050 `sm_89` Ada Lovelace) + 16 GB System RAM + NVMe SSD**, delivering **10.1 s (`243` frames) `1280x768` video + stereo audio in `2 min 33.5 s` (`153.55 s`)** (Ref-Image-to-Video) and **`3 min 27.7 s` (`207.70 s`)** (Full Ref2VA with guide video), down from `6 min 03 s` / `6 min 44 s`.

## Features

- **Full TE -> DiT -> VAE Optimization (`presets/ref2v-4050-fast.txt`):**
  - `qwen3vl_32b_minimax_h3_int4` (`text=w4a8`) with disk prompt cache & optional warm `tela serve` KV prefix cache
  - `minimax-h3-ref2va-int4` (`dit=w4a4`, Ada `s4x4` Tensor Cores) + `attn=fp8` + host refiner offload
  - 4-step distilled LoRA (`:branch`) + `spark=on` (`--spark-topk 0.10 --spark-warmup 0.0`) + aggressive `--spectral fixed:0.50@0,0.60@1,0.75@2` + `--ref-tokens pcrg`
  - **Custom CUDA NVRTC ConvRot-256 Quantizer (`tools/quantize_vae_convrot.py`):** Converts local `minimax_h3_video_vae_fp16.safetensors` into `minimax_h3_video_vae_int8_convrot.safetensors` (`2.60 GiB`) in ~`9.75 s` on GPU, unlocking `vae-video-dec=int4` (`ViT3DDecoder w4a4`, **3.65x faster VAE decode**: `37.53 s` vs `137.05 s`)
  - `vram-budget=4800mb` to prevent Windows WDDM shared-VRAM paging over PCIe
  - Local NVMe `TELA_SPILL_DIR` & `TELA_CACHE`
- **WebUI (`webui.py` + `webui/index.html`):**
  - Auto-starts/manages `tela serve` on `127.0.0.1:8765`
  - 6-section Ref2VA prompt template button, image/guide-video/RefMod inputs, Turbo (4-step) & Quality (6-step) presets
  - Live progress bar, VRAM status & **Free VRAM** button, built-in `<video>` player, and auto-saved `outputs/` library
- **PowerShell CLI Wrappers:** `render_ref2v.ps1`, `make_refmod.ps1`, `serve_ref2v.ps1`, `start_webui.ps1`

## Setup

1. Install [`tela`](https://github.com/sfumato-ai/tela) (CUDA 13.4 build on Windows):
   ```powershell
   irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex
   ```
2. Install Flask for the WebUI:
   ```powershell
   pip install -r requirements.txt
   ```
3. Place your model weights into the local directories (ignored by git):
   - `diffusion_models/minimax-h3-ref2va-int4.safetensors`
   - `text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors`
   - `vae/minimax_h3_video_vae_fp16.safetensors`
   - `vae/minimax_h3_audio_vae_fp32.safetensors`
   - `loras/minimax_h3_turbo_v4_step600_ema.safetensors`
4. Generate the local ConvRot-256 Video VAE (`2.60 GiB`) using CUDA NVRTC (`nvrtc64_130_0.dll` + `nvcuda.dll`, no download needed):
   ```powershell
   python tools\quantize_vae_convrot.py
   ```

## Usage

### WebUI
```powershell
.\start_webui.ps1
```
Opens `http://127.0.0.1:7860` and connects to `tela serve` on `127.0.0.1:8765`.

### CLI
```powershell
# Image + Text -> 10.1s 768p Video + Audio (~2m 34s)
.\render_ref2v.ps1 -Prompt "@prompt.txt" -RefImages "sheet.png" -Audio generate -Out "outputs\clip.mp4"

# Character Swap (Image + Guide Video + Forced Audio, ~3m 28s)
.\render_ref2v.ps1 -Prompt "@swap_prompt.txt" -RefImages "sheet.png" -GuideVideo "guide.mp4" -Audio forced -Out "outputs\swap.mp4"
```

See [OPTIMIZATION_GUIDE.md](OPTIMIZATION_GUIDE.md) for benchmark numbers and kernel/preset details.
