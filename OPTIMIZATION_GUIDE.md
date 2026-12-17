# MiniMax-H3 Ref2VA Inference Setup & Optimization Guide

Configured for **NVIDIA GeForce RTX 4050 Laptop GPU** (`sm_89`, 6 GB VRAM, CUDA 13.4), **Intel i5-13450HX**, **16 GB System RAM**, and **KIOXIA NVMe SSD**.

## Architecture & Pipeline Optimizations (TE -> DiT -> VAE)

1. **Inference Engine (`tela v0.5.23 cu134`):**
   - Installed at `%LOCALAPPDATA%\tela\bin\tela.exe` with CUDA 13.4 L2 cache hints enabled and zero Python overhead.
   - `TELA_MODELS` points to `C:\Users\rupa9\OneDrive\Documents\Ref2v`.
   - `TELA_CACHE` and `TELA_SPILL_DIR` point to `C:\Users\rupa9\.cache\tela` and `C:\Users\rupa9\.cache\tela\spill` on local NVMe (outside OneDrive).

2. **Text Encoder (`TE`):**
   - Uses `text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors` (`W4A8` INT4).
   - Disk prompt embedding cache (`$TELA_CACHE/prompts`) reduces repeat encodes from ~`6.9 s` cold to ~`1.0 s` warm.
   - `serve_ref2v.ps1` keeps Qwen3-VL KV prefix cache warm across API requests.

3. **Reference Encode & Token Pruning:**
   - Video VAE encoder uses `INT8` (`--quant vae-video-enc=int8`).
   - Guide videos default to `:0.23mp` and `--ref-tokens pcrg` prunes redundant reference video tokens training-free (~28.8% pruned, ~37.9% cached, ~33.3% kept on 243-frame guide workload).
   - Use `make_refmod.ps1` to pre-encode recurring character sheets into `refmods/` for near-zero reference encode.

4. **DiT Sampling (`minimax-h3-ref2va-int4.safetensors`):**
   - **Turbo Preset (`ref2v-4050-fast.txt`):** `--quant dit=w4a4` (Ada `sm_89` INT4 `s4x4` Tensor Cores) + `--quant attn=fp8` (WHT256 INT8-QK + FP8-PV Tensor Cores).
   - **Quality Preset (`ref2v-4050-quality.txt`):** `--quant dit=w4a8` + `--quant attn=fp8` at 6 steps.
   - `--lora minimax_h3_turbo_v4_step600_ema.safetensors:1.0:branch` (`euler`, `shift=12/3`, `cfg=1.0`).
   - `--spark on --spark-topk 0.10 --spark-warmup 0.0` (block-sparse attention across all 4 steps for 243-frame sequences).
   - `--spectral fixed:0.50@0,0.60@1,0.75@2` (aggressive coarse-to-fine 2D DCT latent schedule across steps 0..2, full resolution on step 3).
   - `--vram-budget 4800mb` (`TELA_VRAM_BUDGET=4800mb`): prevents Windows WDDM shared-VRAM paging over PCIe.

5. **Video & Audio VAE Decode (Custom CUDA NVRTC ConvRot-256 Quantizer):**
   - [`tools/quantize_vae_convrot.py`](tools/quantize_vae_convrot.py) compiles a custom CUDA PTX kernel via `nvrtc64_130_0.dll` + `nvcuda.dll` (matching `tela`'s `rotate_group16` + per-row `int8` quantization) and converts `vae/minimax_h3_video_vae_fp16.safetensors` (`5.21 GB`) to `vae/minimax_h3_video_vae_int8_convrot.safetensors` (`2.60 GiB`) in **`9.75 s`** on GPU — saving a `2.62 GiB` download and cutting Video+Audio VAE decode by **3.65x**.
   - **Turbo Preset (`ref2v-4050-fast.txt`):** `--quant vae-video-dec=int4` (`ViT3DDecoder w4a4` Tensor Cores) -> **`37.53 s`** (243f `1280x768`, down from `137.05 s`).
   - **Quality Preset (`ref2v-4050-quality.txt`):** `--quant vae-video-dec=int8` -> **`47.63 s`** (243f `1280x768`).
   - Audio continues to use `vae/minimax_h3_audio_vae_fp32.safetensors` (BigVGAN 32 kHz stereo).

## Measured Benchmarks (10.1 s · 243 frames · `1280x768` · 4 steps · RTX 4050 6 GB)

| Configuration | Workload | TE + Ref Encode | DiT (4 steps) | Video + Audio VAE | Total Pipeline | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** (`dit=w4a8`, `vae=fp16`, `spark=0.20`, `spectral=on`) | Ref Image + Audio | `0.95 s` | `223.53 s` | `137.05 s` | **`362.68 s` (`6m 03s`)** | `5.02 GiB` |
| **Step 1** (`dit=w4a4`, `vae=fp16`, `spark=0.12@0.0`, `fixed:0.55/0.72/1.0`) | Ref Image + Audio | `0.82 s` | `153.20 s` | `137.29 s` | **`292.42 s` (`4m 52s`)** | `5.14 GiB` |
| **Step 2** (`dit=w4a4`, `vae=int8`, `spark=0.12@0.0`, `fixed:0.50/0.65/0.80`) | Ref Image + Audio | `0.97 s` | `131.77 s` | `47.63 s` | **`181.65 s` (`3m 02s`)** | `5.16 GiB` |
| **Turbo Final** (`dit=w4a4`, `vae=int4`, `spark=0.10@0.0`, `fixed:0.50/0.60/0.75`) | Ref Image + Audio | `0.93 s` | `114.14 s` | `37.53 s` | **`153.55 s` (`2m 33.5s`)** | `5.15 GiB` |
| **Baseline Full Ref2VA** (`dit=w4a8`, `vae=fp16`) | Ref Image + Guide + Audio | `11.13 s` | `254.86 s` | `136.88 s` | **`404.00 s` (`6m 44s`)** | `5.02 GiB` |
| **Turbo Full Ref2VA** (`dit=w4a4`, `vae=int4`, `fixed:0.50/0.60/0.75`, cold TE) | Ref Image + Guide + Audio | `12.04 s` | `157.78 s` | `36.77 s` | **`207.70 s` (`3m 27.7s`)** | `5.69 GiB` |

## Usage Examples

```powershell
# 1. Generate local ConvRot-256 Video VAE once from FP16 weights
python tools\quantize_vae_convrot.py

# 2. Image + Text -> 10.1s 768p Video + Generated Stereo Audio (~2m 34s)
.\render_ref2v.ps1 -Prompt "@my_prompt.txt" -RefImages "hero.png" -Audio generate -Out "outputs\hero_10s.mp4"

# 3. Character Swap (Sheet + Guide Video + Forced Guide Audio, ~3m 28s)
.\render_ref2v.ps1 -Prompt "@swap_prompt.txt" -RefImages "hero.png" -GuideVideo "drive.mp4" -Audio forced -Out "outputs\swap_10s.mp4"

# 4. Pre-encode a reusable RefMod
.\make_refmod.ps1 -Name hero -Refs @("hero.png:0.92mp")

# 5. Persistent HTTP server (OpenAI /v1/videos & /v1/images)
.\serve_ref2v.ps1
```
