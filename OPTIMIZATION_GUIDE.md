# MiniMax-H3 Ref2VA Inference Setup & Optimization Guide

Configured for **NVIDIA GeForce RTX 4050 Laptop GPU** (`sm_89`, 6 GB VRAM, CUDA 13.4), **Intel i5-13450HX**, **16 GB System RAM**, and **KIOXIA NVMe SSD**.

## Architecture & Pipeline Optimizations (TE → DiT → VAE)

1. **Inference Engine (`tela v0.5.23 cu134`):**
   - Installed at `%LOCALAPPDATA%\tela\bin\tela.exe` with CUDA 13.4 L2 cache hints enabled and zero Python overhead.
   - `TELA_MODELS` points to `C:\Users\rupa9\OneDrive\Documents\Ref2v`.
   - `TELA_CACHE` and `TELA_SPILL_DIR` point to `C:\Users\rupa9\.cache\tela` and `C:\Users\rupa9\.cache\tela\spill` on local NVMe (outside OneDrive).

2. **Text Encoder (`TE`):**
   - Uses `text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors` (`W4A8` INT4).
   - Disk prompt embedding cache (`$TELA_CACHE/prompts`) reduces repeat encodes from ~6.9 s cold to ~1.0 s warm.
   - `serve_ref2v.ps1` keeps Qwen3-VL KV prefix cache warm across API requests.

3. **Reference Encode & Token Pruning:**
   - Video VAE encoder uses `INT8` (`--quant vae-video-enc=int8`, default).
   - Guide videos default to `:0.23mp` and `--ref-tokens pcrg` prunes redundant reference video tokens training-free.
   - Use `make_refmod.ps1` to pre-encode recurring character sheets into `refmods/` for 0 ms reference encode.

4. **DiT Sampling (`minimax-h3-ref2va-int4.safetensors`):**
   - `--quant dit=w4a8` + native Ada Lovelace `--quant attn=fp8` (WHT256 INT8-QK + FP8-PV Tensor Cores, ~53–60 TOPS).
   - `--lora minimax_h3_turbo_v4_step600_ema.safetensors:1.0:branch` at 4 steps (`euler`, `shift=12/3`, `cfg=1.0`).
   - `--spark on --spark-topk 0.15 --spark-warmup 0.12` (block-sparse attention for long 243-frame single-pass sequences).
   - `--spectral on` (coarse-to-fine 2D DCT latent diffusion).
   - `--vram-budget 4800mb` (`TELA_VRAM_BUDGET=4800mb`): prevents Windows WDDM shared-VRAM paging over PCIe, cutting DiT time ~19% and VAE decode time ~49% vs uncapped `auto`.

5. **Video & Audio VAE Decode:**
   - `vae/minimax_h3_video_vae_fp16.safetensors` (`--quant vae-video-dec=fp16`) + `vae/minimax_h3_audio_vae_fp32.safetensors` (BigVGAN 32 kHz stereo).

## Measured Benchmarks (10.1 s · 243 frames · `1280x768` · 4 steps)

| Workload | TE + Ref Encode | DiT (4 steps) | Video + Audio VAE | Total Wall Time | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| **Ref-Image-to-Video + Audio** | `0.95 s` (warm) / `~6.9 s` (cold) | `223.53 s` | `137.05 s` | **`362.68 s` (`6 min 03 s`)** | `5.02 GiB` |
| **Full Ref2VA (Image + Guide Video + Audio)** | `11.13 s` | `254.86 s` | `136.88 s` | **`404.00 s` (`6 min 44 s`)** | `5.02 GiB` |

## Usage Examples

```powershell
# 1. Image + Text -> 10.1s 768p Video + Generated Stereo Audio (~6 min)
.\render_ref2v.ps1 -Prompt "@my_prompt.txt" -RefImages "hero.png" -Audio generate -Out "outputs\hero_10s.mp4"

# 2. Character Swap (Sheet + Guide Video + Forced Guide Audio, ~6m 44s)
.\render_ref2v.ps1 -Prompt "@swap_prompt.txt" -RefImages "hero.png" -GuideVideo "drive.mp4" -Audio forced -Out "outputs\swap_10s.mp4"

# 3. Pre-encode a reusable RefMod
.\make_refmod.ps1 -Name hero -Refs @("hero.png:0.92mp")

# 4. Persistent HTTP server (OpenAI /v1/videos & /v1/images)
.\serve_ref2v.ps1
```

## Optional Future Upgrades (if faster internet / extra disk)

- **`minimax_h3_video_vae_int8_convrot.safetensors` (2.62 GiB):** Drops into `vae/` and removes the need for `--quant vae-video-dec=fp16`, cutting VAE decode memory/bandwidth in half (~50–70 s instead of ~137 s).
- **`anyflow2_h3_ref2va_33b_4step_bf16.safetensors` (2.59 GiB):** Native Apache-2.0 Ref2VA 4-step LoRA with 100% layer match (your current `minimax_h3_turbo_v4_step600_ema.safetensors` applies 208/310 adapters and skips unpruned `adaln_proj` layers).
