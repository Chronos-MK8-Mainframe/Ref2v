"""Convert minimax_h3_video_vae_fp16.safetensors to minimax_h3_video_vae_int8_convrot.safetensors on GPU via CUDA NVRTC."""

from __future__ import annotations

import ctypes
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

TARGET_RE = re.compile(
    r"^decoder\.transformer_blocks\.(\d+)\.(attn\.to_qkv|attn\.to_out|ff\.w1|ff\.w2)\.weight$"
)

CUDA_KERNEL_SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef signed char i8;

__device__ __forceinline__ float f16_to_f32(u16 h) {
  float out;
  asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
  return out;
}

__device__ __forceinline__ i8 round_clamp_s8(float x) {
  int q;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(x));
  if (q > 127) q = 127;
  if (q < -127) q = -127;
  return static_cast<i8>(q);
}

__device__ __forceinline__ void rotate_group16(float (&v)[16], float* sm, int t, u32 half_mask) {
  #pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncwarp(half_mask);
  #pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncwarp(half_mask);
  #pragma unroll
  for (int d2 = 0; d2 < 4; ++d2) {
    const float a0 = v[d2], a1 = v[d2 + 4], a2 = v[d2 + 8], a3 = v[d2 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d2] = s - 2.f * a3;
    v[d2 + 4] = s - 2.f * a2;
    v[d2 + 8] = s - 2.f * a1;
    v[d2 + 12] = s - 2.f * a0;
  }
  #pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a2) + (a1 + a3);
    v[q] = s - 2.f * a3;
    v[q + 1] = s - 2.f * a2;
    v[q + 2] = s - 2.f * a1;
    v[q + 3] = s - 2.f * a0;
  }
  #pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncwarp(half_mask);
  #pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncwarp(half_mask);
  #pragma unroll
  for (int d0 = 0; d0 < 4; ++d0) {
    const float a0 = v[d0], a1 = v[d0 + 4], a2 = v[d0 + 8], a3 = v[d0 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d0] = s - 2.f * a3;
    v[d0 + 4] = s - 2.f * a2;
    v[d0 + 8] = s - 2.f * a1;
    v[d0 + 12] = s - 2.f * a0;
  }
  #pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a1) + (a2 + a3);
    v[q] = (s - 2.f * a3) * 0.0625f;
    v[q + 1] = (s - 2.f * a2) * 0.0625f;
    v[q + 2] = (s - 2.f * a1) * 0.0625f;
    v[q + 3] = (s - 2.f * a0) * 0.0625f;
  }
}

extern "C" __global__ void __launch_bounds__(224, 2)
quantize_f16_convrot_rows(const u16* __restrict__ w_f16, i8* __restrict__ codes, float* __restrict__ scale, int cols) {
  constexpr int kWarps = 7;
  constexpr int kHw = 14;
  constexpr int kPasses = 3;
  constexpr int kStride = 16 * 17;
  __shared__ float warp_peak[kWarps];
  __shared__ float scratch[kHw * kStride];

  const int row = blockIdx.x;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const int n_groups = cols / 256;
  const int sub = lane >> 4;
  const int t = lane & 15;
  const int hw = warp * 2 + sub;
  const u32 half_mask = (sub == 0) ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * kStride;

  float v[kPasses][16];
  float peak = 0.f;

  #pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int g = hw + p * kHw;
    if (g >= n_groups) continue;
    const u16* src = w_f16 + static_cast<u64>(row) * cols + g * 256 + 16 * t;
    const uint4 r0 = *reinterpret_cast<const uint4*>(src);
    const uint4 r1 = *reinterpret_cast<const uint4*>(src + 8);
    const u16* h0 = reinterpret_cast<const u16*>(&r0);
    const u16* h1 = reinterpret_cast<const u16*>(&r1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[p][j] = f16_to_f32(h0[j]);
      v[p][j + 8] = f16_to_f32(h1[j]);
    }
    rotate_group16(v[p], sm, t, half_mask);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float av = v[p][j] < 0.f ? -v[p][j] : v[p][j];
      if (av > peak) peak = av;
    }
    asm volatile("" : "+f"(peak));
  }

  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, peak, offset);
    if (other > peak) peak = other;
  }
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
  for (int w = 0; w < kWarps; ++w) {
    if (warp_peak[w] > peak) peak = warp_peak[w];
  }

  const float top = peak > 1e-30f ? peak : 1e-30f;
  const float inv = 127.f / top;
  if (threadIdx.x == 0) scale[row] = top / 127.f;

  #pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int g = hw + p * kHw;
    if (g >= n_groups) continue;
    i8* dst = codes + static_cast<u64>(row) * cols + g * 256 + 16 * t;
    uint4 out_pack;
    i8* out_bytes = reinterpret_cast<i8*>(&out_pack);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      out_bytes[j] = round_clamp_s8(v[p][j] * inv);
    }
    *reinterpret_cast<uint4*>(dst) = out_pack;
  }
}
"""


def _find_dll(name: str, extra_dirs: list[Path]) -> ctypes.CDLL:
    for d in extra_dirs:
        p = d / name
        if p.exists():
            return ctypes.CDLL(str(p))
    return ctypes.CDLL(name)


class CudaConvRotQuantizer:
    def __init__(self, cc_major: int = 8, cc_minor: int = 9) -> None:
        cuda_bin = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64")
        if not cuda_bin.exists():
            cuda_bin = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin")
        self.nvrtc = _find_dll("nvrtc64_130_0.dll", [cuda_bin])
        self.cuda = _find_dll("nvcuda.dll", [])

        self.cuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.cuda.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        self.cuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self.cuda.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self.cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ]

        self._check_cu(self.cuda.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._check_cu(self.cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        if hasattr(self.cuda, "cuCtxCreate_v2"):
            self._check_cu(self.cuda.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev), "cuCtxCreate_v2")
        else:
            self._check_cu(self.cuda.cuCtxCreate(ctypes.byref(self.ctx), 0, dev), "cuCtxCreate")

        ptx = self._compile_ptx(f"--gpu-architecture=compute_{cc_major}{cc_minor}")
        self.mod = ctypes.c_void_p()
        self._check_cu(self.cuda.cuModuleLoadData(ctypes.byref(self.mod), ptx), "cuModuleLoadData")
        self.fn = ctypes.c_void_p()
        self._check_cu(
            self.cuda.cuModuleGetFunction(ctypes.byref(self.fn), self.mod, b"quantize_f16_convrot_rows"),
            "cuModuleGetFunction",
        )

        # Max Video VAE weight matrix: [16384, 2048] FP16 = 64 MiB
        max_elems = 16384 * 2048
        self.d_in = ctypes.c_uint64()
        self.d_codes = ctypes.c_uint64()
        self.d_scale = ctypes.c_uint64()
        self._check_cu(self.cuda.cuMemAlloc_v2(ctypes.byref(self.d_in), max_elems * 2), "cuMemAlloc d_in")
        self._check_cu(self.cuda.cuMemAlloc_v2(ctypes.byref(self.d_codes), max_elems), "cuMemAlloc d_codes")
        self._check_cu(self.cuda.cuMemAlloc_v2(ctypes.byref(self.d_scale), 16384 * 4), "cuMemAlloc d_scale")

    @staticmethod
    def _check_cu(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA driver error {rc} in {what}")

    def _compile_ptx(self, arch_opt: str) -> bytes:
        prog = ctypes.c_void_p()
        rc = self.nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), CUDA_KERNEL_SRC.encode("utf-8"), b"quantize_vae.cu", 0, None, None
        )
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
        opts = (ctypes.c_char_p * 2)(arch_opt.encode("utf-8"), b"--std=c++17")
        rc = self.nvrtc.nvrtcCompileProgram(prog, 2, opts)
        log_sz = ctypes.c_size_t()
        self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        if log_sz.value > 1:
            log_buf = ctypes.create_string_buffer(log_sz.value)
            self.nvrtc.nvrtcGetProgramLog(prog, log_buf)
            if rc != 0:
                raise RuntimeError(f"NVRTC compile failed ({rc}):\n{log_buf.value.decode()}")
        elif rc != 0:
            raise RuntimeError(f"NVRTC compile failed: {rc}")
        ptx_sz = ctypes.c_size_t()
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        self.nvrtc.nvrtcGetPTX(prog, ptx_buf)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        return ptx_buf.raw

    def quantize_matrix(self, f16_bytes: bytes, rows: int, cols: int) -> tuple[bytes, bytes]:
        assert len(f16_bytes) == rows * cols * 2
        assert cols % 256 == 0 and cols <= 42 * 256
        in_buf = (ctypes.c_ubyte * len(f16_bytes)).from_buffer_copy(f16_bytes)
        self._check_cu(self.cuda.cuMemcpyHtoD_v2(self.d_in, in_buf, len(f16_bytes)), "cuMemcpyHtoD")

        c_cols = ctypes.c_int(cols)
        params = (ctypes.c_void_p * 4)(
            ctypes.addressof(self.d_in),
            ctypes.addressof(self.d_codes),
            ctypes.addressof(self.d_scale),
            ctypes.addressof(c_cols),
        )
        self._check_cu(
            self.cuda.cuLaunchKernel(self.fn, rows, 1, 1, 224, 1, 1, 0, None, params, None),
            "cuLaunchKernel",
        )
        codes_buf = (ctypes.c_ubyte * (rows * cols))()
        scale_buf = (ctypes.c_ubyte * (rows * 4))()
        self._check_cu(self.cuda.cuMemcpyDtoH_v2(codes_buf, self.d_codes, rows * cols), "cuMemcpyDtoH codes")
        self._check_cu(self.cuda.cuMemcpyDtoH_v2(scale_buf, self.d_scale, rows * 4), "cuMemcpyDtoH scale")
        return bytes(codes_buf), bytes(scale_buf)

    def close(self) -> None:
        self.cuda.cuMemFree_v2(self.d_in)
        self.cuda.cuMemFree_v2(self.d_codes)
        self.cuda.cuMemFree_v2(self.d_scale)
        self.cuda.cuModuleUnload(self.mod)
        self.cuda.cuCtxDestroy_v2(self.ctx)


def convert_file(src_path: Path, dst_path: Path) -> None:
    t0 = time.time()
    with src_path.open("rb") as fp:
        hdr_len = struct.unpack("<Q", fp.read(8))[0]
        hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
        src_data_base = 8 + hdr_len

    new_hdr: dict = {}
    if "__metadata__" in hdr:
        new_hdr["__metadata__"] = dict(hdr["__metadata__"])

    write_plan: list[tuple[str, str, dict, tuple[int, int] | None]] = []
    cursor = 0
    quantized_count = 0

    for name, entry in hdr.items():
        if name == "__metadata__":
            continue
        m = TARGET_RE.match(name)
        if m and entry["dtype"] == "F16":
            rows, cols = entry["shape"]
            w_bytes = rows * cols
            s_bytes = rows * 4
            new_hdr[name] = {"dtype": "I8", "shape": [rows, cols], "data_offsets": [cursor, cursor + w_bytes]}
            write_plan.append(("quant_w", name, entry, (rows, cols)))
            cursor += w_bytes

            s_name = name[:-7] + ".weight_scale"
            new_hdr[s_name] = {"dtype": "F32", "shape": [rows], "data_offsets": [cursor, cursor + s_bytes]}
            write_plan.append(("quant_s", s_name, entry, (rows, cols)))
            cursor += s_bytes
            quantized_count += 1
        else:
            sz = entry["data_offsets"][1] - entry["data_offsets"][0]
            new_hdr[name] = {"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [cursor, cursor + sz]}
            write_plan.append(("copy", name, entry, None))
            cursor += sz

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    q = CudaConvRotQuantizer()
    tmp_dst = dst_path.with_suffix(".safetensors.part")
    pending_scale: bytes | None = None
    try:
        with src_path.open("rb") as fin, tmp_dst.open("wb") as fout:
            fout.write(struct.pack("<Q", len(hdr_bytes)))
            fout.write(hdr_bytes)
            for kind, name, entry, dims in write_plan:
                if kind == "copy":
                    off0, off1 = entry["data_offsets"]
                    fin.seek(src_data_base + off0)
                    rem = off1 - off0
                    while rem > 0:
                        chunk = fin.read(min(rem, 16 * 1024 * 1024))
                        fout.write(chunk)
                        rem -= len(chunk)
                elif kind == "quant_w":
                    off0, off1 = entry["data_offsets"]
                    fin.seek(src_data_base + off0)
                    raw = fin.read(off1 - off0)
                    rows, cols = dims  # type: ignore[misc]
                    codes, scales = q.quantize_matrix(raw, rows, cols)
                    fout.write(codes)
                    pending_scale = scales
                elif kind == "quant_s":
                    assert pending_scale is not None
                    fout.write(pending_scale)
                    pending_scale = None
        tmp_dst.replace(dst_path)
    finally:
        q.close()
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)

    dt = time.time() - t0
    sz_gb = dst_path.stat().st_size / (1024**3)
    print(f"Converted {quantized_count} layers -> {dst_path} ({sz_gb:.2f} GiB) in {dt:.2f} s")


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    src = base / "vae" / "minimax_h3_video_vae_fp16.safetensors"
    dst = base / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors"
    convert_file(src, dst)
