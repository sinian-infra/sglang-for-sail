"""PPU SM89+ (ZW-M890P) lossless BF16 decode CUDA kernels.

Provides four targeted, CUDAGraph-safe, bit-exact / BF16-lossless CUDA kernels
compiled once and cached on disk under ``~/.cache/sglang_ppu_decode_kernels``:

1. ``moe_gemv_bf16``: 2-row/warp float4 fused MoE GEMV1+SiLU and fused
   GEMV2+weighted-sum across TOPK=8 (eliminates intermediate buffer & sum_topk
   for ``1 <= M <= 2``).
2. ``gemma_fused_add_rmsnorm_2048``: 1-block 256-thread float4 Gemma
   FusedAddRMSNorm for ``H == 2048``.
3. ``rmsnorm_gated_128``: 1-warp zero-syncthreads gated RMSNorm (``D == 128``,
   ``norm_before_gate=True``, swish/SiLU).
4. ``fused_cast_fp8_store_kv``: Single-kernel BF16 -> FP8 E4M3FN saturating
   conversion and paged KV cache store (replaces separate K/V cast + store).
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Optional

import torch

from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)

_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

// ---------------------------------------------------------------------------
// 1. Fused MoE BF16 GEMV1+SiLU and GEMV2+WeightedSum (2 rows/warp, float4)
// ---------------------------------------------------------------------------
template <int WARPS_PER_BLOCK>
__global__ void ppu_moe_gemv1_silu_2r_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W13,
    const int* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ Out,
    int I, int H, int TOPK
) {
    int warp_id = threadIdx.y;
    int lane = threadIdx.x;
    int n0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2;
    int ek = blockIdx.y;
    if (n0 >= I) return;

    int m = ek / TOPK;
    int eid = topk_ids[ek];
    if (eid < 0) {
        if (lane == 0) {
            Out[(int64_t)ek * I + n0] = __float2bfloat16(0.0f);
            Out[(int64_t)ek * I + n0 + 1] = __float2bfloat16(0.0f);
        }
        return;
    }

    int k_vec = H >> 3;
    const float4* x_row = reinterpret_cast<const float4*>(X + (int64_t)m * H);
    const float4* wg0 = reinterpret_cast<const float4*>(W13 + ((int64_t)eid * 2 * I + n0) * H);
    const float4* wg1 = reinterpret_cast<const float4*>(W13 + ((int64_t)eid * 2 * I + n0 + 1) * H);
    const float4* wu0 = reinterpret_cast<const float4*>(W13 + ((int64_t)eid * 2 * I + I + n0) * H);
    const float4* wu1 = reinterpret_cast<const float4*>(W13 + ((int64_t)eid * 2 * I + I + n0 + 1) * H);

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    #pragma unroll 4
    for (int kv = lane; kv < k_vec; kv += 32) {
        float4 x4 = x_row[kv];
        float4 g0 = __ldcs(&wg0[kv]);
        float4 g1 = __ldcs(&wg1[kv]);
        float4 u0 = __ldcs(&wu0[kv]);
        float4 u1 = __ldcs(&wu1[kv]);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
        const __nv_bfloat162* g02 = reinterpret_cast<const __nv_bfloat162*>(&g0);
        const __nv_bfloat162* g12 = reinterpret_cast<const __nv_bfloat162*>(&g1);
        const __nv_bfloat162* u02 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* u12 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 f;
            f = __bfloat1622float2(g02[j]); ag0 = fmaf(f.x, xf.x, ag0); ag0 = fmaf(f.y, xf.y, ag0);
            f = __bfloat1622float2(g12[j]); ag1 = fmaf(f.x, xf.x, ag1); ag1 = fmaf(f.y, xf.y, ag1);
            f = __bfloat1622float2(u02[j]); au0 = fmaf(f.x, xf.x, au0); au0 = fmaf(f.y, xf.y, au0);
            f = __bfloat1622float2(u12[j]); au1 = fmaf(f.x, xf.x, au1); au1 = fmaf(f.y, xf.y, au1);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ag0 += __shfl_down_sync(0xffffffff, ag0, offset);
        ag1 += __shfl_down_sync(0xffffffff, ag1, offset);
        au0 += __shfl_down_sync(0xffffffff, au0, offset);
        au1 += __shfl_down_sync(0xffffffff, au1, offset);
    }
    if (lane == 0) {
        Out[(int64_t)ek * I + n0]     = __float2bfloat16((ag0 / (1.0f + __expf(-ag0))) * au0);
        Out[(int64_t)ek * I + n0 + 1] = __float2bfloat16((ag1 / (1.0f + __expf(-ag1))) * au1);
    }
}

template <int WARPS_PER_BLOCK, int TOPK>
__global__ void ppu_moe_gemv2_fused_2r_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const __nv_bfloat16* __restrict__ W2,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ Out,
    float scale,
    int I, int H
) {
    int warp_id = threadIdx.y;
    int lane = threadIdx.x;
    int n0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2;
    int m = blockIdx.y;
    if (n0 >= H) return;

    int k_vec = I >> 3;
    float tot0 = 0.0f, tot1 = 0.0f;
    #pragma unroll
    for (int tk = 0; tk < TOPK; ++tk) {
        int ek = m * TOPK + tk;
        int eid = topk_ids[ek];
        if (eid < 0) continue;
        float wt = topk_w[ek];
        const float4* x_row = reinterpret_cast<const float4*>(Mid + (int64_t)ek * I);
        const float4* w0 = reinterpret_cast<const float4*>(W2 + ((int64_t)eid * H + n0) * I);
        const float4* w1 = reinterpret_cast<const float4*>(W2 + ((int64_t)eid * H + n0 + 1) * I);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int kv = lane; kv < k_vec; kv += 32) {
            float4 x4 = x_row[kv];
            float4 r0 = __ldcs(&w0[kv]);
            float4 r1 = __ldcs(&w1[kv]);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
            const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2[j]);
                float2 f0 = __bfloat1622float2(r02[j]);
                float2 f1 = __bfloat1622float2(r12[j]);
                a0 = fmaf(f0.x, xf.x, a0); a0 = fmaf(f0.y, xf.y, a0);
                a1 = fmaf(f1.x, xf.x, a1); a1 = fmaf(f1.y, xf.y, a1);
            }
        }
        tot0 += a0 * wt;
        tot1 += a1 * wt;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        tot0 += __shfl_down_sync(0xffffffff, tot0, offset);
        tot1 += __shfl_down_sync(0xffffffff, tot1, offset);
    }
    if (lane == 0) {
        Out[(int64_t)m * H + n0]     = __float2bfloat16(tot0 * scale);
        Out[(int64_t)m * H + n0 + 1] = __float2bfloat16(tot1 * scale);
    }
}

// ---------------------------------------------------------------------------
// 2. Gemma FusedAddRMSNorm for H == 2048 (1 block x 256 threads, float4)
// ---------------------------------------------------------------------------
__global__ void ppu_gemma_fused_add_rmsnorm_2048_kernel(
    __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    float eps,
    int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float4* h4p = reinterpret_cast<float4*>(hidden + (int64_t)m * 2048);
    float4* r4p = reinterpret_cast<float4*>(residual + (int64_t)m * 2048);
    const float4* w4p = reinterpret_cast<const float4*>(weight);

    float4 h4 = h4p[tid];
    float4 r4 = r4p[tid];
    float4 w4 = w4p[tid];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&h4);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r4);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);

    float sum_vals[8];
    float sq = 0.0f;
    float4 new_r4;
    __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&new_r4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 hf = __bfloat1622float2(h2[j]);
        float2 rf = __bfloat1622float2(r2[j]);
        float sx = hf.x + rf.x;
        float sy = hf.y + rf.y;
        sum_vals[2*j] = sx;
        sum_vals[2*j + 1] = sy;
        sq = fmaf(sx, sx, sq);
        sq = fmaf(sy, sy, sq);
        nr2[j] = __floats2bfloat162_rn(sx, sy);
    }
    r4p[tid] = new_r4;

    __shared__ float s_sq[8];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(0xffffffff, sq, o);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_sq[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (lane == 0) s_sq[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_sq[0];

    float4 out4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(w2[j]);
        float ox = sum_vals[2*j] * inv_rms * (1.0f + wf.x);
        float oy = sum_vals[2*j + 1] * inv_rms * (1.0f + wf.y);
        o2[j] = __floats2bfloat162_rn(ox, oy);
    }
    h4p[tid] = out4;
}

// ---------------------------------------------------------------------------
// 3. 1-Warp Zero-Sync Gated RMSNorm for D == 128 (norm_before_gate, swish)
// ---------------------------------------------------------------------------
__global__ void ppu_rmsnorm_gated_128_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Z,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Out,
    float eps,
    int N_rows
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N_rows) return;
    int lane = threadIdx.x;

    const float2* x2p = reinterpret_cast<const float2*>(X + (int64_t)row * 128);
    const float2* z2p = reinterpret_cast<const float2*>(Z + (int64_t)row * 128);
    const float2* w2p = reinterpret_cast<const float2*>(W);
    float2* o2p = reinterpret_cast<float2*>(Out + (int64_t)row * 128);

    float2 x_v = x2p[lane];
    float2 z_v = z2p[lane];
    float2 w_v = w2p[lane];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_v);
    const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&z_v);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w_v);

    float2 xf0 = __bfloat1622float2(xb[0]);
    float2 xf1 = __bfloat1622float2(xb[1]);
    float sq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
    float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float2 zf0 = __bfloat1622float2(zb[0]);
    float2 zf1 = __bfloat1622float2(zb[1]);
    float2 wf0 = __bfloat1622float2(wb[0]);
    float2 wf1 = __bfloat1622float2(wb[1]);

    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float2 out_v;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
    ob[0] = __floats2bfloat162_rn(xf0.x * inv_rms * wf0.x * silu(zf0.x),
                                  xf0.y * inv_rms * wf0.y * silu(zf0.y));
    ob[1] = __floats2bfloat162_rn(xf1.x * inv_rms * wf1.x * silu(zf1.x),
                                  xf1.y * inv_rms * wf1.y * silu(zf1.y));
    o2p[lane] = out_v;
}

// ---------------------------------------------------------------------------
// 4. Fused BF16 -> FP8 E4M3FN (SATFINITE) Cast + Paged KV Cache Store
//    Supports arbitrary outer token/head strides on K and V (last dim contiguous).
// ---------------------------------------------------------------------------
__global__ void ppu_fused_cast_fp8_store_kv_kernel(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    uint8_t* __restrict__ k_dst,
    uint8_t* __restrict__ v_dst,
    const int64_t* __restrict__ loc,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t dst_s0, int64_t dst_s1,
    int H_kv, int D, int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int64_t slot = loc[m];
    if (slot < 0) return;

    int tid = threadIdx.x;
    int total_pairs = H_kv * (D >> 1);
    int d_pairs = D >> 1;

    for (int idx = tid; idx < total_pairs; idx += blockDim.x) {
        int h = idx / d_pairs;
        int dp = idx - h * d_pairs;
        int d = dp << 1;

        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(k_src + m * k_s0 + h * k_s1 + d);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(v_src + m * v_s0 + h * v_s1 + d);
        float2 kf = __bfloat1622float2(*kp);
        float2 vf = __bfloat1622float2(*vp);
        __nv_fp8x2_storage_t k8 = __nv_cvt_float2_to_fp8x2(kf, __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t v8 = __nv_cvt_float2_to_fp8x2(vf, __NV_SATFINITE, __NV_E4M3);

        *reinterpret_cast<uint16_t*>(k_dst + slot * dst_s0 + h * dst_s1 + d) = k8;
        *reinterpret_cast<uint16_t*>(v_dst + slot * dst_s0 + h * dst_s1 + d) = v8;
    }
}

void moe_gemv_bf16_cuda(
    torch::Tensor X, torch::Tensor W13, torch::Tensor W2,
    torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor Mid, torch::Tensor Out, double scale
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int M = X.size(0), H = X.size(1), I = W2.size(2), TOPK = topk_ids.size(1);
    ppu_moe_gemv1_silu_2r_kernel<4><<<dim3(I / 8, M * TOPK), dim3(32, 4), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(W13.data_ptr()),
        topk_ids.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(Mid.data_ptr()),
        I, H, TOPK
    );
    if (TOPK == 8) {
        ppu_moe_gemv2_fused_2r_kernel<4, 8><<<dim3(H / 8, M), dim3(32, 4), 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Mid.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(W2.data_ptr()),
            topk_ids.data_ptr<int>(),
            topk_w.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
            static_cast<float>(scale), I, H
        );
    } else if (TOPK == 4) {
        ppu_moe_gemv2_fused_2r_kernel<4, 4><<<dim3(H / 8, M), dim3(32, 4), 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Mid.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(W2.data_ptr()),
            topk_ids.data_ptr<int>(),
            topk_w.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
            static_cast<float>(scale), I, H
        );
    }
}

void gemma_fused_add_rmsnorm_2048_cuda(
    torch::Tensor hidden, torch::Tensor residual, torch::Tensor weight, double eps
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int M = hidden.numel() / 2048;
    if (M <= 0) return;
    ppu_gemma_fused_add_rmsnorm_2048_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hidden.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        static_cast<float>(eps), M
    );
}

void rmsnorm_gated_128_cuda(
    torch::Tensor x, torch::Tensor z, torch::Tensor w, torch::Tensor out, double eps
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int N = x.numel() / 128;
    if (N <= 0) return;
    int rpb = (N <= 32) ? 1 : 4;
    int blocks = (N + rpb - 1) / rpb;
    ppu_rmsnorm_gated_128_bf16_kernel<<<blocks, dim3(32, rpb), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<float>(eps), N
    );
}

void fused_cast_fp8_store_kv_cuda(
    torch::Tensor k, torch::Tensor v, torch::Tensor k_buf, torch::Tensor v_buf, torch::Tensor loc
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int M = k.size(0);
    if (M <= 0) return;
    int H_kv = k.size(1);
    int D = k.size(2);
    int total_pairs = H_kv * (D >> 1);
    int threads = (total_pairs < 256) ? ((total_pairs + 31) & ~31) : 256;
    if (threads < 32) threads = 32;
    ppu_fused_cast_fp8_store_kv_kernel<<<M, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        reinterpret_cast<uint8_t*>(k_buf.data_ptr()),
        reinterpret_cast<uint8_t*>(v_buf.data_ptr()),
        loc.data_ptr<int64_t>(),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        k_buf.stride(0), k_buf.stride(1),
        H_kv, D, M
    );
}
"""

_CPP_SRC = """
void moe_gemv_bf16_cuda(torch::Tensor X, torch::Tensor W13, torch::Tensor W2, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor Mid, torch::Tensor Out, double scale);
void gemma_fused_add_rmsnorm_2048_cuda(torch::Tensor hidden, torch::Tensor residual, torch::Tensor weight, double eps);
void rmsnorm_gated_128_cuda(torch::Tensor x, torch::Tensor z, torch::Tensor w, torch::Tensor out, double eps);
void fused_cast_fp8_store_kv_cuda(torch::Tensor k, torch::Tensor v, torch::Tensor k_buf, torch::Tensor v_buf, torch::Tensor loc);
"""

_MOD = None
_LOAD_FAILED = False
_IS_PPU_SM89: Optional[bool] = None


def is_ppu_sm89() -> bool:
    global _IS_PPU_SM89
    if _IS_PPU_SM89 is None:
        try:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            sm = props.major * 10 + props.minor
            _IS_PPU_SM89 = sm >= 89 and props.multi_processor_count == 39
        except Exception:
            _IS_PPU_SM89 = False
    return _IS_PPU_SM89


def _get_mod():
    global _MOD, _LOAD_FAILED
    if _MOD is not None:
        return _MOD
    if _LOAD_FAILED or not is_ppu_sm89():
        return None
    if os.environ.get("SGLANG_DISABLE_PPU_DECODE_KERNELS", "0") == "1":
        _LOAD_FAILED = True
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        src_hash = hashlib.sha256((_CUDA_SRC + _CPP_SRC).encode()).hexdigest()[:12]
        cache_dir = os.path.expanduser(
            f"~/.cache/sglang_ppu_decode_kernels_{src_hash}"
        )
        os.makedirs(cache_dir, exist_ok=True)
        _MOD = load_inline(
            name=f"sglang_ppu_decode_kernels_{src_hash}",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=[
                "moe_gemv_bf16_cuda",
                "gemma_fused_add_rmsnorm_2048_cuda",
                "rmsnorm_gated_128_cuda",
                "fused_cast_fp8_store_kv_cuda",
            ],
            build_directory=cache_dir,
            verbose=False,
        )
        return _MOD
    except Exception as exc:
        logger.warning("Failed to load PPU decode CUDA kernels: %s", exc)
        _LOAD_FAILED = True
        return None


def ppu_moe_gemv_bf16(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    out: torch.Tensor,
    scale: float,
) -> bool:
    mod = _get_mod()
    if mod is None:
        return False
    m, h = x.shape
    i_dim = w2.shape[2]
    topk = topk_ids.shape[1]
    if (
        topk not in (4, 8)
        or h % 8 != 0
        or i_dim % 8 != 0
        or topk_ids.dtype != torch.int32
        or topk_w.dtype != torch.float32
    ):
        return False
    mid = torch.empty((m * topk, i_dim), device=x.device, dtype=torch.bfloat16)
    mod.moe_gemv_bf16_cuda(x, w13, w2, topk_ids, topk_w, mid, out, float(scale))
    return True


def try_ppu_gemma_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> bool:
    if (
        x.shape[-1] != 2048
        or x.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not (x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous())
    ):
        return False
    mod = _get_mod()
    if mod is None:
        return False
    mod.gemma_fused_add_rmsnorm_2048_cuda(x, residual, weight, float(eps))
    return True


def try_ppu_rmsnorm_gated_128(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Optional[torch.Tensor]:
    if (
        z is None
        or x.shape[-1] != 128
        or z.shape != x.shape
        or x.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.shape != (128,)
        or not (x.is_contiguous() and z.is_contiguous() and weight.is_contiguous())
    ):
        return None
    mod = _get_mod()
    if mod is None:
        return None
    out = torch.empty_like(x)
    mod.rmsnorm_gated_128_cuda(x, z, weight, out, float(eps))
    return out


def try_ppu_fused_cast_fp8_store_kv(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    loc: torch.Tensor,
) -> bool:
    if (
        cache_k.dim() != 3
        or cache_v.dim() != 3
        or k_buf.dim() != 3
        or v_buf.dim() != 3
        or cache_k.dtype != torch.bfloat16
        or cache_v.dtype != torch.bfloat16
        or loc.dtype != torch.int64
        or cache_k.shape != cache_v.shape
        or cache_k.shape[2] % 2 != 0
        or cache_k.stride(2) != 1
        or cache_v.stride(2) != 1
        or k_buf.stride(2) != 1
        or v_buf.stride(2) != 1
        or not loc.is_contiguous()
        or k_buf.element_size() != 1
        or v_buf.element_size() != 1
    ):
        return False
    mod = _get_mod()
    if mod is None:
        return False
    mod.fused_cast_fp8_store_kv_cuda(cache_k, cache_v, k_buf, v_buf, loc)
    return True
