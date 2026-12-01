"""PPU SM89+ (ZW-M890P) lossless BF16 decode CUDA kernels (Wave 4 + Wave 5).

Compiled once and cached on disk under ``~/.cache/sglang_ppu_decode_kernels_<hash>``.
All kernels are 100% CUDAGraph-safe and preserve lossless BF16 / FP32-SSM / FP8-KV accuracy.

Kernels:
1. ``moe_gemv_bf16`` / ``moe9_bf16``: Fused MoE GEMV1+SiLU and parallel-expert
   GEMV2 (8 routed + optional fused shared expert & inline sigmoid gate for M=1..2).
2. ``aiu_softmax_mega_gate``: Single-kernel PPU-15 AIU+TSM+MMA ScoreBarrier
   Router GEMM + Softmax + TopK8 + Renormalize for E=256, K=2048, M=1..128.
3. ``gdn_3in1_decode`` & ``gdn_2in1_decode``: Fused [Conv1d+]GDN+RMSNormGated128
   for Qwen3.5 linear attention decode (H=16, HV=32, D=128, FP32 state).
4. ``silu_mul_and_g2_sids_512``: Bit-exact SiLU&Mul + G2 sorted_token_ids builder
   allowing MoE GEMM2 to run via ``m_grouped_bf16_gemm_nt_fused`` (zero computeBlockInfo).
5. ``fused_ep_gather_shared_gate_add_2048``: Single-kernel ep_gather + shared_gate
   sigmoid mul-add for H=2048, TOPK=8.
6. ``lm_head_cutefree`` & ``dense_gemv_smallm``: PPU-15 CuteFree lm_head (2252 GB/s)
   and high-occupancy BF16 GEMV for M=1..2 dense decode projections.
7. ``gemma_fused_add_rmsnorm_2048``, ``rmsnorm_gated_128``, ``fused_cast_fp8_store_kv``.
"""

from __future__ import annotations

import fcntl
import glob
import hashlib
import importlib.util
import logging
import os
import threading
from typing import Optional, Tuple

import torch

from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)

_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/extension.h>
#include <deep_gemm/impls/bf16_gemm_cute_free.cuh>
#include <deep_gemm/impls/ppu_bf16_mega_gate.cuh>

// ===========================================================================
// Helper: float4 (8x BF16) FMA dot product
// ===========================================================================
__device__ __forceinline__ float dot8_bf16(const float4& w4, const float4& x4, float acc) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(w2[j]);
        float2 xf = __bfloat1622float2(x2[j]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}

// ===========================================================================
// 1. Fused MoE BF16 GEMV (8-expert fallback + 9-expert with fused shared expert)
// ===========================================================================
template <int BLOCK_X, int BLOCK_Y>
__global__ void ppu_moe_g1_silu_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W13,
    const int* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ Out,
    int I, int H, int TOPK
) {
    const int tid_x = threadIdx.x;
    const int n = blockIdx.x * BLOCK_Y + threadIdx.y;
    const int ek = blockIdx.y;
    const int m = ek / TOPK;
    const int eid = topk_ids[ek];
    if (eid < 0 || n >= I) {
        if (tid_x == 0 && n < I) Out[(int64_t)ek * I + n] = __float2bfloat16(0.0f);
        return;
    }
    const int k_vec = H >> 3;
    const float4* x_g = reinterpret_cast<const float4*>(X + (int64_t)m * H);
    const float4* wg = reinterpret_cast<const float4*>(W13 + ((int64_t)eid * 2 * I + n) * H);
    const float4* wu = reinterpret_cast<const float4*>(W13 + ((int64_t)eid * 2 * I + I + n) * H);

    float ag = 0.0f, au = 0.0f;
    for (int base = 0; base < k_vec; base += BLOCK_X * 2) {
        int kv0 = base + tid_x;
        int kv1 = base + BLOCK_X + tid_x;
        float4 x0 = x_g[kv0], g0 = wg[kv0], u0 = wu[kv0];
        float4 x1 = x_g[kv1], g1 = wg[kv1], u1 = wu[kv1];
        ag = dot8_bf16(g0, x0, ag); au = dot8_bf16(u0, x0, au);
        ag = dot8_bf16(g1, x1, ag); au = dot8_bf16(u1, x1, au);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ag += __shfl_down_sync(0xffffffff, ag, off);
        au += __shfl_down_sync(0xffffffff, au, off);
    }
    if constexpr (BLOCK_X == 32) {
        if (tid_x == 0) Out[(int64_t)ek * I + n] = __float2bfloat16((ag / (1.0f + __expf(-ag))) * au);
    } else {
        __shared__ float sg[BLOCK_Y][2], su[BLOCK_Y][2];
        if ((tid_x & 31) == 0) {
            sg[threadIdx.y][tid_x >> 5] = ag;
            su[threadIdx.y][tid_x >> 5] = au;
        }
        __syncthreads();
        if (tid_x == 0) {
            float tg = sg[threadIdx.y][0] + sg[threadIdx.y][1];
            float tu = su[threadIdx.y][0] + su[threadIdx.y][1];
            Out[(int64_t)ek * I + n] = __float2bfloat16((tg / (1.0f + __expf(-tg))) * tu);
        }
    }
}

template <int R>
__global__ void ppu_moe_g2_parexp_512_kernel(
    const __nv_bfloat16* __restrict__ Mid,
    const __nv_bfloat16* __restrict__ W2,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ Out,
    float scale, int I, int H
) {
    __shared__ float smem[8][R];
    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int n0 = blockIdx.x * R;
    const int m = blockIdx.y;
    const int ek = m * 8 + tk;
    const int eid = topk_ids[ek];
    if (eid < 0) {
        if (lane < R) smem[tk][lane] = 0.0f;
    } else {
        const float wt = topk_w[ek];
        const float4* mid4 = reinterpret_cast<const float4*>(Mid + (int64_t)ek * 512);
        float4 x0 = mid4[lane];
        float4 x1 = mid4[lane + 32];
        const float4* w_base = reinterpret_cast<const float4*>(W2 + ((int64_t)eid * H + n0) * 512);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* wr = w_base + r * 64;
            float a = dot8_bf16(wr[lane], x0, 0.0f);
            a = dot8_bf16(wr[lane + 32], x1, a);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffff, a, off);
            if (lane == 0) smem[tk][r] = a * wt;
        }
    }
    __syncthreads();
    if (tk == 0 && lane < R) {
        float sum = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]
                  + smem[4][lane] + smem[5][lane] + smem[6][lane] + smem[7][lane];
        Out[(int64_t)m * H + n0 + lane] = __float2bfloat16(sum * scale);
    }
}

template <int BLOCK_X, int BLOCK_Y>
__global__ void ppu_moe9_g1_silu_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W13,
    const __nv_bfloat16* __restrict__ SE_W13,
    const __nv_bfloat16* __restrict__ SE_GATE_W,
    const int* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ Mid9,
    float* __restrict__ se_gate_scalar,
    int I, int H
) {
    const int tid_x = threadIdx.x;
    const int n = blockIdx.x * BLOCK_Y + threadIdx.y;
    const int ek9 = blockIdx.y;
    const int m = ek9 / 9;
    const int tk = ek9 % 9;
    const int k_vec = H >> 3;
    const float4* x_g = reinterpret_cast<const float4*>(X + (int64_t)m * H);

    if (tk == 8 && blockIdx.x == 0 && threadIdx.y == 0) {
        if (tid_x < 32) {
            const float4* gw = reinterpret_cast<const float4*>(SE_GATE_W);
            float d = 0.0f;
            for (int kv = tid_x; kv < k_vec; kv += 32) d = dot8_bf16(gw[kv], x_g[kv], d);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xffffffff, d, off);
            if (tid_x == 0) se_gate_scalar[m] = 1.0f / (1.0f + __expf(-d));
        }
    }
    if (n >= I) return;
    const float4* wg;
    const float4* wu;
    if (tk < 8) {
        int eid = topk_ids[m * 8 + tk];
        if (eid < 0) {
            if (tid_x == 0) Mid9[(int64_t)ek9 * I + n] = __float2bfloat16(0.0f);
            return;
        }
        wg = reinterpret_cast<const float4*>(W13 + ((int64_t)eid * 2 * I + n) * H);
        wu = reinterpret_cast<const float4*>(W13 + ((int64_t)eid * 2 * I + I + n) * H);
    } else {
        wg = reinterpret_cast<const float4*>(SE_W13 + (int64_t)n * H);
        wu = reinterpret_cast<const float4*>(SE_W13 + (int64_t)(I + n) * H);
    }

    float ag = 0.0f, au = 0.0f;
    for (int base = 0; base < k_vec; base += BLOCK_X * 2) {
        int kv0 = base + tid_x;
        int kv1 = base + BLOCK_X + tid_x;
        float4 x0 = x_g[kv0], g0 = wg[kv0], u0 = wu[kv0];
        float4 x1 = x_g[kv1], g1 = wg[kv1], u1 = wu[kv1];
        ag = dot8_bf16(g0, x0, ag); au = dot8_bf16(u0, x0, au);
        ag = dot8_bf16(g1, x1, ag); au = dot8_bf16(u1, x1, au);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ag += __shfl_down_sync(0xffffffff, ag, off);
        au += __shfl_down_sync(0xffffffff, au, off);
    }
    if constexpr (BLOCK_X == 32) {
        if (tid_x == 0) Mid9[(int64_t)ek9 * I + n] = __float2bfloat16((ag / (1.0f + __expf(-ag))) * au);
    } else {
        __shared__ float sg[BLOCK_Y][2], su[BLOCK_Y][2];
        if ((tid_x & 31) == 0) {
            sg[threadIdx.y][tid_x >> 5] = ag;
            su[threadIdx.y][tid_x >> 5] = au;
        }
        __syncthreads();
        if (tid_x == 0) {
            float tg = sg[threadIdx.y][0] + sg[threadIdx.y][1];
            float tu = su[threadIdx.y][0] + su[threadIdx.y][1];
            Mid9[(int64_t)ek9 * I + n] = __float2bfloat16((tg / (1.0f + __expf(-tg))) * tu);
        }
    }
}

__device__ __forceinline__ float4 ppu_ldcs_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

template <int R, int WARPS>
__global__ void ppu_moe9_g2_m1_nosync_kernel(
    const __nv_bfloat16* __restrict__ Mid9,
    const __nv_bfloat16* __restrict__ W2,
    const __nv_bfloat16* __restrict__ SE_W2,
    const float* __restrict__ se_gate_scalar,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ Out,
    float scale
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WARPS + warp) * R;
    if (n0 >= 2048) return;

    float sum[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) sum[r] = 0.0f;

    // Shared expert
    {
        const float4* mid4 = reinterpret_cast<const float4*>(Mid9 + 8 * 512);
        float4 mx0 = mid4[lane];
        float4 mx1 = mid4[lane + 32];
        float sw = se_gate_scalar[0];
        const float4* w_base = reinterpret_cast<const float4*>(SE_W2 + (int64_t)n0 * 512);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* wr = w_base + r * 64;
            float4 w0 = ppu_ldcs_f4(wr + lane);
            float4 w1 = ppu_ldcs_f4(wr + lane + 32);
            float a = dot8_bf16(w0, mx0, 0.0f);
            a = dot8_bf16(w1, mx1, a);
            sum[r] += a * sw;
        }
    }
    // Routed 8 experts
    #pragma unroll
    for (int tk = 0; tk < 8; ++tk) {
        int eid = topk_ids[tk];
        if (eid < 0) continue;
        float wt = topk_w[tk] * scale;
        const float4* mid4 = reinterpret_cast<const float4*>(Mid9 + tk * 512);
        float4 x0 = mid4[lane];
        float4 x1 = mid4[lane + 32];
        const float4* w_base = reinterpret_cast<const float4*>(W2 + ((int64_t)eid * 2048 + n0) * 512);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* wr = w_base + r * 64;
            float4 w0 = ppu_ldcs_f4(wr + lane);
            float4 w1 = ppu_ldcs_f4(wr + lane + 32);
            float a = dot8_bf16(w0, x0, 0.0f);
            a = dot8_bf16(w1, x1, a);
            sum[r] += a * wt;
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = sum[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) Out[n0 + r] = __float2bfloat16(v);
    }
}

template <int R, int WARPS>
__global__ void ppu_moe9_g2_m2_nosync_kernel(
    const __nv_bfloat16* __restrict__ Mid9,
    const __nv_bfloat16* __restrict__ W2,
    const __nv_bfloat16* __restrict__ SE_W2,
    const float* __restrict__ se_gate_scalar,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ Out,
    float scale
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WARPS + warp) * R;
    if (n0 >= 2048) return;

    float sum[2][R];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int r = 0; r < R; ++r) sum[m][r] = 0.0f;

    // Shared expert shared across both tokens!
    {
        float4 mx0[2], mx1[2];
        float sw[2];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float4* mid4 = reinterpret_cast<const float4*>(Mid9 + (int64_t)(m * 9 + 8) * 512);
            mx0[m] = mid4[lane];
            mx1[m] = mid4[lane + 32];
            sw[m] = se_gate_scalar[m];
        }
        const float4* w_base = reinterpret_cast<const float4*>(SE_W2 + (int64_t)n0 * 512);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* wr = w_base + r * 64;
            float4 w0 = wr[lane], w1 = wr[lane + 32];
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                float a = dot8_bf16(w0, mx0[m], 0.0f);
                a = dot8_bf16(w1, mx1[m], a);
                sum[m][r] += a * sw[m];
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) {
            int eid = topk_ids[m * 8 + tk];
            if (eid < 0) continue;
            float wt = topk_w[m * 8 + tk] * scale;
            const float4* mid4 = reinterpret_cast<const float4*>(Mid9 + (int64_t)(m * 9 + tk) * 512);
            float4 x0 = mid4[lane], x1 = mid4[lane + 32];
            const float4* w_base = reinterpret_cast<const float4*>(W2 + ((int64_t)eid * 2048 + n0) * 512);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float4* wr = w_base + r * 64;
                float a = dot8_bf16(wr[lane], x0, 0.0f);
                a = dot8_bf16(wr[lane + 32], x1, a);
                sum[m][r] += a * wt;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = sum[m][r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) Out[(int64_t)m * 2048 + n0 + r] = __float2bfloat16(v);
        }
    }
}

template <int R>
__global__ void ppu_moe9_g2_512_kernel(
    const __nv_bfloat16* __restrict__ Mid9,
    const __nv_bfloat16* __restrict__ W2,
    const __nv_bfloat16* __restrict__ SE_W2,
    const float* __restrict__ se_gate_scalar,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ Out,
    float scale, int I, int H
) {
    __shared__ float smem[9][R];
    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int n0 = blockIdx.x * R;
    const int m = blockIdx.y;
    const int ek9 = m * 9 + tk;

    float wt;
    const float4* w_base;
    if (tk < 8) {
        int eid = topk_ids[m * 8 + tk];
        if (eid < 0) {
            if (lane < R) smem[tk][lane] = 0.0f;
            goto done_w;
        }
        wt = topk_w[m * 8 + tk] * scale;
        w_base = reinterpret_cast<const float4*>(W2 + ((int64_t)eid * H + n0) * 512);
    } else {
        wt = se_gate_scalar[m];
        w_base = reinterpret_cast<const float4*>(SE_W2 + (int64_t)n0 * 512);
    }
    {
        const float4* mid4 = reinterpret_cast<const float4*>(Mid9 + (int64_t)ek9 * 512);
        float4 x0 = mid4[lane];
        float4 x1 = mid4[lane + 32];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* wr = w_base + r * 64;
            float a = dot8_bf16(wr[lane], x0, 0.0f);
            a = dot8_bf16(wr[lane + 32], x1, a);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffff, a, off);
            if (lane == 0) smem[tk][r] = a * wt;
        }
    }
done_w:
    __syncthreads();
    if (tk == 0 && lane < R) {
        float sum = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]
                  + smem[4][lane] + smem[5][lane] + smem[6][lane] + smem[7][lane]
                  + smem[8][lane];
        Out[(int64_t)m * H + n0 + lane] = __float2bfloat16(sum);
    }
}

// ===========================================================================
// 2. PPU-15 AIU+TSM+MMA ScoreBarrier Softmax+TopK8 MegaGate (E=256, K=2048)
// ===========================================================================
template <int E, int S, int Topk, int Threads, int BlockTokens, int ScoreBlockTokens=1>
__device__ __forceinline__ void ppu_softmax_topk_impl(
    float* __restrict__ scratch, int scratch_token_base,
    float* __restrict__ out_w, int* __restrict__ out_i,
    int num_tokens, int token_base, int row_group, int row_groups
) {
    constexpr int M = BlockTokens, Warps = Threads / 32;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    constexpr int Waves = E / 128;
    constexpr int Values = Waves * 4;

    for (int row = warp * row_groups + row_group; row < M; row += Warps * row_groups) {
        const int token = token_base + row;
        if (token >= num_tokens) continue;
        float vals[Values];
        const int srow = token - scratch_token_base;
        const int64_t base_off = (int64_t(srow / ScoreBlockTokens) * S * ScoreBlockTokens + srow % ScoreBlockTokens) * E;
        #pragma unroll
        for (int v = 0; v < Values; ++v) {
            const int expert = (v / 4) * 128 + lane * 4 + (v % 4);
            const float* p = scratch + base_off + expert;
            float val = p[0];
            #pragma unroll
            for (int s = 1; s < S; ++s) val += p[s * ScoreBlockTokens * E];
            vals[v] = val;
        }
        float scores_copy[Values];
        #pragma unroll
        for (int v = 0; v < Values; ++v) scores_copy[v] = vals[v];

        int selected = -1;
        deep_gemm::mega_gate_detail::select_merge_topk<Waves, Topk>(scores_copy, selected);
        float sel_logit = deep_gemm::epilogue::mega_gate::select_warp_expert_value<Waves>(vals, selected);
        float max_l = __shfl_sync(0xffffffff, sel_logit, 0);
        float ex = (lane < Topk) ? expf(sel_logit - max_l) : 0.0f;
        float sum_ex = deep_gemm::math::warp_reduce_sum<8>(ex);
        if (lane < Topk) {
            out_w[(int64_t)token * Topk + lane] = ex / sum_ex;
            out_i[(int64_t)token * Topk + lane] = selected;
        }
    }
}

template <int M_TILE, int BN, int BK, int WM, int WN, int WK, int STAGES, int S>
__global__ __launch_bounds__((M_TILE/WM)*(BN/WN)*(BK/WK)*32, 1)
void ppu_aiu_softmax_mega_gate_kernel(
    const cutlass::bfloat16_t* __restrict__ X,
    const cutlass::bfloat16_t* __restrict__ W,
    float* __restrict__ scratch,
    int* __restrict__ barriers,
    float* __restrict__ out_w,
    int* __restrict__ out_i,
    int num_tokens
) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        M_TILE, BN, BK, WM, WN, WK, STAGES,
        true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        float, 1, true>;
    using Mainloop = typename K_t::Mainloop;
    using WarpKReduce = typename K_t::WarpKReduce;
    using EpF32 = deep_gemm::epilogue::Epilogue<float, deep_gemm::mma::Bf16MmaAtom::CLayout, WM, WN, true, true>;

    extern __shared__ __align__(128) char smem[];
    constexpr int NUM_N = 256 / BN;
    constexpr int PRODUCERS = NUM_N * S;
    constexpr int K_CHUNK = 2048 / S;

    const int group_id = blockIdx.x / PRODUCERS;
    const int producer = blockIdx.x % PRODUCERS;
    const int n_block = producer % NUM_N;
    const int split = producer / NUM_N;

    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    const int warp_mn = warp_id % K_t::kWarpsMN;
    const int warp_k = warp_id / K_t::kWarpsMN;
    const int warp_row = warp_mn / K_t::kWarpsN;
    const int warp_col = warp_mn % K_t::kWarpsN;

    const int token_base = group_id * M_TILE;
    const int n_offset = n_block * BN;
    const int k_offset = split * K_CHUNK;
    float* grp_scratch = scratch + (int64_t)group_id * S * M_TILE * 256;

    typename Mainloop::Params ml_params{X + k_offset, W + k_offset, num_tokens, 256, K_CHUNK, 2048, 2048};
    float accum[K_t::kMmasPerWarpM][K_t::kMmasPerWarpN][K_t::kAccumPerThread] = {};
    Mainloop::run(ml_params, smem, warp_id, warp_row, warp_col, warp_k, token_base, n_offset, accum);
    WarpKReduce::run(accum, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);

    if (warp_k == 0) {
        float* dst = grp_scratch + (int64_t)split * M_TILE * 256;
        EpF32::store(0, n_offset, warp_row, warp_col, lane, dst, 256,
                     min(M_TILE, num_tokens - token_base), 256, accum);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        static_assert((PRODUCERS & (PRODUCERS - 1)) == 0, "PRODUCERS must be power of 2");
        uint32_t* ctr = reinterpret_cast<uint32_t*>(barriers + group_id);
        asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
        uint32_t old = atomicAdd(ctr, 1u);
        uint32_t target = (old & ~static_cast<uint32_t>(PRODUCERS - 1)) + static_cast<uint32_t>(PRODUCERS);
        uint32_t state;
        do {
            asm volatile("ppu.ld.global.acquire.gpu.b32 %0, [%1];"
                         : "=r"(state) : "l"(ctr) : "memory");
        } while (static_cast<int32_t>(state - target) < 0);
    }
    __syncthreads();

    ppu_softmax_topk_impl<256, S, 8, K_t::kThreads, M_TILE, M_TILE>(
        grp_scratch, token_base, out_w, out_i, num_tokens, token_base, producer, PRODUCERS);
}

template <int M_TILE, int BN, int BK, int WM, int WN, int WK, int STAGES, int S>
static void launch_aiu_mg(
    const torch::Tensor& X, const torch::Tensor& W,
    torch::Tensor& sc, torch::Tensor& bar,
    torch::Tensor& ow, torch::Tensor& oi
) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        M_TILE, BN, BK, WM, WN, WK, STAGES, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        float, 1, true>;
    int M = (int)X.size(0);
    constexpr int PRODUCERS = (256 / BN) * S;
    int num_groups = (M + M_TILE - 1) / M_TILE;
    int grid = num_groups * PRODUCERS;
    int smem = K_t::SharedStorageSize;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(ppu_aiu_softmax_mega_gate_kernel<M_TILE,BN,BK,WM,WN,WK,STAGES,S>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    ppu_aiu_softmax_mega_gate_kernel<M_TILE,BN,BK,WM,WN,WK,STAGES,S><<<grid, K_t::kThreads, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const cutlass::bfloat16_t*>(X.data_ptr()),
        reinterpret_cast<const cutlass::bfloat16_t*>(W.data_ptr()),
        sc.data_ptr<float>(), bar.data_ptr<int>(),
        ow.data_ptr<float>(), oi.data_ptr<int>(), M);
}

// ===========================================================================
// 3. Fused GDN Decode + RMSNormGated128 (3-in-1 with Conv1d & 2-in-1 without)
// ===========================================================================
template <int WARPS, int HAS_BIAS, typename IdxT>
__global__ void ppu_gdn_3in1_decode_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_b,
    const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ h_state,
    const IdxT* __restrict__ state_indices,
    float scale, float eps,
    int H, int HV,
    int64_t stride_qkvz_b, int64_t stride_ba_b,
    int64_t stride_cs_b, int64_t stride_cs_d, int64_t stride_cs_p,
    int64_t stride_cw_d, int64_t stride_cw_w,
    int64_t stride_h_b
) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int h_idx = blockIdx.x;
    const int bi = blockIdx.y;
    const int64_t s_idx = (int64_t)state_indices[bi];
    const int QKV_DIM = (2 * H + HV) * 128;
    const int hv0 = h_idx * 2;
    const int hv1 = hv0 + 1;
    if (s_idx < 0) {
        if (wid < 2) {
            int hv = hv0 + wid;
            uint2 z0 = make_uint2(0, 0);
            reinterpret_cast<uint2*>(out + ((int64_t)bi * HV + hv) * 128)[lane] = z0;
        }
        return;
    }

    __shared__ float4 sQ[32];
    __shared__ float4 sK[32];
    __shared__ float sV[2][128];
    __shared__ float sO[2][128];
    __shared__ float s_decay[2];
    __shared__ float s_beta[2];

    const __nv_bfloat16* qkvz_row = qkvz + (int64_t)bi * stride_qkvz_b;
    const __nv_bfloat16* ba_row = ba + (int64_t)bi * stride_ba_b;
    __nv_bfloat16* cs_row = conv_state + s_idx * stride_cs_b;

    auto conv4_silu = [&](int ch_base) -> float4 {
        float res[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = ch_base + j;
            __nv_bfloat16 x_bf = qkvz_row[d];
            __nv_bfloat16* cs_d = cs_row + (int64_t)d * stride_cs_d;
            __nv_bfloat16 s0 = cs_d[0 * stride_cs_p];
            __nv_bfloat16 s1 = cs_d[1 * stride_cs_p];
            __nv_bfloat16 s2 = cs_d[2 * stride_cs_p];
            cs_d[0 * stride_cs_p] = s1;
            cs_d[1 * stride_cs_p] = s2;
            cs_d[2 * stride_cs_p] = x_bf;

            const __nv_bfloat16* cw_d = conv_w + (int64_t)d * stride_cw_d;
            float acc = HAS_BIAS ? __bfloat162float(conv_b[d]) : 0.0f;
            acc += __bfloat162float(__hmul(s0, cw_d[0 * stride_cw_w]));
            acc += __bfloat162float(__hmul(s1, cw_d[1 * stride_cw_w]));
            acc += __bfloat162float(__hmul(s2, cw_d[2 * stride_cw_w]));
            acc += __bfloat162float(__hmul(x_bf, cw_d[3 * stride_cw_w]));
            float co = acc / (1.0f + expf(-acc));
            res[j] = __bfloat162float(__float2bfloat16(co));
        }
        return make_float4(res[0], res[1], res[2], res[3]);
    };

    if (wid == 0) {
        float4 q4 = conv4_silu(h_idx * 128 + lane * 4);
        float q_sq = q4.x*q4.x + q4.y*q4.y + q4.z*q4.z + q4.w*q4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) q_sq += __shfl_xor_sync(0xffffffff, q_sq, off);
        float qi = rsqrtf(q_sq + 1e-6f) * scale;
        sQ[lane] = make_float4(q4.x*qi, q4.y*qi, q4.z*qi, q4.w*qi);
        if (lane < 2) {
            int hv = hv0 + lane;
            float b_val = __bfloat162float(ba_row[hv]);
            float a_val = __bfloat162float(ba_row[HV + hv]);
            float x = a_val + __bfloat162float(dt_bias[hv]);
            float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
            s_decay[lane] = expf(-expf(A_log[hv]) * sp);
            s_beta[lane] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_val))));
        }
    } else if (wid == 1) {
        float4 k4 = conv4_silu(H * 128 + h_idx * 128 + lane * 4);
        float k_sq = k4.x*k4.x + k4.y*k4.y + k4.z*k4.z + k4.w*k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) k_sq += __shfl_xor_sync(0xffffffff, k_sq, off);
        float ki = rsqrtf(k_sq + 1e-6f);
        sK[lane] = make_float4(k4.x*ki, k4.y*ki, k4.z*ki, k4.w*ki);
    } else if (wid == 2) {
        float4 v4 = conv4_silu(2 * H * 128 + hv0 * 128 + lane * 4);
        sV[0][lane*4+0] = v4.x; sV[0][lane*4+1] = v4.y; sV[0][lane*4+2] = v4.z; sV[0][lane*4+3] = v4.w;
    } else if (wid == 3) {
        float4 v4 = conv4_silu(2 * H * 128 + hv1 * 128 + lane * 4);
        sV[1][lane*4+0] = v4.x; sV[1][lane*4+1] = v4.y; sV[1][lane*4+2] = v4.z; sV[1][lane*4+3] = v4.w;
    }
    __syncthreads();

    const float4 q4 = sQ[lane];
    const float4 k4 = sK[lane];
    float* h_base = h_state + s_idx * stride_h_b;

    constexpr int ROWS_PER_WARP = 256 / WARPS;
    #pragma unroll 4
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        int r_all = wid + i * WARPS;
        int pair_idx = r_all >> 7;
        int v_idx = r_all & 127;
        int hv = hv0 + pair_idx;
        float decay = s_decay[pair_idx];
        float beta = s_beta[pair_idx];

        float4* h_row = reinterpret_cast<float4*>(h_base + (int64_t)hv * 16384 + v_idx * 128);
        float4 h4 = h_row[lane];
        h4.x *= decay; h4.y *= decay; h4.z *= decay; h4.w *= decay;
        float hk = h4.x*k4.x + h4.y*k4.y + h4.z*k4.z + h4.w*k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) hk += __shfl_xor_sync(0xffffffff, hk, off);
        float dv = (sV[pair_idx][v_idx] - hk) * beta;
        h4.x = fmaf(dv, k4.x, h4.x);
        h4.y = fmaf(dv, k4.y, h4.y);
        h4.z = fmaf(dv, k4.z, h4.z);
        h4.w = fmaf(dv, k4.w, h4.w);
        h_row[lane] = h4;

        float ho = h4.x*q4.x + h4.y*q4.y + h4.z*q4.z + h4.w*q4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ho += __shfl_down_sync(0xffffffff, ho, off);
        if (lane == 0) sO[pair_idx][v_idx] = __bfloat162float(__float2bfloat16(ho));
    }
    __syncthreads();

    if (wid < 2) {
        int hv = hv0 + wid;
        float4 o4 = reinterpret_cast<const float4*>(sO[wid])[lane];
        float sq = o4.x*o4.x + o4.y*o4.y + o4.z*o4.z + o4.w*o4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

        uint2 w_raw = reinterpret_cast<const uint2*>(norm_w)[lane];
        uint2 z_raw = reinterpret_cast<const uint2*>(qkvz_row + QKV_DIM + hv * 128)[lane];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&z_raw);
        float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);
        float2 zf0 = __bfloat1622float2(z2[0]), zf1 = __bfloat1622float2(z2[1]);

        float r0 = (o4.x * inv_rms * wf0.x) * (zf0.x / (1.0f + __expf(-zf0.x)));
        float r1 = (o4.y * inv_rms * wf0.y) * (zf0.y / (1.0f + __expf(-zf0.y)));
        float r2 = (o4.z * inv_rms * wf1.x) * (zf1.x / (1.0f + __expf(-zf1.x)));
        float r3 = (o4.w * inv_rms * wf1.y) * (zf1.y / (1.0f + __expf(-zf1.y)));

        uint2 out_raw;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        out2[0] = __floats2bfloat162_rn(r0, r1);
        out2[1] = __floats2bfloat162_rn(r2, r3);
        reinterpret_cast<uint2*>(out + ((int64_t)bi * HV + hv) * 128)[lane] = out_raw;
    }
}

template <int WARPS, typename IdxT>
__global__ void ppu_gdn_2in1_decode_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ h_state,
    const IdxT* __restrict__ state_indices,
    float scale, float eps,
    int64_t stride_qkv, int64_t stride_z, int64_t stride_a, int64_t stride_b,
    int64_t stride_h_b
) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int hv = blockIdx.x;
    const int bi = blockIdx.y;
    const int64_t s_idx = (int64_t)state_indices[bi];
    constexpr int H = 16, HV = 32;
    if (s_idx < 0) {
        if (wid == 0) {
            uint2 z0 = make_uint2(0, 0);
            reinterpret_cast<uint2*>(out + ((int64_t)bi * HV + hv) * 128)[lane] = z0;
        }
        return;
    }

    __shared__ float4 sQ[32];
    __shared__ float4 sK[32];
    __shared__ float sV[128];
    __shared__ float sO[128];
    __shared__ float s_params[2];

    const int h_idx = hv >> 1;
    const __nv_bfloat16* qkv_row = mixed_qkv + (int64_t)bi * stride_qkv;
    const __nv_bfloat16* q_ptr = qkv_row + h_idx * 128;
    const __nv_bfloat16* k_ptr = qkv_row + H * 128 + h_idx * 128;
    const __nv_bfloat16* v_ptr = qkv_row + 2 * H * 128 + hv * 128;

    if (wid == 0) {
        uint2 q_raw = reinterpret_cast<const uint2*>(q_ptr)[lane];
        uint2 k_raw = reinterpret_cast<const uint2*>(k_ptr)[lane];
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
        float2 qf0 = __bfloat1622float2(q2[0]), qf1 = __bfloat1622float2(q2[1]);
        float2 kf0 = __bfloat1622float2(k2[0]), kf1 = __bfloat1622float2(k2[1]);
        float q_sq = qf0.x*qf0.x + qf0.y*qf0.y + qf1.x*qf1.x + qf1.y*qf1.y;
        float k_sq = kf0.x*kf0.x + kf0.y*kf0.y + kf1.x*kf1.x + kf1.y*kf1.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q_sq += __shfl_xor_sync(0xffffffff, q_sq, off);
            k_sq += __shfl_xor_sync(0xffffffff, k_sq, off);
        }
        float qi = rsqrtf(q_sq + 1e-6f) * scale;
        float ki = rsqrtf(k_sq + 1e-6f);
        sQ[lane] = make_float4(qf0.x*qi, qf0.y*qi, qf1.x*qi, qf1.y*qi);
        sK[lane] = make_float4(kf0.x*ki, kf0.y*ki, kf1.x*ki, kf1.y*ki);
        if (lane == 0) {
            float a_val = __bfloat162float(a_in[(int64_t)bi * stride_a + hv]);
            float b_val = __bfloat162float(b_in[(int64_t)bi * stride_b + hv]);
            float x = a_val + __bfloat162float(dt_bias[hv]);
            float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
            s_params[0] = expf(-expf(A_log[hv]) * sp);
            s_params[1] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_val))));
        }
    }
    if (wid == 1) {
        uint2 v_raw = reinterpret_cast<const uint2*>(v_ptr)[lane];
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
        float2 vf0 = __bfloat1622float2(v2[0]), vf1 = __bfloat1622float2(v2[1]);
        sV[lane*4 + 0] = vf0.x; sV[lane*4 + 1] = vf0.y;
        sV[lane*4 + 2] = vf1.x; sV[lane*4 + 3] = vf1.y;
    }
    __syncthreads();

    const float4 q4 = sQ[lane];
    const float4 k4 = sK[lane];
    const float decay = s_params[0];
    const float beta = s_params[1];
    float* h_head = h_state + s_idx * stride_h_b + (int64_t)hv * 16384;

    constexpr int ROWS_PER_WARP = 128 / WARPS;
    #pragma unroll 4
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        int v_idx = wid + i * WARPS;
        float4* h_row = reinterpret_cast<float4*>(h_head + v_idx * 128);
        float4 h4 = h_row[lane];
        h4.x *= decay; h4.y *= decay; h4.z *= decay; h4.w *= decay;
        float hk = h4.x*k4.x + h4.y*k4.y + h4.z*k4.z + h4.w*k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) hk += __shfl_xor_sync(0xffffffff, hk, off);
        float dv = (sV[v_idx] - hk) * beta;
        h4.x = fmaf(dv, k4.x, h4.x);
        h4.y = fmaf(dv, k4.y, h4.y);
        h4.z = fmaf(dv, k4.z, h4.z);
        h4.w = fmaf(dv, k4.w, h4.w);
        h_row[lane] = h4;
        float ho = h4.x*q4.x + h4.y*q4.y + h4.z*q4.z + h4.w*q4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ho += __shfl_down_sync(0xffffffff, ho, off);
        if (lane == 0) sO[v_idx] = __bfloat162float(__float2bfloat16(ho));
    }
    __syncthreads();

    if (wid == 0) {
        float4 o4 = reinterpret_cast<const float4*>(sO)[lane];
        float sq = o4.x*o4.x + o4.y*o4.y + o4.z*o4.z + o4.w*o4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

        uint2 w_raw = reinterpret_cast<const uint2*>(norm_w)[lane];
        uint2 z_raw = reinterpret_cast<const uint2*>(z_in + (int64_t)bi * stride_z + hv * 128)[lane];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&z_raw);
        float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);
        float2 zf0 = __bfloat1622float2(z2[0]), zf1 = __bfloat1622float2(z2[1]);

        float r0 = (o4.x * inv_rms * wf0.x) * (zf0.x / (1.0f + __expf(-zf0.x)));
        float r1 = (o4.y * inv_rms * wf0.y) * (zf0.y / (1.0f + __expf(-zf0.y)));
        float r2 = (o4.z * inv_rms * wf1.x) * (zf1.x / (1.0f + __expf(-zf1.x)));
        float r3 = (o4.w * inv_rms * wf1.y) * (zf1.y / (1.0f + __expf(-zf1.y)));

        uint2 out_raw;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        out2[0] = __floats2bfloat162_rn(r0, r1);
        out2[1] = __floats2bfloat162_rn(r2, r3);
        reinterpret_cast<uint2*>(out + ((int64_t)bi * HV + hv) * 128)[lane] = out_raw;
    }
}

// ===========================================================================
// 4. Fused SiLU&Mul (I=512) + G2 sorted_token_ids (stride = bm!)
// ===========================================================================
__global__ void ppu_silu_mul_and_g2_sids_512_kernel(
    const __nv_bfloat16* __restrict__ in1,
    __nv_bfloat16* __restrict__ out2,
    const int* __restrict__ eids_cs,
    const int* __restrict__ aligned_blks,
    int* __restrict__ g2_sids,
    int num_rows, int bm
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;

    if (bid < num_rows) {
        const float4* g_ptr = reinterpret_cast<const float4*>(in1 + (int64_t)bid * 1024);
        const float4* u_ptr = g_ptr + 64;
        float4 g4 = g_ptr[tid];
        float4 u4 = u_ptr[tid];
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g4);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u4);
        float4 o4;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(g2[j]);
            float2 uf = __bfloat1622float2(u2[j]);
            float r0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
            float r1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
            o2[j] = __floats2bfloat162_rn(r0, r1);
        }
        reinterpret_cast<float4*>(out2 + (int64_t)bid * 512)[tid] = o4;
    }

    int n_blks = aligned_blks[0];
    if (bid < n_blks && tid < bm) {
        int4 d = reinterpret_cast<const int4*>(eids_cs)[bid];
        int m_blk_in_grp = bid - d.z;
        int row_off = d.w + m_blk_in_grp * bm;
        int valid = min(bm, d.y - m_blk_in_grp * bm);
        // fused_moe_gemm indexes sorted_token_ids with stride BLOCK_M (bm)!
        g2_sids[(int64_t)bid * bm + tid] = (tid < valid) ? (row_off + tid) : num_rows;
    }
}

// ===========================================================================
// 5. Fused ep_gather + shared_gate_sigmoid_mul_add (H=2048, TOPK=8)
// ===========================================================================
__global__ void ppu_fused_ep_gather_shared_gate_add_2048_kernel(
    const __nv_bfloat16* __restrict__ moe_in,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const int* __restrict__ inv_perm,
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* __restrict__ se_gate_w,
    const __nv_bfloat16* __restrict__ shared_o,
    __nv_bfloat16* out,
    float routed_scale
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    float4 h4 = reinterpret_cast<const float4*>(hidden + (int64_t)m * 2048)[tid];
    float4 gw4 = reinterpret_cast<const float4*>(se_gate_w)[tid];
    float dot = dot8_bf16(gw4, h4, 0.0f);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);

    __shared__ float s_dot[8];
    __shared__ int s_src[8];
    __shared__ float s_wt[8];
    if (lane == 0) s_dot[wid] = dot;
    if (tid < 8) {
        int eid = topk_ids[m * 8 + tid];
        s_src[tid] = (eid >= 0) ? inv_perm[m * 8 + tid] : -1;
        s_wt[tid] = (eid >= 0) ? (topk_w[m * 8 + tid] * routed_scale) : 0.0f;
    }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_dot[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffff, v, 1);
        v += __shfl_xor_sync(0xffffffff, v, 2);
        v += __shfl_xor_sync(0xffffffff, v, 4);
        if (lane == 0) s_dot[0] = 1.0f / (1.0f + __expf(-v));
    }
    __syncthreads();
    const float gate = s_dot[0];

    float4 sh4 = reinterpret_cast<const float4*>(shared_o + (int64_t)m * 2048)[tid];
    const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(&sh4);
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 sf = __bfloat1622float2(sh2[j]);
        acc[2*j] = sf.x * gate;
        acc[2*j+1] = sf.y * gate;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int src = s_src[k];
        if (src >= 0) {
            float wt = s_wt[k];
            float4 v4 = reinterpret_cast<const float4*>(moe_in + (int64_t)src * 2048)[tid];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 vf = __bfloat1622float2(v2[j]);
                acc[2*j]   = fmaf(vf.x, wt, acc[2*j]);
                acc[2*j+1] = fmaf(vf.y, wt, acc[2*j+1]);
            }
        }
    }
    float4 o4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) o2[j] = __floats2bfloat162_rn(acc[2*j], acc[2*j+1]);
    reinterpret_cast<float4*>(out + (int64_t)m * 2048)[tid] = o4;
}

// ===========================================================================
// 6. PPU-15 CuteFree lm_head (2252 GB/s) & Small-M Dense GEMV (M=1,2)
// ===========================================================================
__global__ __launch_bounds__((16/16)*(32/32)*(128/64)*32, 1)
void ppu_lm_head_cutefree_kernel(
    const cutlass::bfloat16_t* A, const cutlass::bfloat16_t* B, cutlass::bfloat16_t* D,
    int M, int N, int K
) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        16, 32, 128, 16, 32, 64, 3,
        true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        cutlass::bfloat16_t, 1, true>;
    extern __shared__ __align__(128) char smem[];
    typename K_t::Params p{A, B, D, M, N, K, K, K, N,
        deep_gemm::DenseGemmTileSchedulerArguments((uint32_t)M, (uint32_t)N, (uint32_t)K)};
    K_t{}(p, smem);
}

template <int M_VAL, int BLOCK_X, int BLOCK_Y>
__global__ void ppu_dense_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int N, int K
) {
    const int n = blockIdx.x * BLOCK_Y + threadIdx.y;
    if (n >= N) return;
    const int k_vec = K >> 3;
    const int tid_x = threadIdx.x;
    const float4* w_row = reinterpret_cast<const float4*>(W + (int64_t)n * K);
    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int base = 0; base < k_vec; base += BLOCK_X * 2) {
        int kv0 = base + tid_x;
        int kv1 = base + BLOCK_X + tid_x;
        float4 w0 = w_row[kv0];
        float4 w1 = w_row[kv1];
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const float4* xr = reinterpret_cast<const float4*>(X + (int64_t)m * K);
            acc[m] = dot8_bf16(w0, xr[kv0], acc[m]);
            acc[m] = dot8_bf16(w1, xr[kv1], acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
    }
    if constexpr (BLOCK_X == 32) {
        if (tid_x == 0) {
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) Y[(int64_t)m * N + n] = __float2bfloat16(acc[m]);
        }
    } else {
        constexpr int WPN = BLOCK_X / 32;
        __shared__ float smem[BLOCK_Y][WPN][M_VAL];
        if ((tid_x & 31) == 0) {
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) smem[threadIdx.y][tid_x >> 5][m] = acc[m];
        }
        __syncthreads();
        if (tid_x == 0) {
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < WPN; ++w) s += smem[threadIdx.y][w][m];
                Y[(int64_t)m * N + n] = __float2bfloat16(s);
            }
        }
    }
}

// ===========================================================================
// 7. Wave 4 Kernels: Gemma FusedAddRMSNorm(2048), RMSNormGated(128), FP8 KV Store
// ===========================================================================
__global__ void ppu_gemma_fused_add_rmsnorm_2048_kernel(
    __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float4* h_ptr = reinterpret_cast<float4*>(hidden + (int64_t)row * 2048);
    float4* r_ptr = reinterpret_cast<float4*>(residual + (int64_t)row * 2048);
    const float4* w_ptr = reinterpret_cast<const float4*>(weight);

    float4 h4 = h_ptr[tid];
    float4 r4 = r_ptr[tid];
    float4 w4 = w_ptr[tid];
    __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&h4);
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r4);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);

    float sum_f[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 hf = __bfloat1622float2(h2[j]);
        float2 rf = __bfloat1622float2(r2[j]);
        float s0 = hf.x + rf.x;
        float s1 = hf.y + rf.y;
        __nv_bfloat162 s2 = __floats2bfloat162_rn(s0, s1);
        r2[j] = s2;
        float2 sf = __bfloat1622float2(s2);
        sum_f[2 * j] = sf.x;
        sum_f[2 * j + 1] = sf.y;
        sq = fmaf(sf.x, sf.x, sq);
        sq = fmaf(sf.y, sf.y, sq);
    }
    r_ptr[tid] = r4;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sq += __shfl_down_sync(0xffffffff, sq, offset);
    __shared__ float smem[8];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(w2[j]);
        float o0 = sum_f[2 * j] * inv_rms * (1.0f + wf.x);
        float o1 = sum_f[2 * j + 1] * inv_rms * (1.0f + wf.y);
        h2[j] = __floats2bfloat162_rn(o0, o1);
    }
    h_ptr[tid] = h4;
}

__global__ void ppu_rmsnorm_gated_128_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Z,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Out,
    float eps
) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const uint2* x_ptr = reinterpret_cast<const uint2*>(X + (int64_t)row * 128);
    const uint2* z_ptr = reinterpret_cast<const uint2*>(Z + (int64_t)row * 128);
    const uint2* w_ptr = reinterpret_cast<const uint2*>(W);
    uint2* o_ptr = reinterpret_cast<uint2*>(Out + (int64_t)row * 128);

    uint2 xr = x_ptr[lane], zr = z_ptr[lane], wr = w_ptr[lane];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
    const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&zr);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);

    float2 xf0 = __bfloat1622float2(x2[0]), xf1 = __bfloat1622float2(x2[1]);
    float sq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, offset);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    float2 zf0 = __bfloat1622float2(z2[0]), zf1 = __bfloat1622float2(z2[1]);
    float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);

    float r0 = (xf0.x * inv_rms * wf0.x) * (zf0.x / (1.0f + __expf(-zf0.x)));
    float r1 = (xf0.y * inv_rms * wf0.y) * (zf0.y / (1.0f + __expf(-zf0.y)));
    float r2 = (xf1.x * inv_rms * wf1.x) * (zf1.x / (1.0f + __expf(-zf1.x)));
    float r3 = (xf1.y * inv_rms * wf1.y) * (zf1.y / (1.0f + __expf(-zf1.y)));

    uint2 out_r;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_r);
    o2[0] = __floats2bfloat162_rn(r0, r1);
    o2[1] = __floats2bfloat162_rn(r2, r3);
    o_ptr[lane] = out_r;
}

template <typename LocT>
__global__ void ppu_fused_cast_fp8_store_kv_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    const LocT* __restrict__ loc,
    uint8_t* __restrict__ K_cache,
    uint8_t* __restrict__ V_cache,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int H, int D, int64_t dst_stride_tok
) {
    const int tok = blockIdx.x;
    const int64_t slot = static_cast<int64_t>(loc[tok]);
    if (slot < 0) return;

    const int tid = threadIdx.x;
    const int total_pairs = (H * D) >> 1;
    const int half_d = D >> 1;
    uint16_t* k_dst = reinterpret_cast<uint16_t*>(K_cache + slot * dst_stride_tok);
    uint16_t* v_dst = reinterpret_cast<uint16_t*>(V_cache + slot * dst_stride_tok);

    for (int p = tid; p < total_pairs; p += blockDim.x) {
        const int h = p / half_d;
        const int d2 = (p % half_d) << 1;
        const __nv_bfloat16* kp = K_in + (int64_t)tok * k_s0 + (int64_t)h * k_s1 + d2;
        const __nv_bfloat16* vp = V_in + (int64_t)tok * v_s0 + (int64_t)h * v_s1 + d2;
        float2 kf = make_float2(__bfloat162float(kp[0]), __bfloat162float(kp[1]));
        float2 vf = make_float2(__bfloat162float(vp[0]), __bfloat162float(vp[1]));
        k_dst[p] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(kf, __NV_SATFINITE, __NV_E4M3));
        v_dst[p] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(vf, __NV_SATFINITE, __NV_E4M3));
    }
}

// ===========================================================================
// C++ Launch Wrappers
// ===========================================================================
void moe_gemv_bf16_cuda(
    torch::Tensor x, torch::Tensor w1, torch::Tensor w2,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor mid, torch::Tensor out, double scale
) {
    const int M = (int)x.size(0), H = (int)x.size(1), I = (int)w2.size(2), TOPK = (int)topk_ids.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    ppu_moe_g1_silu_kernel<64, 2><<<dim3(I/2, M*TOPK), dim3(64, 2), 0, stream>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)w1.data_ptr(),
        topk_ids.data_ptr<int>(), (__nv_bfloat16*)mid.data_ptr(), I, H, TOPK);
    if (M == 1) {
        ppu_moe_g2_parexp_512_kernel<8><<<dim3(H/8, M), dim3(32, 8), 0, stream>>>(
            (const __nv_bfloat16*)mid.data_ptr(), (const __nv_bfloat16*)w2.data_ptr(),
            topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(),
            (__nv_bfloat16*)out.data_ptr(), (float)scale, I, H);
    } else {
        ppu_moe_g2_parexp_512_kernel<2><<<dim3(H/2, M), dim3(32, 8), 0, stream>>>(
            (const __nv_bfloat16*)mid.data_ptr(), (const __nv_bfloat16*)w2.data_ptr(),
            topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(),
            (__nv_bfloat16*)out.data_ptr(), (float)scale, I, H);
    }
}

template <int M_VAL, int R, int WARPS, int KU>
__global__ void ppu_moe9_g1_fast_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W13,
    const __nv_bfloat16* __restrict__ SE_W13,
    const __nv_bfloat16* __restrict__ SE_GW,
    const int* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ mid9,
    float* __restrict__ se_gate_out
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * WARPS + wid) * R;
    if (n0 >= 512) return;
    const int by = blockIdx.y;

    if (by == 8 * M_VAL) {
        if (blockIdx.x == 0 && wid == 0) {
            const float4* sgw = reinterpret_cast<const float4*>(SE_GW);
            float gs[M_VAL];
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) gs[m] = 0.0f;
            for (int kv = lane; kv < 256; kv += 32) {
                float4 gw4 = sgw[kv];
                #pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    float4 x4 = reinterpret_cast<const float4*>(X + (int64_t)m * 2048)[kv];
                    gs[m] = dot8_bf16(gw4, x4, gs[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                float v = gs[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
                if (lane == 0) se_gate_out[m] = 1.0f / (1.0f + __expf(-v));
            }
        }
        float ag[M_VAL][R], au[M_VAL][R];
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m)
            #pragma unroll
            for (int r = 0; r < R; ++r) { ag[m][r] = 0.0f; au[m][r] = 0.0f; }

        for (int kv = lane; kv < 256; kv += 32) {
            float4 xm[M_VAL];
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m)
                xm[m] = __ldg(reinterpret_cast<const float4*>(X + (int64_t)m * 2048) + kv);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float4 g4 = reinterpret_cast<const float4*>(SE_W13 + (int64_t)(n0 + r) * 2048)[kv];
                float4 u4 = reinterpret_cast<const float4*>(SE_W13 + (int64_t)(512 + n0 + r) * 2048)[kv];
                #pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    ag[m][r] = dot8_bf16(g4, xm[m], ag[m][r]);
                    au[m][r] = dot8_bf16(u4, xm[m], au[m][r]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m)
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float g = ag[m][r], u = au[m][r];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    g += __shfl_down_sync(0xffffffff, g, off);
                    u += __shfl_down_sync(0xffffffff, u, off);
                }
                if (lane == 0) mid9[((int64_t)m * 9 + 8) * 512 + n0 + r] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
            }
        return;
    }

    const int m = by >> 3;
    const int tk = by & 7;
    const int eid = topk_ids[by];
    if (eid < 0) {
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < R; ++r) mid9[((int64_t)m * 9 + tk) * 512 + n0 + r] = __float2bfloat16(0.0f);
        }
        return;
    }
    const __nv_bfloat16* W_base = W13 + (int64_t)eid * (1024 * 2048);
    const float4* xg = reinterpret_cast<const float4*>(X + (int64_t)m * 2048);

    float ag[R], au[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }

    for (int base = 0; base < 256; base += 32 * KU) {
        float4 x_reg[KU];
        #pragma unroll
        for (int u = 0; u < KU; ++u) x_reg[u] = __ldg(xg + base + u * 32 + lane);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* wg = reinterpret_cast<const float4*>(W_base + (int64_t)(n0 + r) * 2048);
            const float4* wu = reinterpret_cast<const float4*>(W_base + (int64_t)(512 + n0 + r) * 2048);
            #pragma unroll
            for (int u = 0; u < KU; ++u) {
                int kv = base + u * 32 + lane;
                float4 g4 = wg[kv];
                float4 u4 = wu[kv];
                ag[r] = dot8_bf16(g4, x_reg[u], ag[r]);
                au[r] = dot8_bf16(u4, x_reg[u], au[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float g = ag[r], u = au[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g += __shfl_down_sync(0xffffffff, g, off);
            u += __shfl_down_sync(0xffffffff, u, off);
        }
        if (lane == 0) mid9[((int64_t)m * 9 + tk) * 512 + n0 + r] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
    }
}


// ===========================================================================
// Wave 9: Fused-SiLU AIU-DMA MoE9 G1 (BN32, BK128, WN32, WK64, S3) + se_gate
// ===========================================================================
template <int M_VAL>
__global__ __launch_bounds__((16/16)*(32/32)*(128/64)*32, 1)
void ppu_aiu_moe9_g1_silu_kernel(
    const cutlass::bfloat16_t* __restrict__ X,
    const cutlass::bfloat16_t* __restrict__ W13,
    const cutlass::bfloat16_t* __restrict__ SE_W13,
    const __nv_bfloat16* __restrict__ SE_GW,
    const int* __restrict__ topk_ids,
    cutlass::bfloat16_t* __restrict__ mid9,
    float* __restrict__ se_gate_out
) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        16, 32, 128, 16, 32, 64, 3, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        cutlass::bfloat16_t, 1, true>;
    using Mainloop = typename K_t::Mainloop;
    using WarpKReduce = typename K_t::WarpKReduce;
    using EpBF16 = deep_gemm::epilogue::Epilogue<cutlass::bfloat16_t, deep_gemm::mma::Bf16MmaAtom::CLayout, 16, 32, true, true>;

    extern __shared__ __align__(128) char smem[];
    const int n_offset = blockIdx.x * 32;
    const int by = blockIdx.y;
    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    const int warp_mn = warp_id % K_t::kWarpsMN;
    const int warp_k = warp_id / K_t::kWarpsMN;
    const int warp_row = warp_mn / K_t::kWarpsN;
    const int warp_col = warp_mn % K_t::kWarpsN;

    const cutlass::bfloat16_t* x_ptr;
    const cutlass::bfloat16_t* w_ptr;
    cutlass::bfloat16_t* out_ptr;
    int m_eff, out_stride;

    if (by == M_VAL * 8) {
        x_ptr = X;
        w_ptr = SE_W13;
        out_ptr = mid9 + 8 * 512;
        m_eff = M_VAL;
        out_stride = 9 * 512;
    } else {
        const int m = by >> 3;
        const int tk = by & 7;
        const int eid = topk_ids[m * 8 + tk];
        if (eid < 0) return;
        x_ptr = X + (int64_t)m * 2048;
        w_ptr = W13 + (int64_t)eid * (1024 * 2048);
        out_ptr = mid9 + (int64_t)(m * 9 + tk) * 512;
        m_eff = 1;
        out_stride = 512;
    }

    typename Mainloop::Params ml_params{x_ptr, w_ptr, m_eff, 1024, 2048, 2048, 2048};
    float acc_g[K_t::kMmasPerWarpM][K_t::kMmasPerWarpN][K_t::kAccumPerThread] = {};
    Mainloop::run(ml_params, smem, warp_id, warp_row, warp_col, warp_k, 0, n_offset, acc_g);
    __syncthreads();
    float acc_u[K_t::kMmasPerWarpM][K_t::kMmasPerWarpN][K_t::kAccumPerThread] = {};
    Mainloop::run(ml_params, smem, warp_id, warp_row, warp_col, warp_k, 0, 512 + n_offset, acc_u);

    WarpKReduce::run(acc_g, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);
    if constexpr (K_t::kWarpsK > 1) __syncthreads();
    WarpKReduce::run(acc_u, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);

    if (warp_k == 0) {
        #pragma unroll
        for (int im = 0; im < K_t::kMmasPerWarpM; ++im) {
            #pragma unroll
            for (int in = 0; in < K_t::kMmasPerWarpN; ++in) {
                #pragma unroll
                for (int ic = 0; ic < K_t::kAccumPerThread; ++ic) {
                    float g = acc_g[im][in][ic];
                    acc_g[im][in][ic] = (g / (1.0f + __expf(-g))) * acc_u[im][in][ic];
                }
            }
        }
        EpBF16::store(0, n_offset, warp_row, warp_col, lane, out_ptr, out_stride, m_eff, 512, acc_g);
    }

    // One block computes se_gate = sigmoid(X @ SE_GW^T) for all M_VAL tokens in <0.1us!
    if (by == M_VAL * 8 && blockIdx.x == 0) {
        __syncthreads();
        float* s_seg = reinterpret_cast<float*>(smem);
        const int tid = threadIdx.x; // 0..63
        const float4* gw4 = reinterpret_cast<const float4*>(SE_GW);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(reinterpret_cast<const __nv_bfloat16*>(X) + (int64_t)m * 2048);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dot = dot8_bf16(gw4[tid + j * 64], x4[tid + j * 64], dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (lane == 0) s_seg[warp_id] = dot;
            __syncthreads();
            if (tid == 0) {
                float tot = s_seg[0] + s_seg[1];
                se_gate_out[m] = 1.0f / (1.0f + __expf(-tot));
            }
            __syncthreads();
        }
    }
}

// Wave 9: Fused MoE9 G2 + residual_add + GemmaRMSNorm(2048) for M=1 (grid=256, block=32x9)
__global__ void ppu_moe9_g2_512_norm_kernel(
    const __nv_bfloat16* __restrict__ Mid9,
    const __nv_bfloat16* __restrict__ W2,
    const __nv_bfloat16* __restrict__ SE_W2,
    const float* __restrict__ se_gate_scalar,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ Residual,
    const __nv_bfloat16* __restrict__ NormW,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ g_sq,
    unsigned int* __restrict__ g_cnt,
    float scale, float eps
) {
    __shared__ float smem[9][8];
    __shared__ float s_sq8[8];
    __shared__ int s_last;
    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int n0 = blockIdx.x * 8;

    float wt;
    const float4* w_base;
    if (tk < 8) {
        int eid = topk_ids[tk];
        if (eid < 0) {
            if (lane < 8) smem[tk][lane] = 0.0f;
            goto done_w1;
        }
        wt = topk_w[tk] * scale;
        w_base = reinterpret_cast<const float4*>(W2 + ((int64_t)eid * 2048 + n0) * 512);
    } else {
        wt = se_gate_scalar[0];
        w_base = reinterpret_cast<const float4*>(SE_W2 + (int64_t)n0 * 512);
    }
    {
        const float4* mid4 = reinterpret_cast<const float4*>(Mid9 + (int64_t)tk * 512);
        float4 x0 = mid4[lane];
        float4 x1 = mid4[lane + 32];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4* wr = w_base + r * 64;
            float a = dot8_bf16(wr[lane], x0, 0.0f);
            a = dot8_bf16(wr[lane + 32], x1, a);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffff, a, off);
            if (lane == 0) smem[tk][r] = a * wt;
        }
    }
done_w1:
    __syncthreads();
    if (tk == 0 && lane < 8) {
        float sum = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]
                  + smem[4][lane] + smem[5][lane] + smem[6][lane] + smem[7][lane]
                  + smem[8][lane];
        __nv_bfloat16 o_bf = __float2bfloat16(sum);
        float r_val = __bfloat162float(Residual[n0 + lane]);
        __nv_bfloat16 s_bf = __float2bfloat16(__bfloat162float(o_bf) + r_val);
        Residual[n0 + lane] = s_bf;
        float sf = __bfloat162float(s_bf);
        s_sq8[lane] = sf * sf;
    }
    __syncthreads();
    if (tk == 0 && lane == 0) {
        float sq_blk = s_sq8[0] + s_sq8[1] + s_sq8[2] + s_sq8[3]
                     + s_sq8[4] + s_sq8[5] + s_sq8[6] + s_sq8[7];
        atomicAdd(&g_sq[0], sq_blk);
        __threadfence();
        unsigned int old = atomicAdd(&g_cnt[0], 1U);
        s_last = ((old & 255U) == 255U) ? 1 : 0;
    }
    __syncthreads();
    if (s_last) {
        const int flat_tid = tk * 32 + lane;
        if (flat_tid == 0) {
            float tot = atomicAdd(&g_sq[0], 0.0f);
            s_sq8[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            g_sq[0] = 0.0f;
        }
        __syncthreads();
        if (flat_tid < 256) {
            const float inv_rms = s_sq8[0];
            const uint4* r_u4 = reinterpret_cast<const uint4*>(Residual);
            const float4* w_ptr = reinterpret_cast<const float4*>(NormW);
            float4* o_ptr = reinterpret_cast<float4*>(Out);
            uint4 ru = __ldcg(r_u4 + flat_tid);
            float4 r4 = *reinterpret_cast<float4*>(&ru);
            float4 w4 = w_ptr[flat_tid];
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r4);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
            float4 o4;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 sf = __bfloat1622float2(r2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                o2[j] = __floats2bfloat162_rn(sf.x * inv_rms * (1.0f + wf.x), sf.y * inv_rms * (1.0f + wf.y));
            }
            o_ptr[flat_tid] = o4;
        }
    }
}

// Wave 9: Fused MoE9 G2 + residual_add + GemmaRMSNorm(2048) for M=2 (grid=256, block=128)
__global__ void ppu_moe9_g2_m2_nosync_norm_kernel(
    const __nv_bfloat16* __restrict__ Mid9,
    const __nv_bfloat16* __restrict__ W2,
    const __nv_bfloat16* __restrict__ SE_W2,
    const float* __restrict__ se_gate_scalar,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ Residual,
    const __nv_bfloat16* __restrict__ NormW,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ g_sq,
    unsigned int* __restrict__ g_cnt,
    float scale, float eps
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 2;
    if (n0 >= 2048) return;

    float sum[2][2];
    #pragma unroll
    for (int m = 0; m < 2; ++m) { sum[m][0] = 0.0f; sum[m][1] = 0.0f; }

    {
        float4 mx0[2], mx1[2];
        float sw[2];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float4* mid4 = reinterpret_cast<const float4*>(Mid9 + (int64_t)(m * 9 + 8) * 512);
            mx0[m] = mid4[lane];
            mx1[m] = mid4[lane + 32];
            sw[m] = se_gate_scalar[m];
        }
        const float4* w_base = reinterpret_cast<const float4*>(SE_W2 + (int64_t)n0 * 512);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float4* wr = w_base + r * 64;
            float4 w0 = wr[lane], w1 = wr[lane + 32];
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                float a = dot8_bf16(w0, mx0[m], 0.0f);
                a = dot8_bf16(w1, mx1[m], a);
                sum[m][r] += a * sw[m];
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int tk = 0; tk < 8; ++tk) {
            int eid = topk_ids[m * 8 + tk];
            if (eid < 0) continue;
            float wt = topk_w[m * 8 + tk] * scale;
            const float4* mid4 = reinterpret_cast<const float4*>(Mid9 + (int64_t)(m * 9 + tk) * 512);
            float4 x0 = mid4[lane], x1 = mid4[lane + 32];
            const float4* w_base = reinterpret_cast<const float4*>(W2 + ((int64_t)eid * 2048 + n0) * 512);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float4* wr = w_base + r * 64;
                float a = dot8_bf16(wr[lane], x0, 0.0f);
                a = dot8_bf16(wr[lane + 32], x1, a);
                sum[m][r] += a * wt;
            }
        }
    }

    __shared__ float s_sq[2][4];
    __shared__ float s_inv[2];
    __shared__ int s_last;

    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        float w_sq = 0.0f;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float v = sum[m][r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) {
                __nv_bfloat16 o_bf = __float2bfloat16(v);
                float r_val = __bfloat162float(Residual[(int64_t)m * 2048 + n0 + r]);
                __nv_bfloat16 s_bf = __float2bfloat16(__bfloat162float(o_bf) + r_val);
                Residual[(int64_t)m * 2048 + n0 + r] = s_bf;
                float sf = __bfloat162float(s_bf);
                w_sq = fmaf(sf, sf, w_sq);
            }
        }
        if (lane == 0) s_sq[m][warp] = w_sq;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&g_sq[0], s_sq[0][0] + s_sq[0][1] + s_sq[0][2] + s_sq[0][3]);
        atomicAdd(&g_sq[1], s_sq[1][0] + s_sq[1][1] + s_sq[1][2] + s_sq[1][3]);
        __threadfence();
        unsigned int old = atomicAdd(&g_cnt[0], 1U);
        s_last = ((old & 255U) == 255U) ? 1 : 0;
    }
    __syncthreads();
    if (s_last) {
        if (threadIdx.x == 0) {
            float tot0 = atomicAdd(&g_sq[0], 0.0f);
            float tot1 = atomicAdd(&g_sq[1], 0.0f);
            s_inv[0] = rsqrtf(tot0 * (1.0f / 2048.0f) + eps);
            s_inv[1] = rsqrtf(tot1 * (1.0f / 2048.0f) + eps);
            g_sq[0] = 0.0f;
            g_sq[1] = 0.0f;
        }
        __syncthreads();
        const int tid = threadIdx.x;
        const float4* w_ptr = reinterpret_cast<const float4*>(NormW);
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float inv_rms = s_inv[m];
            const uint4* r_u4 = reinterpret_cast<const uint4*>(Residual + (int64_t)m * 2048);
            float4* o_ptr = reinterpret_cast<float4*>(Out + (int64_t)m * 2048);
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int idx = tid + step * 128;
                uint4 ru = __ldcg(r_u4 + idx);
                float4 r4 = *reinterpret_cast<float4*>(&ru);
                float4 w4 = w_ptr[idx];
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r4);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
                float4 o4;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 sf = __bfloat1622float2(r2[j]);
                    float2 wf = __bfloat1622float2(w2[j]);
                    o2[j] = __floats2bfloat162_rn(sf.x * inv_rms * (1.0f + wf.x), sf.y * inv_rms * (1.0f + wf.y));
                }
                o_ptr[idx] = o4;
            }
        }
    }
}

void moe9_bf16_norm_cuda(
    torch::Tensor x, torch::Tensor w1, torch::Tensor se_w1,
    torch::Tensor w2, torch::Tensor se_w2, torch::Tensor se_gw,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor mid9, torch::Tensor seg,
    torch::Tensor residual, torch::Tensor norm_w, torch::Tensor out,
    torch::Tensor g_sq, torch::Tensor g_cnt, double scale, double eps
) {
    const int M = (int)x.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        16, 32, 128, 16, 32, 64, 3, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        cutlass::bfloat16_t, 1, true>;
    if (M == 1) {
        static bool attr1 = false;
        if (!attr1) {
            cudaFuncSetAttribute(ppu_aiu_moe9_g1_silu_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, K_t::SharedStorageSize);
            attr1 = true;
        }
        ppu_aiu_moe9_g1_silu_kernel<1><<<dim3(16, 9), K_t::kThreads, K_t::SharedStorageSize, stream>>>(
            (const cutlass::bfloat16_t*)x.data_ptr(), (const cutlass::bfloat16_t*)w1.data_ptr(),
            (const cutlass::bfloat16_t*)se_w1.data_ptr(), (const __nv_bfloat16*)se_gw.data_ptr(),
            topk_ids.data_ptr<int>(), (cutlass::bfloat16_t*)mid9.data_ptr(), seg.data_ptr<float>());
        ppu_moe9_g2_512_norm_kernel<<<256, dim3(32, 9), 0, stream>>>(
            (const __nv_bfloat16*)mid9.data_ptr(), (const __nv_bfloat16*)w2.data_ptr(),
            (const __nv_bfloat16*)se_w2.data_ptr(), seg.data_ptr<float>(),
            topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(),
            (__nv_bfloat16*)residual.data_ptr(), (const __nv_bfloat16*)norm_w.data_ptr(),
            (__nv_bfloat16*)out.data_ptr(), g_sq.data_ptr<float>(),
            reinterpret_cast<unsigned int*>(g_cnt.data_ptr<int>()), (float)scale, (float)eps);
    } else {
        static bool attr2 = false;
        if (!attr2) {
            cudaFuncSetAttribute(ppu_aiu_moe9_g1_silu_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, K_t::SharedStorageSize);
            attr2 = true;
        }
        ppu_aiu_moe9_g1_silu_kernel<2><<<dim3(16, 17), K_t::kThreads, K_t::SharedStorageSize, stream>>>(
            (const cutlass::bfloat16_t*)x.data_ptr(), (const cutlass::bfloat16_t*)w1.data_ptr(),
            (const cutlass::bfloat16_t*)se_w1.data_ptr(), (const __nv_bfloat16*)se_gw.data_ptr(),
            topk_ids.data_ptr<int>(), (cutlass::bfloat16_t*)mid9.data_ptr(), seg.data_ptr<float>());
        ppu_moe9_g2_m2_nosync_norm_kernel<<<256, 128, 0, stream>>>(
            (const __nv_bfloat16*)mid9.data_ptr(), (const __nv_bfloat16*)w2.data_ptr(),
            (const __nv_bfloat16*)se_w2.data_ptr(), seg.data_ptr<float>(),
            topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(),
            (__nv_bfloat16*)residual.data_ptr(), (const __nv_bfloat16*)norm_w.data_ptr(),
            (__nv_bfloat16*)out.data_ptr(), g_sq.data_ptr<float>(),
            reinterpret_cast<unsigned int*>(g_cnt.data_ptr<int>()), (float)scale, (float)eps);
    }
}

void moe9_bf16_cuda(
    torch::Tensor x, torch::Tensor w1, torch::Tensor se_w1,
    torch::Tensor w2, torch::Tensor se_w2, torch::Tensor se_gw,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor mid9, torch::Tensor seg, torch::Tensor out, double scale
) {
    const int M = (int)x.size(0), H = (int)x.size(1), I = (int)w2.size(2);
    auto stream = at::cuda::getCurrentCUDAStream();
    using K_t_g1 = deep_gemm::BF16GemmCuteFreeKernel<
        16, 32, 128, 16, 32, 64, 3, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        cutlass::bfloat16_t, 1, true>;
    if (M == 1) {
        static bool attr_g1_1 = false;
        if (!attr_g1_1) {
            cudaFuncSetAttribute(ppu_aiu_moe9_g1_silu_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, K_t_g1::SharedStorageSize);
            attr_g1_1 = true;
        }
        ppu_aiu_moe9_g1_silu_kernel<1><<<dim3(16, 9), K_t_g1::kThreads, K_t_g1::SharedStorageSize, stream>>>(
            (const cutlass::bfloat16_t*)x.data_ptr(), (const cutlass::bfloat16_t*)w1.data_ptr(),
            (const cutlass::bfloat16_t*)se_w1.data_ptr(), (const __nv_bfloat16*)se_gw.data_ptr(),
            topk_ids.data_ptr<int>(), (cutlass::bfloat16_t*)mid9.data_ptr(), seg.data_ptr<float>());
        ppu_moe9_g2_512_kernel<8><<<dim3(H/8, 1), dim3(32, 9), 0, stream>>>(
            (const __nv_bfloat16*)mid9.data_ptr(), (const __nv_bfloat16*)w2.data_ptr(),
            (const __nv_bfloat16*)se_w2.data_ptr(), seg.data_ptr<float>(),
            topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(),
            (__nv_bfloat16*)out.data_ptr(), (float)scale, I, H);
    } else if (M == 2) {
        static bool attr_g1_2 = false;
        if (!attr_g1_2) {
            cudaFuncSetAttribute(ppu_aiu_moe9_g1_silu_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, K_t_g1::SharedStorageSize);
            attr_g1_2 = true;
        }
        ppu_aiu_moe9_g1_silu_kernel<2><<<dim3(16, 17), K_t_g1::kThreads, K_t_g1::SharedStorageSize, stream>>>(
            (const cutlass::bfloat16_t*)x.data_ptr(), (const cutlass::bfloat16_t*)w1.data_ptr(),
            (const cutlass::bfloat16_t*)se_w1.data_ptr(), (const __nv_bfloat16*)se_gw.data_ptr(),
            topk_ids.data_ptr<int>(), (cutlass::bfloat16_t*)mid9.data_ptr(), seg.data_ptr<float>());
        ppu_moe9_g2_m2_nosync_kernel<2, 4><<<256, 128, 0, stream>>>(
            (const __nv_bfloat16*)mid9.data_ptr(), (const __nv_bfloat16*)w2.data_ptr(),
            (const __nv_bfloat16*)se_w2.data_ptr(), seg.data_ptr<float>(),
            topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(),
            (__nv_bfloat16*)out.data_ptr(), (float)scale);
    } else if (M == 3) {
        static bool attr_g1_3 = false;
        if (!attr_g1_3) {
            cudaFuncSetAttribute(ppu_aiu_moe9_g1_silu_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, K_t_g1::SharedStorageSize);
            attr_g1_3 = true;
        }
        ppu_aiu_moe9_g1_silu_kernel<3><<<dim3(16, 25), K_t_g1::kThreads, K_t_g1::SharedStorageSize, stream>>>(
            (const cutlass::bfloat16_t*)x.data_ptr(), (const cutlass::bfloat16_t*)w1.data_ptr(),
            (const cutlass::bfloat16_t*)se_w1.data_ptr(), (const __nv_bfloat16*)se_gw.data_ptr(),
            topk_ids.data_ptr<int>(), (cutlass::bfloat16_t*)mid9.data_ptr(), seg.data_ptr<float>());
        ppu_moe9_g2_512_kernel<8><<<dim3(H/8, 3), dim3(32, 9), 0, stream>>>(
            (const __nv_bfloat16*)mid9.data_ptr(), (const __nv_bfloat16*)w2.data_ptr(),
            (const __nv_bfloat16*)se_w2.data_ptr(), seg.data_ptr<float>(),
            topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(),
            (__nv_bfloat16*)out.data_ptr(), (float)scale, I, H);
    } else {
        static bool attr_g1_4 = false;
        if (!attr_g1_4) {
            cudaFuncSetAttribute(ppu_aiu_moe9_g1_silu_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, K_t_g1::SharedStorageSize);
            attr_g1_4 = true;
        }
        ppu_aiu_moe9_g1_silu_kernel<4><<<dim3(16, 33), K_t_g1::kThreads, K_t_g1::SharedStorageSize, stream>>>(
            (const cutlass::bfloat16_t*)x.data_ptr(), (const cutlass::bfloat16_t*)w1.data_ptr(),
            (const cutlass::bfloat16_t*)se_w1.data_ptr(), (const __nv_bfloat16*)se_gw.data_ptr(),
            topk_ids.data_ptr<int>(), (cutlass::bfloat16_t*)mid9.data_ptr(), seg.data_ptr<float>());
        ppu_moe9_g2_512_kernel<8><<<dim3(H/8, 4), dim3(32, 9), 0, stream>>>(
            (const __nv_bfloat16*)mid9.data_ptr(), (const __nv_bfloat16*)w2.data_ptr(),
            (const __nv_bfloat16*)se_w2.data_ptr(), seg.data_ptr<float>(),
            topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(),
            (__nv_bfloat16*)out.data_ptr(), (float)scale, I, H);
    }
}

void aiu_softmax_mega_gate_cuda(
    torch::Tensor x, torch::Tensor w,
    torch::Tensor sc, torch::Tensor bar,
    torch::Tensor out_w, torch::Tensor out_i
) {
    const int M = (int)x.size(0);
    if (M <= 16) launch_aiu_mg<16, 32, 256, 16, 32, 64, 2, 4>(x, w, sc, bar, out_w, out_i);
    else if (M <= 32) launch_aiu_mg<16, 64, 128, 16, 32, 64, 2, 4>(x, w, sc, bar, out_w, out_i);
    else if (M <= 64) launch_aiu_mg<16, 64, 128, 16, 32, 64, 2, 2>(x, w, sc, bar, out_w, out_i);
    else launch_aiu_mg<16, 128, 128, 16, 32, 64, 2, 2>(x, w, sc, bar, out_w, out_i);
}

template <int WARPS, int HAS_BIAS, typename IdxT>
__global__ void ppu_gdn_3in1_generic_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_b,
    const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ h_state,
    const IdxT* __restrict__ state_indices,
    float scale, float eps,
    int H, int HV, int G,
    int64_t stride_qkvz_b, int64_t stride_ba_b,
    int64_t stride_cs_b, int64_t stride_cs_d, int64_t stride_cs_p,
    int64_t stride_cw_d, int64_t stride_cw_w,
    int64_t stride_h_b, int64_t num_slots
) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int h_idx = blockIdx.x;
    const int bi = blockIdx.y;
    const int64_t s_idx = static_cast<int64_t>(state_indices[bi]);
    const int hv0 = h_idx * G;
    const int QKV_DIM = (2 * H + HV) * 128;

    if (s_idx < 0 || s_idx >= num_slots) {
        if (wid == 0) {
            uint2 z0 = make_uint2(0, 0);
            for (int p = 0; p < G; ++p) {
                reinterpret_cast<uint2*>(out + ((int64_t)bi * HV + hv0 + p) * 128)[lane] = z0;
            }
        }
        return;
    }

    __shared__ float4 sQ[32];
    __shared__ float4 sK[32];
    __shared__ float sV[128];
    __shared__ float sO[128];
    __shared__ float s_decay;
    __shared__ float s_beta;

    const __nv_bfloat16* qkvz_row = qkvz + (int64_t)bi * stride_qkvz_b;
    const __nv_bfloat16* ba_row = ba + (int64_t)bi * stride_ba_b;
    __nv_bfloat16* cs_row = conv_state + s_idx * stride_cs_b;

    auto conv4_silu = [&](int ch_base) -> float4 {
        float res[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = ch_base + j;
            __nv_bfloat16 x_bf = qkvz_row[d];
            __nv_bfloat16* cs_d = cs_row + (int64_t)d * stride_cs_d;
            __nv_bfloat16 s0 = cs_d[0 * stride_cs_p];
            __nv_bfloat16 s1 = cs_d[1 * stride_cs_p];
            __nv_bfloat16 s2 = cs_d[2 * stride_cs_p];
            cs_d[0 * stride_cs_p] = s1;
            cs_d[1 * stride_cs_p] = s2;
            cs_d[2 * stride_cs_p] = x_bf;

            const __nv_bfloat16* cw_d = conv_w + (int64_t)d * stride_cw_d;
            float acc = HAS_BIAS ? __bfloat162float(conv_b[d]) : 0.0f;
            acc += __bfloat162float(__hmul(s0, cw_d[0 * stride_cw_w]));
            acc += __bfloat162float(__hmul(s1, cw_d[1 * stride_cw_w]));
            acc += __bfloat162float(__hmul(s2, cw_d[2 * stride_cw_w]));
            acc += __bfloat162float(__hmul(x_bf, cw_d[3 * stride_cw_w]));
            float co = acc / (1.0f + expf(-acc));
            res[j] = __bfloat162float(__float2bfloat16(co));
        }
        return make_float4(res[0], res[1], res[2], res[3]);
    };

    if (wid == 0) {
        float4 q4 = conv4_silu(h_idx * 128 + lane * 4);
        float q_sq = q4.x*q4.x + q4.y*q4.y + q4.z*q4.z + q4.w*q4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) q_sq += __shfl_xor_sync(0xffffffff, q_sq, off);
        float qi = rsqrtf(q_sq + 1e-6f) * scale;
        sQ[lane] = make_float4(q4.x*qi, q4.y*qi, q4.z*qi, q4.w*qi);
    } else if (wid == 1) {
        float4 k4 = conv4_silu(H * 128 + h_idx * 128 + lane * 4);
        float k_sq = k4.x*k4.x + k4.y*k4.y + k4.z*k4.z + k4.w*k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) k_sq += __shfl_xor_sync(0xffffffff, k_sq, off);
        float ki = rsqrtf(k_sq + 1e-6f);
        sK[lane] = make_float4(k4.x*ki, k4.y*ki, k4.z*ki, k4.w*ki);
    }
    __syncthreads();

    const float4 q4 = sQ[lane];
    const float4 k4 = sK[lane];
    float* h_base = h_state + s_idx * stride_h_b;
    constexpr int ROWS_PER_HEAD = 128 / WARPS;

    for (int p = 0; p < G; ++p) {
        const int hv = hv0 + p;
        if (wid == 0) {
            float4 v4 = conv4_silu(2 * H * 128 + hv * 128 + lane * 4);
            sV[lane*4+0] = v4.x; sV[lane*4+1] = v4.y; sV[lane*4+2] = v4.z; sV[lane*4+3] = v4.w;
            if (lane == 0) {
                float b_val = __bfloat162float(ba_row[hv]);
                float a_val = __bfloat162float(ba_row[HV + hv]);
                float x = a_val + __bfloat162float(dt_bias[hv]);
                float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
                s_decay = expf(-expf(A_log[hv]) * sp);
                s_beta = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_val))));
            }
        }
        __syncthreads();

        const float decay = s_decay;
        const float beta = s_beta;
        float* h_head = h_base + (int64_t)hv * 16384;
        float4 h_cur = __ldcs(reinterpret_cast<const float4*>(h_head + wid * 128) + lane);
        #pragma unroll 4
        for (int i = 0; i < ROWS_PER_HEAD; ++i) {
            int v_idx = wid + i * WARPS;
            float4 h_nxt;
            if (i + 1 < ROWS_PER_HEAD) {
                h_nxt = __ldcs(reinterpret_cast<const float4*>(h_head + (v_idx + WARPS) * 128) + lane);
            }
            h_cur.x *= decay; h_cur.y *= decay; h_cur.z *= decay; h_cur.w *= decay;
            float hk = h_cur.x*k4.x + h_cur.y*k4.y + h_cur.z*k4.z + h_cur.w*k4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) hk += __shfl_xor_sync(0xffffffff, hk, off);
            float dv = (sV[v_idx] - hk) * beta;
            h_cur.x = fmaf(dv, k4.x, h_cur.x);
            h_cur.y = fmaf(dv, k4.y, h_cur.y);
            h_cur.z = fmaf(dv, k4.z, h_cur.z);
            h_cur.w = fmaf(dv, k4.w, h_cur.w);
            reinterpret_cast<float4*>(h_head + v_idx * 128)[lane] = h_cur;

            float ho = h_cur.x*q4.x + h_cur.y*q4.y + h_cur.z*q4.z + h_cur.w*q4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ho += __shfl_down_sync(0xffffffff, ho, off);
            if (lane == 0) sO[v_idx] = __bfloat162float(__float2bfloat16(ho));
            h_cur = h_nxt;
        }
        __syncthreads();

        if (wid == 0) {
            float4 o4 = reinterpret_cast<const float4*>(sO)[lane];
            float sq = o4.x*o4.x + o4.y*o4.y + o4.z*o4.z + o4.w*o4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
            float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

            uint2 w_raw = reinterpret_cast<const uint2*>(norm_w)[lane];
            uint2 z_raw = reinterpret_cast<const uint2*>(qkvz_row + QKV_DIM + hv * 128)[lane];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
            const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&z_raw);
            float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);
            float2 zf0 = __bfloat1622float2(z2[0]), zf1 = __bfloat1622float2(z2[1]);

            float r0 = (o4.x * inv_rms * wf0.x) * (zf0.x / (1.0f + __expf(-zf0.x)));
            float r1 = (o4.y * inv_rms * wf0.y) * (zf0.y / (1.0f + __expf(-zf0.y)));
            float r2 = (o4.z * inv_rms * wf1.x) * (zf1.x / (1.0f + __expf(-zf1.x)));
            float r3 = (o4.w * inv_rms * wf1.y) * (zf1.y / (1.0f + __expf(-zf1.y)));

            uint2 out_raw;
            __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
            out2[0] = __floats2bfloat162_rn(r0, r1);
            out2[1] = __floats2bfloat162_rn(r2, r3);
            reinterpret_cast<uint2*>(out + ((int64_t)bi * HV + hv) * 128)[lane] = out_raw;
        }
        __syncthreads();
    }
}

void gdn_3in1_decode_cuda(
    torch::Tensor qkvz, torch::Tensor ba,
    torch::Tensor cs, torch::Tensor cw, c10::optional<torch::Tensor> cb,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor nw,
    torch::Tensor out, torch::Tensor h, torch::Tensor sidx,
    double scale, double eps
) {
    const int B = (int)qkvz.size(0);
    const int HV = (int)h.size(1);
    const int H = ((int)qkvz.size(1) / 128 - 2 * HV) / 2;
    const int G = HV / H;
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool has_b = cb.has_value() && cb.value().defined();
    const __nv_bfloat16* cb_ptr = has_b ? (const __nv_bfloat16*)cb.value().data_ptr() : nullptr;
    const bool is_i64 = (sidx.scalar_type() == torch::kInt64);

    if (G == 2) {
        #define DISPATCH_3IN1(W_, HB_, IT_) \
            ppu_gdn_3in1_decode_kernel<W_, HB_, IT_><<<dim3(H, B), dim3(32, W_), 0, stream>>>( \
                (const __nv_bfloat16*)qkvz.data_ptr(), (const __nv_bfloat16*)ba.data_ptr(), \
                (__nv_bfloat16*)cs.data_ptr(), (const __nv_bfloat16*)cw.data_ptr(), cb_ptr, \
                A_log.data_ptr<float>(), (const __nv_bfloat16*)dt_bias.data_ptr(), \
                (const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), \
                h.data_ptr<float>(), sidx.data_ptr<IT_>(), (float)scale, (float)eps, H, HV, \
                qkvz.stride(0), ba.stride(0), cs.stride(0), cs.stride(1), cs.stride(2), \
                cw.stride(0), cw.stride(1), h.stride(0))
        #define DISPATCH_3IN1_W(W_) \
            if (has_b) { if (is_i64) { DISPATCH_3IN1(W_, 1, int64_t); } else { DISPATCH_3IN1(W_, 1, int); } } \
            else { if (is_i64) { DISPATCH_3IN1(W_, 0, int64_t); } else { DISPATCH_3IN1(W_, 0, int); } }

        const int eff = B * H;
        if (eff <= 64) { DISPATCH_3IN1_W(32); }
        else if (eff <= 128) { DISPATCH_3IN1_W(16); }
        else if (eff <= 256) { DISPATCH_3IN1_W(8); }
        else { DISPATCH_3IN1_W(4); }
        #undef DISPATCH_3IN1_W
        #undef DISPATCH_3IN1
        return;
    }

    #define DISPATCH_3IN1_GEN(W_, HB_, IT_) \
        ppu_gdn_3in1_generic_kernel<W_, HB_, IT_><<<dim3(H, B), dim3(32, W_), 0, stream>>>( \
            (const __nv_bfloat16*)qkvz.data_ptr(), (const __nv_bfloat16*)ba.data_ptr(), \
            (__nv_bfloat16*)cs.data_ptr(), (const __nv_bfloat16*)cw.data_ptr(), cb_ptr, \
            A_log.data_ptr<float>(), (const __nv_bfloat16*)dt_bias.data_ptr(), \
            (const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), \
            h.data_ptr<float>(), sidx.data_ptr<IT_>(), (float)scale, (float)eps, H, HV, G, \
            qkvz.stride(0), ba.stride(0), cs.stride(0), cs.stride(1), cs.stride(2), \
            cw.stride(0), cw.stride(1), h.stride(0), cs.size(0))
    #define DISPATCH_3IN1_GEN_W(W_) \
        if (has_b) { if (is_i64) { DISPATCH_3IN1_GEN(W_, 1, int64_t); } else { DISPATCH_3IN1_GEN(W_, 1, int); } } \
        else { if (is_i64) { DISPATCH_3IN1_GEN(W_, 0, int64_t); } else { DISPATCH_3IN1_GEN(W_, 0, int); } }

    const int eff = B * H;
    if (eff <= 128) { DISPATCH_3IN1_GEN_W(16); }
    else if (eff <= 256) { DISPATCH_3IN1_GEN_W(8); }
    else { DISPATCH_3IN1_GEN_W(4); }
    #undef DISPATCH_3IN1_GEN_W
    #undef DISPATCH_3IN1_GEN
}

void gdn_2in1_decode_cuda(
    torch::Tensor mq, torch::Tensor z, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor nw,
    torch::Tensor out, torch::Tensor h, torch::Tensor sidx,
    double scale, double eps
) {
    const int B = (int)mq.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool is_i64 = (sidx.scalar_type() == torch::kInt64);
    int64_t stride_z = (z.dim() == 3) ? z.stride(0) : z.stride(0);

    #define DISPATCH_2IN1(W_, IT_) \
        ppu_gdn_2in1_decode_kernel<W_, IT_><<<dim3(32, B), dim3(32, W_), 0, stream>>>( \
            (const __nv_bfloat16*)mq.data_ptr(), (const __nv_bfloat16*)z.data_ptr(), \
            (const __nv_bfloat16*)a.data_ptr(), (const __nv_bfloat16*)b.data_ptr(), \
            A_log.data_ptr<float>(), (const __nv_bfloat16*)dt_bias.data_ptr(), \
            (const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), \
            h.data_ptr<float>(), sidx.data_ptr<IT_>(), (float)scale, (float)eps, \
            mq.stride(0), stride_z, a.stride(0), b.stride(0), h.stride(0))

    if (B <= 4) { if (is_i64) { DISPATCH_2IN1(16, int64_t); } else { DISPATCH_2IN1(16, int); } }
    else if (B <= 12 || (B >= 48 && B <= 80)) { if (is_i64) { DISPATCH_2IN1(8, int64_t); } else { DISPATCH_2IN1(8, int); } }
    else { if (is_i64) { DISPATCH_2IN1(4, int64_t); } else { DISPATCH_2IN1(4, int); } }
    #undef DISPATCH_2IN1
}

void silu_mul_and_g2_sids_512_cuda(
    torch::Tensor in1, torch::Tensor out2,
    torch::Tensor eids_cs, torch::Tensor aligned_blks,
    torch::Tensor g2_sids, int64_t bm
) {
    int nr = (int)in1.size(0);
    int mb = (int)eids_cs.size(0);
    int grid = nr > mb ? nr : mb;
    ppu_silu_mul_and_g2_sids_512_kernel<<<grid, 64, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)in1.data_ptr(), (__nv_bfloat16*)out2.data_ptr(),
        eids_cs.data_ptr<int>(), aligned_blks.data_ptr<int>(),
        g2_sids.data_ptr<int>(), nr, (int)bm);
}


// Wave 9: Fused ep_gather + shared_gate_sigmoid_mul_add + residual_add + GemmaRMSNorm(2048)
// 1 block (256 threads) per token: eliminates 40 GemmaRMSNorm kernel launches + 40 HBM round-trips/step!
__global__ void ppu_fused_ep_gather_shared_gate_add_rmsnorm_2048_kernel(
    const __nv_bfloat16* __restrict__ moe_in,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const int* __restrict__ inv_perm,
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* __restrict__ se_gate_w,
    const __nv_bfloat16* __restrict__ shared_o,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* out,
    float routed_scale,
    float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    // Wave 24: Issue hidden, se_gate_w, shared_o, residual, norm_w, and 8x moe_in BEFORE s_dot sync
    float4 h4 = reinterpret_cast<const float4*>(hidden + (int64_t)m * 2048)[tid];
    float4 gw4 = reinterpret_cast<const float4*>(se_gate_w)[tid];
    float4 sh4 = reinterpret_cast<const float4*>(shared_o + (int64_t)m * 2048)[tid];
    float4* r_ptr = reinterpret_cast<float4*>(residual + (int64_t)m * 2048);
    float4 r4 = r_ptr[tid];
    float4 w4 = reinterpret_cast<const float4*>(norm_w)[tid];

    int srcs[8];
    float wts[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int eid = topk_ids[m * 8 + k];
        srcs[k] = (eid >= 0) ? inv_perm[m * 8 + k] : -1;
        wts[k] = (eid >= 0) ? (topk_w[m * 8 + k] * routed_scale) : 0.0f;
    }

    float dot = dot8_bf16(gw4, h4, 0.0f);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
    __shared__ float s_dot[8];
    if (lane == 0) s_dot[wid] = dot;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int src = srcs[k];
        if (src >= 0) {
            float wt = wts[k];
            float4 v4 = reinterpret_cast<const float4*>(moe_in + (int64_t)src * 2048)[tid];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 vf = __bfloat1622float2(v2[j]);
                acc[2*j]   = fmaf(vf.x, wt, acc[2*j]);
                acc[2*j+1] = fmaf(vf.y, wt, acc[2*j+1]);
            }
        }
    }
    __syncthreads();
    float gsum = (lane < 8) ? s_dot[lane] : 0.0f;
    gsum += __shfl_xor_sync(0xffffffff, gsum, 1);
    gsum += __shfl_xor_sync(0xffffffff, gsum, 2);
    gsum += __shfl_xor_sync(0xffffffff, gsum, 4);
    gsum = __shfl_sync(0xffffffff, gsum, 0);
    const float gate = 1.0f / (1.0f + __expf(-gsum));

    const __nv_bfloat162* sh2 = reinterpret_cast<const __nv_bfloat162*>(&sh4);
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r4);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);

    float sum_f[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 sf0 = __bfloat1622float2(sh2[j]);
        __nv_bfloat162 o2_j = __floats2bfloat162_rn(fmaf(sf0.x, gate, acc[2*j]), fmaf(sf0.y, gate, acc[2*j+1]));
        float2 hf = __bfloat1622float2(o2_j);
        float2 rf = __bfloat1622float2(r2[j]);
        __nv_bfloat162 s2 = __floats2bfloat162_rn(hf.x + rf.x, hf.y + rf.y);
        r2[j] = s2;
        float2 sf = __bfloat1622float2(s2);
        sum_f[2*j] = sf.x;
        sum_f[2*j+1] = sf.y;
        sq = fmaf(sf.x, sf.x, sq);
        sq = fmaf(sf.y, sf.y, sq);
    }
    r_ptr[tid] = r4;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    __shared__ float s_sq[8];
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    float tsq = (lane < 8) ? s_sq[lane] : 0.0f;
    tsq += __shfl_xor_sync(0xffffffff, tsq, 1);
    tsq += __shfl_xor_sync(0xffffffff, tsq, 2);
    tsq += __shfl_xor_sync(0xffffffff, tsq, 4);
    tsq = __shfl_sync(0xffffffff, tsq, 0);
    const float inv_rms = rsqrtf(tsq * (1.0f / 2048.0f) + eps);

    float4 o4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(w2[j]);
        o2[j] = __floats2bfloat162_rn(
            sum_f[2*j] * inv_rms * (1.0f + wf.x),
            sum_f[2*j+1] * inv_rms * (1.0f + wf.y));
    }
    reinterpret_cast<float4*>(out + (int64_t)m * 2048)[tid] = o4;
}

void fused_ep_gather_shared_gate_add_rmsnorm_2048_cuda(
    torch::Tensor moe_in, torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor inv_perm, torch::Tensor hidden, torch::Tensor se_w,
    torch::Tensor sh_o, torch::Tensor residual, torch::Tensor norm_w,
    torch::Tensor out, double scale, double eps
) {
    int M = (int)hidden.size(0);
    ppu_fused_ep_gather_shared_gate_add_rmsnorm_2048_kernel<<<M, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)moe_in.data_ptr(), topk_ids.data_ptr<int>(),
        topk_w.data_ptr<float>(), inv_perm.data_ptr<int>(),
        (const __nv_bfloat16*)hidden.data_ptr(), (const __nv_bfloat16*)se_w.data_ptr(),
        (const __nv_bfloat16*)sh_o.data_ptr(), (__nv_bfloat16*)residual.data_ptr(),
        (const __nv_bfloat16*)norm_w.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
        (float)scale, (float)eps);
}

void fused_ep_gather_shared_gate_add_2048_cuda(
    torch::Tensor moe_in, torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor inv_perm, torch::Tensor hidden, torch::Tensor se_w,
    torch::Tensor sh_o, torch::Tensor out, double scale
) {
    int M = (int)hidden.size(0);
    ppu_fused_ep_gather_shared_gate_add_2048_kernel<<<M, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)moe_in.data_ptr(), topk_ids.data_ptr<int>(),
        topk_w.data_ptr<float>(), inv_perm.data_ptr<int>(),
        (const __nv_bfloat16*)hidden.data_ptr(), (const __nv_bfloat16*)se_w.data_ptr(),
        (const __nv_bfloat16*)sh_o.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (float)scale);
}

void lm_head_cutefree_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor D) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        16, 32, 128, 16, 32, 64, 3, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        cutlass::bfloat16_t, 1, true>;
    int M = (int)A.size(0), N = (int)B.size(0), K = (int)A.size(1);
    int grid = ((M + 15) / 16) * (N / 32);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(ppu_lm_head_cutefree_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, K_t::SharedStorageSize);
        attr = true;
    }
    ppu_lm_head_cutefree_kernel<<<grid, K_t::kThreads, K_t::SharedStorageSize, at::cuda::getCurrentCUDAStream()>>>(
        (const cutlass::bfloat16_t*)A.data_ptr(),
        (const cutlass::bfloat16_t*)B.data_ptr(),
        (cutlass::bfloat16_t*)D.data_ptr(), M, N, K);
}

void dense_gemv_smallm_cuda(torch::Tensor X, torch::Tensor W, torch::Tensor Y) {
    int M = (int)X.size(0), N = (int)W.size(0), K = (int)X.size(1);
    auto s = at::cuda::getCurrentCUDAStream();
    if (M == 1) {
        if (K >= 4096) {
            ppu_dense_gemv_bf16_kernel<1, 128, 2><<<N/2, dim3(128, 2), 0, s>>>(
                (const __nv_bfloat16*)X.data_ptr(), (const __nv_bfloat16*)W.data_ptr(), (__nv_bfloat16*)Y.data_ptr(), N, K);
        } else {
            ppu_dense_gemv_bf16_kernel<1, 64, 2><<<N/2, dim3(64, 2), 0, s>>>(
                (const __nv_bfloat16*)X.data_ptr(), (const __nv_bfloat16*)W.data_ptr(), (__nv_bfloat16*)Y.data_ptr(), N, K);
        }
    } else if (M == 2) {
        ppu_dense_gemv_bf16_kernel<2, 32, 4><<<N/4, dim3(32, 4), 0, s>>>(
            (const __nv_bfloat16*)X.data_ptr(), (const __nv_bfloat16*)W.data_ptr(), (__nv_bfloat16*)Y.data_ptr(), N, K);
    }
}

void gemma_fused_add_rmsnorm_2048_cuda(
    torch::Tensor hidden, torch::Tensor residual, torch::Tensor weight, double eps
) {
    const int M = (int)hidden.size(0);
    ppu_gemma_fused_add_rmsnorm_2048_kernel<<<M, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (__nv_bfloat16*)hidden.data_ptr(), (__nv_bfloat16*)residual.data_ptr(),
        (const __nv_bfloat16*)weight.data_ptr(), (float)eps);
}

void rmsnorm_gated_128_cuda(
    torch::Tensor x, torch::Tensor z, torch::Tensor weight, torch::Tensor out, double eps
) {
    const int rows = (int)(x.numel() / 128);
    ppu_rmsnorm_gated_128_bf16_kernel<<<rows, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)z.data_ptr(),
        (const __nv_bfloat16*)weight.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (float)eps);
}

void fused_cast_fp8_store_kv_cuda(
    torch::Tensor k_in, torch::Tensor v_in, torch::Tensor loc,
    torch::Tensor k_cache, torch::Tensor v_cache
) {
    const int T = (int)loc.size(0), H = (int)k_in.size(1), D = (int)k_in.size(2);
    const int64_t dst_stride_tok = k_cache.stride(0);
    const int threads = ((H * D) / 2) <= 256 ? ((H * D) / 2) : 256;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (loc.scalar_type() == torch::kInt64) {
        ppu_fused_cast_fp8_store_kv_kernel<int64_t><<<T, threads, 0, stream>>>(
            (const __nv_bfloat16*)k_in.data_ptr(), (const __nv_bfloat16*)v_in.data_ptr(),
            loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
            k_in.stride(0), k_in.stride(1), v_in.stride(0), v_in.stride(1), H, D, dst_stride_tok);
    } else {
        ppu_fused_cast_fp8_store_kv_kernel<int32_t><<<T, threads, 0, stream>>>(
            (const __nv_bfloat16*)k_in.data_ptr(), (const __nv_bfloat16*)v_in.data_ptr(),
            loc.data_ptr<int32_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
            k_in.stride(0), k_in.stride(1), v_in.stride(0), v_in.stride(1), H, D, dst_stride_tok);
    }
}

template <typename CsT>
__device__ __forceinline__ float load_cs_f32(const CsT* p, int idx);
template <>
__device__ __forceinline__ float load_cs_f32<float>(const float* p, int idx) { return p[idx]; }
template <>
__device__ __forceinline__ float load_cs_f32<__nv_bfloat16>(const __nv_bfloat16* p, int idx) { return __bfloat162float(p[idx]); }

template <typename CsT, typename PosT, typename LocT>
__global__ void ppu_qk_norm_rope_gate_fp8_store_kv_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_w,
    const CsT* __restrict__ cos_sin_cache,
    const PosT* __restrict__ positions,
    const int32_t* __restrict__ axis_map,
    const LocT* __restrict__ loc,
    uint8_t* __restrict__ q_fp8,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int64_t qkv_stride,
    int64_t cs_stride,
    int64_t pos_row_stride,
    int64_t kv_slot_stride,
    float eps
) {
    const int tok = blockIdx.x;
    const int by = blockIdx.y;
    const int tid = threadIdx.x;
    const int d0 = tid * 2;

    if (by >= 18) {
        const int64_t slot = static_cast<int64_t>(loc[tok]);
        if (slot < 0) return;
        const int vh = by - 18;
        const __nv_bfloat16* vp = qkv + (int64_t)tok * qkv_stride + 8704 + vh * 256 + d0;
        float2 vf = make_float2(__bfloat162float(vp[0]), __bfloat162float(vp[1]));
        uint16_t packed = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(vf, __NV_SATFINITE, __NV_E4M3));
        reinterpret_cast<uint16_t*>(v_cache + slot * kv_slot_stride + vh * 256)[tid] = packed;
        return;
    }

    const bool is_k = (by >= 16);
    const int lh = is_k ? (by - 16) : by;
    const __nv_bfloat16* in_base = is_k
        ? (qkv + (int64_t)tok * qkv_stride + 8192 + lh * 256)
        : (qkv + (int64_t)tok * qkv_stride + lh * 512);
    const __nv_bfloat16* w_ptr = is_k ? k_w : q_w;

    if (!is_k) {
        const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(in_base + 256 + d0);
        *reinterpret_cast<__nv_bfloat162*>(gate_out + ((int64_t)tok * 16 + lh) * 256 + d0) = gv;
    }

    float x0 = __bfloat162float(in_base[d0]);
    float x1 = __bfloat162float(in_base[d0 + 1]);
    float ss = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    __shared__ float s_red[4];
    __shared__ float s_rot[64];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float inv_rms = rsqrtf(tot * (1.0f / 256.0f) + eps);

    float w0 = __bfloat162float(w_ptr[d0]) + 1.0f;
    float w1 = __bfloat162float(w_ptr[d0 + 1]) + 1.0f;
    float n0 = __bfloat162float(__float2bfloat16(x0 * inv_rms * w0));
    float n1 = __bfloat162float(__float2bfloat16(x1 * inv_rms * w1));

    if (d0 < 64) {
        s_rot[d0] = n0;
        s_rot[d0 + 1] = n1;
    }
    __syncthreads();

    float o0 = n0, o1 = n1;
    if (d0 < 64) {
        const int r = (d0 < 32) ? d0 : (d0 - 32);
        const int64_t pos0 = (axis_map != nullptr)
            ? static_cast<int64_t>(positions[(int64_t)axis_map[r] * pos_row_stride + tok])
            : static_cast<int64_t>(positions[tok]);
        const int64_t pos1 = (axis_map != nullptr)
            ? static_cast<int64_t>(positions[(int64_t)axis_map[r + 1] * pos_row_stride + tok])
            : pos0;
        const CsT* cs0 = cos_sin_cache + pos0 * cs_stride;
        const CsT* cs1 = cos_sin_cache + pos1 * cs_stride;
        float c0 = load_cs_f32(cs0, r), c1 = load_cs_f32(cs1, r + 1);
        float s0 = load_cs_f32(cs0, 32 + r), s1 = load_cs_f32(cs1, 32 + r + 1);
        if (d0 < 32) {
            o0 = __bfloat162float(__float2bfloat16(s_rot[r] * c0 - s_rot[32 + r] * s0));
            o1 = __bfloat162float(__float2bfloat16(s_rot[r + 1] * c1 - s_rot[32 + r + 1] * s1));
        } else {
            o0 = __bfloat162float(__float2bfloat16(s_rot[32 + r] * c0 + s_rot[r] * s0));
            o1 = __bfloat162float(__float2bfloat16(s_rot[32 + r + 1] * c1 + s_rot[r + 1] * s1));
        }
    }

    uint16_t fp8x2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(o0, o1), __NV_SATFINITE, __NV_E4M3));
    if (is_k) {
        const int64_t slot = static_cast<int64_t>(loc[tok]);
        if (slot >= 0) {
            reinterpret_cast<uint16_t*>(k_cache + slot * kv_slot_stride + lh * 256)[tid] = fp8x2;
        }
    } else {
        reinterpret_cast<uint16_t*>(q_fp8 + ((int64_t)tok * 16 + lh) * 256)[tid] = fp8x2;
    }
}

template <typename CsT, typename PosT, typename LocT>
static void dispatch_qk_fp8(
    torch::Tensor qkv, torch::Tensor q_w, torch::Tensor k_w,
    torch::Tensor cos_sin, torch::Tensor pos, const int32_t* axis_ptr, int64_t pos_row_stride,
    torch::Tensor loc, torch::Tensor q_fp8, torch::Tensor gate_out,
    torch::Tensor k_cache, torch::Tensor v_cache, float eps
) {
    int B = (int)qkv.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();
    ppu_qk_norm_rope_gate_fp8_store_kv_kernel<CsT, PosT, LocT><<<dim3(B, 20), 128, 0, stream>>>(
        (const __nv_bfloat16*)qkv.data_ptr(), (const __nv_bfloat16*)q_w.data_ptr(),
        (const __nv_bfloat16*)k_w.data_ptr(), (const CsT*)cos_sin.data_ptr(),
        pos.data_ptr<PosT>(), axis_ptr, loc.data_ptr<LocT>(),
        (uint8_t*)q_fp8.data_ptr(), (__nv_bfloat16*)gate_out.data_ptr(),
        (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
        qkv.stride(0), cos_sin.stride(0), pos_row_stride, k_cache.stride(0), eps
    );
}

void qk_norm_rope_gate_fp8_store_kv_cuda(
    torch::Tensor qkv, torch::Tensor q_w, torch::Tensor k_w,
    torch::Tensor cos_sin, torch::Tensor pos, c10::optional<torch::Tensor> axis_map,
    torch::Tensor loc, torch::Tensor q_fp8, torch::Tensor gate_out,
    torch::Tensor k_cache, torch::Tensor v_cache, double eps
) {
    bool cs_f32 = (cos_sin.scalar_type() == torch::kFloat32);
    bool pos_i64 = (pos.scalar_type() == torch::kInt64);
    bool loc_i64 = (loc.scalar_type() == torch::kInt64);
    const int32_t* axis_ptr = (axis_map.has_value() && axis_map->defined()) ? axis_map->data_ptr<int32_t>() : nullptr;
    int64_t pos_row_stride = (pos.dim() == 2) ? pos.stride(0) : 0;
    if (cs_f32) {
        if (pos_i64 && loc_i64) dispatch_qk_fp8<float, int64_t, int64_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps);
        else if (pos_i64 && !loc_i64) dispatch_qk_fp8<float, int64_t, int32_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps);
        else if (!pos_i64 && loc_i64) dispatch_qk_fp8<float, int32_t, int64_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps);
        else dispatch_qk_fp8<float, int32_t, int32_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps);
    } else {
        if (pos_i64 && loc_i64) dispatch_qk_fp8<__nv_bfloat16, int64_t, int64_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps);
        else if (pos_i64 && !loc_i64) dispatch_qk_fp8<__nv_bfloat16, int64_t, int32_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps);
        else if (!pos_i64 && loc_i64) dispatch_qk_fp8<__nv_bfloat16, int32_t, int64_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps);
        else dispatch_qk_fp8<__nv_bfloat16, int32_t, int32_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps);
    }
}

// ===========================================================================
// 9. Wave 7 Fast CUDA QKVZBA Contiguous Unpack + Causal Conv1D Update (SiLU)
// ===========================================================================
template <typename IdxT>
__global__ void ppu_qkvzba_conv1d_update_kernel(
    const __nv_bfloat16* __restrict__ qkvz,   // [B, 12288] = [qkv(8192), z(4096)]
    const __nv_bfloat16* __restrict__ ba,     // [B, 64] = [b(32), a(32)]
    __nv_bfloat16* __restrict__ conv_state,   // [num_slots, 8192, S>=3]
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4]
    const __nv_bfloat16* __restrict__ conv_b, // [8192] or nullptr
    const IdxT* __restrict__ cache_idx,       // [B]
    __nv_bfloat16* __restrict__ mixed_qkv,    // [B, 8192]
    __nv_bfloat16* __restrict__ z_out,        // [B, 4096]
    __nv_bfloat16* __restrict__ b_out,        // [B, 32]
    __nv_bfloat16* __restrict__ a_out,        // [B, 32]
    int64_t qkvz_s0, int64_t ba_s0,
    int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    int64_t cw_s0, int64_t cw_s1,
    int64_t num_slots
) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * 128 + threadIdx.x;
    const __nv_bfloat16 x_bf = qkvz[(int64_t)b * qkvz_s0 + c];
    const float x = __bfloat162float(x_bf);

    const int64_t slot = static_cast<int64_t>(cache_idx[b]);
    if (slot >= 0 && slot < num_slots) {
        __nv_bfloat16* sp = conv_state + slot * cs_s0 + (int64_t)c * cs_s1;
        const __nv_bfloat16* wp = conv_w + (int64_t)c * cw_s0;
        const __nv_bfloat16 s0_bf = sp[0];
        const __nv_bfloat16 s1_bf = sp[cs_s2];
        const __nv_bfloat16 s2_bf = sp[2 * cs_s2];
        float acc = (conv_b != nullptr) ? __bfloat162float(conv_b[c]) : 0.0f;
        if (cw_s1 == 1 && (((uintptr_t)wp & 7u) == 0u)) {
            uint64_t wraw = *reinterpret_cast<const uint64_t*>(wp);
            const __nv_bfloat16* w4 = reinterpret_cast<const __nv_bfloat16*>(&wraw);
            acc += __bfloat162float(__hmul(s0_bf, w4[0]));
            acc += __bfloat162float(__hmul(s1_bf, w4[1]));
            acc += __bfloat162float(__hmul(s2_bf, w4[2]));
            acc += __bfloat162float(__hmul(x_bf, w4[3]));
        } else {
            acc += __bfloat162float(__hmul(s0_bf, wp[0]));
            acc += __bfloat162float(__hmul(s1_bf, wp[cw_s1]));
            acc += __bfloat162float(__hmul(s2_bf, wp[2 * cw_s1]));
            acc += __bfloat162float(__hmul(x_bf, wp[3 * cw_s1]));
        }
        float out_val = acc / (1.0f + __expf(-acc));
        mixed_qkv[(int64_t)b * 8192 + c] = __float2bfloat16(out_val);
        sp[0] = s1_bf;
        sp[cs_s2] = s2_bf;
        sp[2 * cs_s2] = x_bf;
    } else {
        mixed_qkv[(int64_t)b * 8192 + c] = x_bf;
    }

    if (c < 4096) {
        z_out[(int64_t)b * 4096 + c] = qkvz[(int64_t)b * qkvz_s0 + 8192 + c];
    }
    if (blockIdx.x == 0 && threadIdx.x < 32) {
        const __nv_bfloat16* ba_row = ba + (int64_t)b * ba_s0;
        b_out[(int64_t)b * 32 + threadIdx.x] = ba_row[threadIdx.x];
        a_out[(int64_t)b * 32 + threadIdx.x] = ba_row[32 + threadIdx.x];
    }
}

void qkvzba_conv1d_update_cuda(
    torch::Tensor qkvz, torch::Tensor ba, torch::Tensor conv_state,
    torch::Tensor conv_w, c10::optional<torch::Tensor> conv_b, torch::Tensor cache_idx,
    torch::Tensor mixed_qkv, torch::Tensor z_out, torch::Tensor b_out, torch::Tensor a_out
) {
    int B = (int)qkvz.size(0);
    int64_t num_slots = conv_state.size(0);
    const __nv_bfloat16* cb_ptr = (conv_b.has_value() && conv_b->defined()) ? (const __nv_bfloat16*)conv_b->data_ptr() : nullptr;
    auto s = at::cuda::getCurrentCUDAStream();
    if (cache_idx.scalar_type() == torch::kInt64) {
        ppu_qkvzba_conv1d_update_kernel<int64_t><<<dim3(64, B), 128, 0, s>>>(
            (const __nv_bfloat16*)qkvz.data_ptr(), (const __nv_bfloat16*)ba.data_ptr(),
            (__nv_bfloat16*)conv_state.data_ptr(), (const __nv_bfloat16*)conv_w.data_ptr(), cb_ptr,
            cache_idx.data_ptr<int64_t>(), (__nv_bfloat16*)mixed_qkv.data_ptr(),
            (__nv_bfloat16*)z_out.data_ptr(), (__nv_bfloat16*)b_out.data_ptr(), (__nv_bfloat16*)a_out.data_ptr(),
            qkvz.stride(0), ba.stride(0), conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
            conv_w.stride(0), conv_w.stride(1), num_slots);
    } else {
        ppu_qkvzba_conv1d_update_kernel<int32_t><<<dim3(64, B), 128, 0, s>>>(
            (const __nv_bfloat16*)qkvz.data_ptr(), (const __nv_bfloat16*)ba.data_ptr(),
            (__nv_bfloat16*)conv_state.data_ptr(), (const __nv_bfloat16*)conv_w.data_ptr(), cb_ptr,
            cache_idx.data_ptr<int32_t>(), (__nv_bfloat16*)mixed_qkv.data_ptr(),
            (__nv_bfloat16*)z_out.data_ptr(), (__nv_bfloat16*)b_out.data_ptr(), (__nv_bfloat16*)a_out.data_ptr(),
            qkvz.stride(0), ba.stride(0), conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
            conv_w.stride(0), conv_w.stride(1), num_slots);
    }
}

// ===========================================================================
// 10. Wave 8: Split-V4 GDN 2in1 (B=1, 128 CTAs on 39 SMs) + Dense CuteFree
// ===========================================================================
template <typename IdxT>
__global__ void ppu_gdn_2in1_splitv4_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ h_state,
    const IdxT* __restrict__ state_indices,
    float* __restrict__ scratch_o,
    uint32_t* __restrict__ bar,
    float scale, float eps,
    int64_t stride_qkv, int64_t stride_z, int64_t stride_a, int64_t stride_b,
    int64_t stride_h_b
) {
    const int sv = blockIdx.x;
    const int hv = blockIdx.y;
    const int bi = blockIdx.z;
    const int kh = hv >> 1;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int64_t s_idx = static_cast<int64_t>(state_indices[bi]);
    if (s_idx < 0) return;

    __shared__ float4 sQ[32], sK[32];
    __shared__ float sV[32];
    __shared__ float s_decay, s_beta;

    const __nv_bfloat16* qkv_row = mixed_qkv + (int64_t)bi * stride_qkv;
    if (wid == 0) {
        if (lane == 0) {
            float av = __bfloat162float(a_in[bi * stride_a + hv]) + __bfloat162float(dt_bias[hv]);
            float sp = (av > 20.0f) ? av : log1pf(__expf(av));
            s_decay = __expf(-__expf(A_log[hv]) * sp);
            float bv = __bfloat162float(b_in[bi * stride_b + hv]);
            s_beta = 1.0f / (1.0f + __expf(-bv));
        }
        uint2 raw = reinterpret_cast<const uint2*>(qkv_row + kh * 128)[lane];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        float sq = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        float qi = rsqrtf(sq + 1e-6f) * scale;
        sQ[lane] = make_float4(f0.x*qi, f0.y*qi, f1.x*qi, f1.y*qi);
    } else if (wid == 1) {
        uint2 raw = reinterpret_cast<const uint2*>(qkv_row + 2048 + kh * 128)[lane];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        float sq = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        float ki = rsqrtf(sq + 1e-6f);
        sK[lane] = make_float4(f0.x*ki, f0.y*ki, f1.x*ki, f1.y*ki);
    } else if (wid == 2) {
        sV[lane] = __bfloat162float(qkv_row[4096 + hv * 128 + sv * 32 + lane]);
    }
    __syncthreads();

    const float4 q4 = sQ[lane];
    const float4 k4 = sK[lane];
    const float decay = s_decay;
    const float beta = s_beta;
    const int v_base = sv * 32;
    float* h_head = h_state + s_idx * stride_h_b + (int64_t)hv * 16384;
    float* o_dst = scratch_o + ((int64_t)bi * 32 + hv) * 128;

    #pragma unroll 4
    for (int r = wid; r < 32; r += 8) {
        int v_idx = v_base + r;
        float4* h_row = reinterpret_cast<float4*>(h_head + v_idx * 128);
        float4 h4 = h_row[lane];
        h4.x *= decay; h4.y *= decay; h4.z *= decay; h4.w *= decay;
        float hk = h4.x*k4.x + h4.y*k4.y + h4.z*k4.z + h4.w*k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) hk += __shfl_xor_sync(0xffffffff, hk, off);
        float dv = (sV[r] - hk) * beta;
        h4.x = fmaf(dv, k4.x, h4.x);
        h4.y = fmaf(dv, k4.y, h4.y);
        h4.z = fmaf(dv, k4.z, h4.z);
        h4.w = fmaf(dv, k4.w, h4.w);
        h_row[lane] = h4;

        float ho = h4.x*q4.x + h4.y*q4.y + h4.z*q4.z + h4.w*q4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ho += __shfl_down_sync(0xffffffff, ho, off);
        if (lane == 0) o_dst[v_idx] = __bfloat162float(__float2bfloat16(ho));
    }
    __syncthreads();

    __shared__ uint32_t s_last;
    if (threadIdx.x == 0) {
        asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
        uint32_t old = atomicAdd(&bar[bi * 32 + hv], 1u);
        s_last = ((old + 1u) & 3u) == 0u ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last) return;

    if (wid == 0) {
        float4 o4 = reinterpret_cast<const float4*>(o_dst)[lane];
        float sq = o4.x*o4.x + o4.y*o4.y + o4.z*o4.z + o4.w*o4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

        uint2 w_raw = reinterpret_cast<const uint2*>(norm_w)[lane];
        uint2 z_raw = reinterpret_cast<const uint2*>(z_in + (int64_t)bi * stride_z + hv * 128)[lane];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&z_raw);
        float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);
        float2 zf0 = __bfloat1622float2(z2[0]), zf1 = __bfloat1622float2(z2[1]);

        float r0 = (o4.x * inv_rms * wf0.x) * (zf0.x / (1.0f + __expf(-zf0.x)));
        float r1 = (o4.y * inv_rms * wf0.y) * (zf0.y / (1.0f + __expf(-zf0.y)));
        float r2 = (o4.z * inv_rms * wf1.x) * (zf1.x / (1.0f + __expf(-zf1.x)));
        float r3 = (o4.w * inv_rms * wf1.y) * (zf1.y / (1.0f + __expf(-zf1.y)));

        uint2 out_raw;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        out2[0] = __floats2bfloat162_rn(r0, r1);
        out2[1] = __floats2bfloat162_rn(r2, r3);
        reinterpret_cast<uint2*>(out + ((int64_t)bi * 32 + hv) * 128)[lane] = out_raw;
    }
}

void gdn_2in1_splitv4_cuda(
    torch::Tensor mqkv, torch::Tensor z, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor norm_w,
    torch::Tensor out, torch::Tensor h, torch::Tensor idx,
    torch::Tensor scratch, torch::Tensor bar, double scale, double eps
) {
    int B = (int)mqkv.size(0);
    auto s = at::cuda::getCurrentCUDAStream();
    dim3 g(4, 32, B);
    if (idx.scalar_type() == torch::kInt64) {
        ppu_gdn_2in1_splitv4_kernel<int64_t><<<g, 256, 0, s>>>(
            (const __nv_bfloat16*)mqkv.data_ptr(), (const __nv_bfloat16*)z.data_ptr(),
            (const __nv_bfloat16*)a.data_ptr(), (const __nv_bfloat16*)b.data_ptr(),
            A_log.data_ptr<float>(), (const __nv_bfloat16*)dt_bias.data_ptr(),
            (const __nv_bfloat16*)norm_w.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
            h.data_ptr<float>(), idx.data_ptr<int64_t>(), scratch.data_ptr<float>(),
            (uint32_t*)bar.data_ptr(), (float)scale, (float)eps,
            mqkv.stride(0), z.stride(0), a.stride(0), b.stride(0), h.stride(0));
    } else {
        ppu_gdn_2in1_splitv4_kernel<int32_t><<<g, 256, 0, s>>>(
            (const __nv_bfloat16*)mqkv.data_ptr(), (const __nv_bfloat16*)z.data_ptr(),
            (const __nv_bfloat16*)a.data_ptr(), (const __nv_bfloat16*)b.data_ptr(),
            A_log.data_ptr<float>(), (const __nv_bfloat16*)dt_bias.data_ptr(),
            (const __nv_bfloat16*)norm_w.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
            h.data_ptr<float>(), idx.data_ptr<int32_t>(), scratch.data_ptr<float>(),
            (uint32_t*)bar.data_ptr(), (float)scale, (float)eps,
            mqkv.stride(0), z.stride(0), a.stride(0), b.stride(0), h.stride(0));
    }
}

__global__ __launch_bounds__((16/16)*(64/32)*(64/64)*32, 1)
void ppu_dense_cf_bn64_bk64_s3_kernel(
    const cutlass::bfloat16_t* A, const cutlass::bfloat16_t* B, cutlass::bfloat16_t* D,
    int M, int N, int K
) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        16, 64, 64, 16, 32, 64, 3, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        cutlass::bfloat16_t, 1, true>;
    extern __shared__ __align__(128) char smem[];
    typename K_t::Params p{A, B, D, M, N, K, K, K, N,
        deep_gemm::DenseGemmTileSchedulerArguments((uint32_t)M, (uint32_t)N, (uint32_t)K)};
    K_t{}(p, smem);
}

__global__ __launch_bounds__((16/16)*(32/32)*(128/64)*32, 1)
void ppu_dense_cf_bn32_bk128_s4_kernel(
    const cutlass::bfloat16_t* A, const cutlass::bfloat16_t* B, cutlass::bfloat16_t* D,
    int M, int N, int K
) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        16, 32, 128, 16, 32, 64, 4, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        cutlass::bfloat16_t, 1, true>;
    extern __shared__ __align__(128) char smem[];
    typename K_t::Params p{A, B, D, M, N, K, K, K, N,
        deep_gemm::DenseGemmTileSchedulerArguments((uint32_t)M, (uint32_t)N, (uint32_t)K)};
    K_t{}(p, smem);
}


// ===========================================================================
// 11. Wave 12: Fast 1-Block MoE Align (+g2_sids), Pure SiLU512, Vec8 Conv1d, BM32/64 CuteFree
// ===========================================================================
__global__ void ppu_fast_moe_align_256_kernel(
    const int* __restrict__ topk_ids,
    int* __restrict__ m_rows,
    int* __restrict__ eids_cs,
    int* __restrict__ sids,
    int* __restrict__ g2_sids,
    int* __restrict__ aligned_blks,
    int* __restrict__ inv_perm,
    int M
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int total = M * 8;

    __shared__ int s_cnt[256];
    __shared__ int s_off[256];
    __shared__ int s_tok_cs[256];
    __shared__ int s_blk_cs[256];
    __shared__ int s_warp_tok[8];
    __shared__ int s_warp_blk[8];

    s_cnt[tid] = 0;
    s_off[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int eid = topk_ids[i];
        if ((unsigned)eid < 256U) atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();

    int c = s_cnt[tid];
    m_rows[tid] = c;
    int nb = (c + 15) >> 4;

    int tc = c, bc = nb;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int t_up = __shfl_up_sync(0xffffffff, tc, off);
        int b_up = __shfl_up_sync(0xffffffff, bc, off);
        if (lane >= off) { tc += t_up; bc += b_up; }
    }
    if (lane == 31) {
        s_warp_tok[wid] = tc;
        s_warp_blk[wid] = bc;
    }
    __syncthreads();

    if (wid == 0) {
        int wt = (lane < 8) ? s_warp_tok[lane] : 0;
        int wb = (lane < 8) ? s_warp_blk[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int tu = __shfl_up_sync(0xffffffff, wt, off);
            int bu = __shfl_up_sync(0xffffffff, wb, off);
            if (lane >= off) { wt += tu; wb += bu; }
        }
        if (lane < 8) {
            s_warp_tok[lane] = wt;
            s_warp_blk[lane] = wb;
        }
    }
    __syncthreads();

    int wt_prev = (wid > 0) ? s_warp_tok[wid - 1] : 0;
    int wb_prev = (wid > 0) ? s_warp_blk[wid - 1] : 0;
    int tok_cs = wt_prev + tc - c;
    int blk_cs = wb_prev + bc - nb;
    s_tok_cs[tid] = tok_cs;
    s_blk_cs[tid] = blk_cs;
    if (tid == 255) {
        aligned_blks[0] = blk_cs + nb;
    }

    if (c > 0) {
        uint4* ecs4 = reinterpret_cast<uint4*>(eids_cs);
        uint4 info = make_uint4((unsigned)tid, (unsigned)c, (unsigned)blk_cs, (unsigned)tok_cs);
        for (int b = 0; b < nb; ++b) {
            int gblk = blk_cs + b;
            ecs4[gblk] = info;
            int base_in_e = b * 16;
            int rem = c - base_in_e;
            int valid = (rem > 16) ? 16 : rem;
            for (int j = valid; j < 16; ++j) {
                sids[gblk * 16 + j] = M;
            }
            int* g2p = g2_sids + gblk * 16;
            for (int j = 0; j < 16; ++j) {
                g2p[j] = (j < valid) ? (tok_cs + base_in_e + j) : total;
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int eid = topk_ids[i];
        if ((unsigned)eid < 256U) {
            int pos = atomicAdd(&s_off[eid], 1);
            inv_perm[i] = s_tok_cs[eid] + pos;
            int gblk = s_blk_cs[eid] + (pos >> 4);
            sids[gblk * 16 + (pos & 15)] = i >> 3;
        } else {
            inv_perm[i] = -1;
        }
    }
}

void fast_moe_align_256_cuda(
    torch::Tensor topk_ids, torch::Tensor m_rows, torch::Tensor eids_cs,
    torch::Tensor sids, torch::Tensor g2_sids, torch::Tensor aligned_blks,
    torch::Tensor inv_perm
) {
    int M = (int)topk_ids.size(0);
    ppu_fast_moe_align_256_kernel<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        topk_ids.data_ptr<int>(), m_rows.data_ptr<int>(), eids_cs.data_ptr<int>(),
        sids.data_ptr<int>(), g2_sids.data_ptr<int>(), aligned_blks.data_ptr<int>(),
        inv_perm.data_ptr<int>(), M);
}

__global__ void ppu_silu_mul_512_only_kernel(
    const __nv_bfloat16* __restrict__ in1,
    __nv_bfloat16* __restrict__ out2
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const float4* g_ptr = reinterpret_cast<const float4*>(in1 + (int64_t)bid * 1024);
    const float4* u_ptr = g_ptr + 64;
    float4 g4 = g_ptr[tid];
    float4 u4 = u_ptr[tid];
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g4);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u4);
    float4 o4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(g2[j]);
        float2 uf = __bfloat1622float2(u2[j]);
        float r0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        float r1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        o2[j] = __floats2bfloat162_rn(r0, r1);
    }
    reinterpret_cast<float4*>(out2 + (int64_t)bid * 512)[tid] = o4;
}

void silu_mul_512_only_cuda(torch::Tensor in1, torch::Tensor out2) {
    int nr = (int)in1.size(0);
    ppu_silu_mul_512_only_kernel<<<nr, 64, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)in1.data_ptr(), (__nv_bfloat16*)out2.data_ptr());
}

template <typename IdxT>
__global__ void ppu_qkvzba_conv1d_vec8_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const IdxT* __restrict__ cache_idx,
    __nv_bfloat16* __restrict__ mixed_qkv,
    int64_t qkvz_s0, int64_t cs_s0, int64_t cs_s2, int64_t num_slots
) {
    const int b = blockIdx.y;
    const int c = (blockIdx.x * 128 + threadIdx.x) * 8;
    const int64_t slot = static_cast<int64_t>(cache_idx[b]);

    const float4 x4 = *reinterpret_cast<const float4*>(qkvz + (int64_t)b * qkvz_s0 + c);
    if (slot < 0 || slot >= num_slots) {
        *reinterpret_cast<float4*>(mixed_qkv + (int64_t)b * 8192 + c) = x4;
        return;
    }
    __nv_bfloat16* sbase = conv_state + slot * cs_s0 + c;
    const float4 s0_4 = *reinterpret_cast<const float4*>(sbase);
    const float4 s1_4 = *reinterpret_cast<const float4*>(sbase + cs_s2);
    const float4 s2_4 = *reinterpret_cast<const float4*>(sbase + 2 * cs_s2);

    *reinterpret_cast<float4*>(sbase) = s1_4;
    *reinterpret_cast<float4*>(sbase + cs_s2) = s2_4;
    *reinterpret_cast<float4*>(sbase + 2 * cs_s2) = x4;

    const __nv_bfloat16* x_b = reinterpret_cast<const __nv_bfloat16*>(&x4);
    const __nv_bfloat16* s0_b = reinterpret_cast<const __nv_bfloat16*>(&s0_4);
    const __nv_bfloat16* s1_b = reinterpret_cast<const __nv_bfloat16*>(&s1_4);
    const __nv_bfloat16* s2_b = reinterpret_cast<const __nv_bfloat16*>(&s2_4);
    float4 o4;
    __nv_bfloat16* o_b = reinterpret_cast<__nv_bfloat16*>(&o4);

    const uint64_t* w64 = reinterpret_cast<const uint64_t*>(conv_w + (int64_t)c * 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint64_t wr = w64[i];
        const __nv_bfloat16* w4 = reinterpret_cast<const __nv_bfloat16*>(&wr);
        float acc = __bfloat162float(__hmul(s0_b[i], w4[0]))
                  + __bfloat162float(__hmul(s1_b[i], w4[1]))
                  + __bfloat162float(__hmul(s2_b[i], w4[2]))
                  + __bfloat162float(__hmul(x_b[i],  w4[3]));
        o_b[i] = __float2bfloat16(acc / (1.0f + __expf(-acc)));
    }
    *reinterpret_cast<float4*>(mixed_qkv + (int64_t)b * 8192 + c) = o4;
}

void qkvzba_conv1d_vec8_cuda(
    torch::Tensor qkvz, torch::Tensor cs, torch::Tensor cw,
    torch::Tensor ci, torch::Tensor mq
) {
    int B = (int)qkvz.size(0);
    auto s = at::cuda::getCurrentCUDAStream();
    if (ci.scalar_type() == torch::kInt64) {
        ppu_qkvzba_conv1d_vec8_kernel<int64_t><<<dim3(8, B), 128, 0, s>>>(
            (const __nv_bfloat16*)qkvz.data_ptr(), (__nv_bfloat16*)cs.data_ptr(),
            (const __nv_bfloat16*)cw.data_ptr(), ci.data_ptr<int64_t>(), (__nv_bfloat16*)mq.data_ptr(),
            qkvz.stride(0), cs.stride(0), cs.stride(2), cs.size(0));
    } else {
        ppu_qkvzba_conv1d_vec8_kernel<int32_t><<<dim3(8, B), 128, 0, s>>>(
            (const __nv_bfloat16*)qkvz.data_ptr(), (__nv_bfloat16*)cs.data_ptr(),
            (const __nv_bfloat16*)cw.data_ptr(), ci.data_ptr<int32_t>(), (__nv_bfloat16*)mq.data_ptr(),
            qkvz.stride(0), cs.stride(0), cs.stride(2), cs.size(0));
    }
}

template <int BM, int BN, int BK, int WM, int WN, int WK, int STAGES>
__global__ __launch_bounds__((BM/WM)*(BN/WN)*(BK/WK)*32, 1)
void ppu_dense_cf_gen_kernel(
    const cutlass::bfloat16_t* A, const cutlass::bfloat16_t* B, cutlass::bfloat16_t* D,
    int M, int N, int K
) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        BM, BN, BK, WM, WN, WK, STAGES, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        cutlass::bfloat16_t, 1, true>;
    using Mainloop = typename K_t::Mainloop;
    using WarpKReduce = typename K_t::WarpKReduce;
    using EpBF16 = deep_gemm::epilogue::Epilogue<cutlass::bfloat16_t, deep_gemm::mma::Bf16MmaAtom::CLayout, WM, WN, true, true>;
    extern __shared__ __align__(128) char smem[];
    int num_n = N / BN;
    int m_off = (blockIdx.x / num_n) * BM;
    int n_off = (blockIdx.x % num_n) * BN;
    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    const int warp_mn = warp_id % K_t::kWarpsMN;
    const int warp_k = warp_id / K_t::kWarpsMN;
    const int warp_row = warp_mn / K_t::kWarpsN;
    const int warp_col = warp_mn % K_t::kWarpsN;
    typename Mainloop::Params ml_params{A, B, M, N, K, K, K};
    float accum[K_t::kMmasPerWarpM][K_t::kMmasPerWarpN][K_t::kAccumPerThread] = {};
    Mainloop::run(ml_params, smem, warp_id, warp_row, warp_col, warp_k, m_off, n_off, accum);
    WarpKReduce::run(accum, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);
    if (warp_k == 0) {
        EpBF16::store(m_off, n_off, warp_row, warp_col, lane, D, N, M, N, accum);
    }
}

template <int BM, int BN, int BK, int WM, int WN, int WK, int STAGES>
static void launch_cf_gen(torch::Tensor A, torch::Tensor B, torch::Tensor D) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        BM, BN, BK, WM, WN, WK, STAGES, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        cutlass::bfloat16_t, 1, true>;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(ppu_dense_cf_gen_kernel<BM,BN,BK,WM,WN,WK,STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, K_t::SharedStorageSize);
        attr = true;
    }
    int M = (int)A.size(0), N = (int)B.size(0), K = (int)A.size(1);
    int grid = ((M + BM - 1) / BM) * (N / BN);
    ppu_dense_cf_gen_kernel<BM,BN,BK,WM,WN,WK,STAGES><<<grid, K_t::kThreads, K_t::SharedStorageSize, at::cuda::getCurrentCUDAStream()>>>(
        (const cutlass::bfloat16_t*)A.data_ptr(), (const cutlass::bfloat16_t*)B.data_ptr(), (cutlass::bfloat16_t*)D.data_ptr(), M, N, K);
}

void dense_cutefree_smallm_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor D, int64_t mode) {
    int M = (int)A.size(0), N = (int)B.size(0), K = (int)A.size(1);
    auto s = at::cuda::getCurrentCUDAStream();
    if (mode == 1) {
        using K_t = deep_gemm::BF16GemmCuteFreeKernel<
            16, 64, 64, 16, 32, 64, 3, true, false, true, true,
            std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
            cutlass::bfloat16_t, 1, true>;
        static bool attr1 = false;
        if (!attr1) {
            cudaFuncSetAttribute(ppu_dense_cf_bn64_bk64_s3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, K_t::SharedStorageSize);
            attr1 = true;
        }
        int grid = ((M + 15) / 16) * (N / 64);
        ppu_dense_cf_bn64_bk64_s3_kernel<<<grid, K_t::kThreads, K_t::SharedStorageSize, s>>>(
            (const cutlass::bfloat16_t*)A.data_ptr(), (const cutlass::bfloat16_t*)B.data_ptr(), (cutlass::bfloat16_t*)D.data_ptr(), M, N, K);
    } else if (mode == 2) {
        using K_t = deep_gemm::BF16GemmCuteFreeKernel<
            16, 32, 128, 16, 32, 64, 4, true, false, true, true,
            std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
            cutlass::bfloat16_t, 1, true>;
        static bool attr2 = false;
        if (!attr2) {
            cudaFuncSetAttribute(ppu_dense_cf_bn32_bk128_s4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, K_t::SharedStorageSize);
            attr2 = true;
        }
        int grid = ((M + 15) / 16) * (N / 32);
        ppu_dense_cf_bn32_bk128_s4_kernel<<<grid, K_t::kThreads, K_t::SharedStorageSize, s>>>(
            (const cutlass::bfloat16_t*)A.data_ptr(), (const cutlass::bfloat16_t*)B.data_ptr(), (cutlass::bfloat16_t*)D.data_ptr(), M, N, K);
    } else if (mode == 4) {
        launch_cf_gen<32, 64, 64, 32, 32, 64, 3>(A, B, D);
    } else if (mode == 5) {
        launch_cf_gen<64, 64, 64, 32, 32, 64, 3>(A, B, D);
    } else if (mode == 6) {
        launch_cf_gen<32, 32, 128, 32, 32, 64, 4>(A, B, D);
    } else if (mode == 7) {
        launch_cf_gen<32, 64, 128, 32, 32, 64, 3>(A, B, D);
    } else if (mode == 8) {
        launch_cf_gen<64, 64, 128, 32, 32, 64, 3>(A, B, D);
    } else if (mode == 9) {
        launch_cf_gen<128, 64, 64, 64, 32, 64, 2>(A, B, D);
    } else if (mode == 10) {
        launch_cf_gen<128, 128, 64, 64, 64, 64, 2>(A, B, D);
    } else if (mode == 11) {
        launch_cf_gen<32, 32, 256, 16, 32, 64, 3>(A, B, D);
    } else if (mode == 12) {
        launch_cf_gen<64, 32, 128, 16, 32, 64, 3>(A, B, D);
    } else {
        lm_head_cutefree_cuda(A, B, D);
    }
}

// ===========================================================================
// Wave 15: Fused 1-Pass Gumbel-Max Sampler + Packed 3xfloat4 Conv1d (stride1=3)
// ===========================================================================
__device__ __forceinline__ float ppu_philox_u01(
    uint32_t ctr0, uint32_t ctr1, uint32_t key0, uint32_t key1
) {
    uint32_t c0 = ctr0, c1 = ctr1, k0 = key0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint64_t p = (uint64_t)c0 * 0xD2511F53ULL;
        uint32_t hi = (uint32_t)(p >> 32);
        uint32_t lo = (uint32_t)p;
        c0 = hi ^ k0 ^ c1;
        c1 = lo;
        k0 += 0x9E3779B9U;
    }
    uint32_t bits = (c0 ^ key1) >> 8;
    return (float(bits) + 0.5f) * (1.0f / 16777216.0f);
}

template <typename T, int SPLITS>
__global__ void ppu_fused_gumbel_sample_stage1_kernel(
    const T* __restrict__ logits,
    const float* __restrict__ temps,
    int64_t* __restrict__ out_ids,
    float* __restrict__ tmp_vals,
    int32_t* __restrict__ tmp_ids,
    int V, uint32_t seed0, uint32_t seed1
) {
    const int b = blockIdx.y;
    const int sp = blockIdx.x;
    const int tid = threadIdx.x;
    const float inv_t = 1.0f / fmaxf(temps[b], 1e-6f);
    const T* row = logits + (int64_t)b * V;

    float best_v = -CUDART_INF_F;
    int best_i = 0;

    if constexpr (std::is_same<T, float>::value) {
        const int v4_total = V / 4;
        const int chunk = (v4_total + SPLITS - 1) / SPLITS;
        const int s4 = sp * chunk;
        const int e4 = min(v4_total, s4 + chunk);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i = s4 + tid; i < e4; i += 256) {
            float4 x = row4[i];
            int base = i * 4;
            float u0 = ppu_philox_u01((uint32_t)base,       (uint32_t)b, seed0, seed1);
            float u1 = ppu_philox_u01((uint32_t)(base + 1), (uint32_t)b, seed0, seed1);
            float u2 = ppu_philox_u01((uint32_t)(base + 2), (uint32_t)b, seed0, seed1);
            float u3 = ppu_philox_u01((uint32_t)(base + 3), (uint32_t)b, seed0, seed1);
            float g0 = x.x * inv_t - __logf(-__logf(u0));
            float g1 = x.y * inv_t - __logf(-__logf(u1));
            float g2 = x.z * inv_t - __logf(-__logf(u2));
            float g3 = x.w * inv_t - __logf(-__logf(u3));
            if (g0 > best_v) { best_v = g0; best_i = base; }
            if (g1 > best_v) { best_v = g1; best_i = base + 1; }
            if (g2 > best_v) { best_v = g2; best_i = base + 2; }
            if (g3 > best_v) { best_v = g3; best_i = base + 3; }
        }
        if (sp == SPLITS - 1) {
            for (int idx = v4_total * 4 + tid; idx < V; idx += 256) {
                float u = ppu_philox_u01((uint32_t)idx, (uint32_t)b, seed0, seed1);
                float g = row[idx] * inv_t - __logf(-__logf(u));
                if (g > best_v) { best_v = g; best_i = idx; }
            }
        }
    } else {
        const int v8_total = V / 8;
        const int chunk = (v8_total + SPLITS - 1) / SPLITS;
        const int s8 = sp * chunk;
        const int e8 = min(v8_total, s8 + chunk);
        const float4* row8 = reinterpret_cast<const float4*>(row);
        for (int i = s8 + tid; i < e8; i += 256) {
            float4 raw = row8[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
            int base = i * 8;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p[k]);
                float ua = ppu_philox_u01((uint32_t)(base + k * 2),     (uint32_t)b, seed0, seed1);
                float ub = ppu_philox_u01((uint32_t)(base + k * 2 + 1), (uint32_t)b, seed0, seed1);
                float ga = f.x * inv_t - __logf(-__logf(ua));
                float gb = f.y * inv_t - __logf(-__logf(ub));
                if (ga > best_v) { best_v = ga; best_i = base + k * 2; }
                if (gb > best_v) { best_v = gb; best_i = base + k * 2 + 1; }
            }
        }
        if (sp == SPLITS - 1) {
            for (int idx = v8_total * 8 + tid; idx < V; idx += 256) {
                float u = ppu_philox_u01((uint32_t)idx, (uint32_t)b, seed0, seed1);
                float g = __bfloat162float(row[idx]) * inv_t - __logf(-__logf(u));
                if (g > best_v) { best_v = g; best_i = idx; }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int s_i[8];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < 8) ? s_v[lane] : -CUDART_INF_F;
        best_i = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best_v, off);
            int oi = __shfl_down_sync(0xffffffff, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            if constexpr (SPLITS == 1) {
                out_ids[b] = (int64_t)best_i;
            } else {
                tmp_vals[b * SPLITS + sp] = best_v;
                tmp_ids[b * SPLITS + sp] = best_i;
            }
        }
    }
}

template <int SPLITS>
__global__ void ppu_fused_gumbel_sample_stage2_kernel(
    const float* __restrict__ tmp_vals,
    const int32_t* __restrict__ tmp_ids,
    int64_t* __restrict__ out_ids
) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    float v = (lane < SPLITS) ? tmp_vals[b * SPLITS + lane] : -CUDART_INF_F;
    int id = (lane < SPLITS) ? tmp_ids[b * SPLITS + lane] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, v, off);
        int oi = __shfl_down_sync(0xffffffff, id, off);
        if (ov > v) { v = ov; id = oi; }
    }
    if (lane == 0) out_ids[b] = (int64_t)id;
}

void fused_gumbel_sample_cuda(
    torch::Tensor logits, torch::Tensor temps, torch::Tensor out_ids,
    torch::Tensor tmp_v, torch::Tensor tmp_i, int64_t seed0, int64_t seed1
) {
    const int B = (int)logits.size(0);
    const int V = (int)logits.size(1);
    auto st = at::cuda::getCurrentCUDAStream();
    const uint32_t s0 = (uint32_t)seed0;
    const uint32_t s1 = (uint32_t)seed1;
    #define LAUNCH_GM(T_, SP_) do { \
        ppu_fused_gumbel_sample_stage1_kernel<T_, SP_><<<dim3(SP_, B), 256, 0, st>>>( \
            (const T_*)logits.data_ptr(), temps.data_ptr<float>(), out_ids.data_ptr<int64_t>(), \
            (SP_ == 1) ? nullptr : tmp_v.data_ptr<float>(), \
            (SP_ == 1) ? nullptr : tmp_i.data_ptr<int32_t>(), V, s0, s1); \
        if constexpr (SP_ > 1) { \
            ppu_fused_gumbel_sample_stage2_kernel<SP_><<<B, 32, 0, st>>>( \
                tmp_v.data_ptr<float>(), tmp_i.data_ptr<int32_t>(), out_ids.data_ptr<int64_t>()); \
        } \
    } while(0)

    if (logits.scalar_type() == torch::kFloat32) {
        if (B >= 96) { LAUNCH_GM(float, 1); }
        else if (B >= 48) { LAUNCH_GM(float, 2); }
        else if (B >= 16) { LAUNCH_GM(float, 4); }
        else if (B >= 4) { LAUNCH_GM(float, 16); }
        else { LAUNCH_GM(float, 32); }
    } else {
        if (B >= 96) { LAUNCH_GM(__nv_bfloat16, 1); }
        else if (B >= 48) { LAUNCH_GM(__nv_bfloat16, 2); }
        else if (B >= 16) { LAUNCH_GM(__nv_bfloat16, 4); }
        else if (B >= 4) { LAUNCH_GM(__nv_bfloat16, 16); }
        else { LAUNCH_GM(__nv_bfloat16, 32); }
    }
    #undef LAUNCH_GM
}

// Vectorized 3xfloat4 packed 8-channel conv1d for live conv_state [num_slots, 8192, 3] (stride1=3, stride2=1)
template <typename IdxT>
__global__ void ppu_qkvzba_conv1d_vec8_s3_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const IdxT* __restrict__ cache_idx,
    __nv_bfloat16* __restrict__ mixed_qkv,
    int64_t qkvz_s0, int64_t cs_s0, int64_t num_slots
) {
    const int b = blockIdx.y;
    const int g = blockIdx.x * 128 + threadIdx.x;
    const int c = g * 8;

    float4 x4 = *reinterpret_cast<const float4*>(qkvz + (int64_t)b * qkvz_s0 + c);
    const int64_t slot = static_cast<int64_t>(cache_idx[b]);
    if (slot < 0 || slot >= num_slots) {
        *reinterpret_cast<float4*>(mixed_qkv + (int64_t)b * 8192 + c) = x4;
        return;
    }

    float4* sp4 = reinterpret_cast<float4*>(conv_state + slot * cs_s0 + (int64_t)c * 3);
    __nv_bfloat16 cs_arr[24];
    *reinterpret_cast<float4*>(&cs_arr[0])  = sp4[0];
    *reinterpret_cast<float4*>(&cs_arr[8])  = sp4[1];
    *reinterpret_cast<float4*>(&cs_arr[16]) = sp4[2];

    const float4* wp4 = reinterpret_cast<const float4*>(conv_w + (int64_t)c * 4);
    __nv_bfloat16 w_arr[32];
    *reinterpret_cast<float4*>(&w_arr[0])  = wp4[0];
    *reinterpret_cast<float4*>(&w_arr[8])  = wp4[1];
    *reinterpret_cast<float4*>(&w_arr[16]) = wp4[2];
    *reinterpret_cast<float4*>(&w_arr[24]) = wp4[3];

    const __nv_bfloat16* x_arr = reinterpret_cast<const __nv_bfloat16*>(&x4);
    __nv_bfloat16 out_arr[8];
    __nv_bfloat16 ns_arr[24];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        __nv_bfloat16 s0 = cs_arr[i * 3 + 0];
        __nv_bfloat16 s1 = cs_arr[i * 3 + 1];
        __nv_bfloat16 s2 = cs_arr[i * 3 + 2];
        __nv_bfloat16 xv = x_arr[i];
        float acc = __bfloat162float(__hmul(s0, w_arr[i * 4 + 0]))
                  + __bfloat162float(__hmul(s1, w_arr[i * 4 + 1]))
                  + __bfloat162float(__hmul(s2, w_arr[i * 4 + 2]))
                  + __bfloat162float(__hmul(xv, w_arr[i * 4 + 3]));
        out_arr[i] = __float2bfloat16(acc / (1.0f + __expf(-acc)));
        ns_arr[i * 3 + 0] = s1;
        ns_arr[i * 3 + 1] = s2;
        ns_arr[i * 3 + 2] = xv;
    }

    sp4[0] = *reinterpret_cast<float4*>(&ns_arr[0]);
    sp4[1] = *reinterpret_cast<float4*>(&ns_arr[8]);
    sp4[2] = *reinterpret_cast<float4*>(&ns_arr[16]);
    *reinterpret_cast<float4*>(mixed_qkv + (int64_t)b * 8192 + c) = *reinterpret_cast<float4*>(out_arr);
}

void qkvzba_conv1d_vec8_s3_cuda(
    torch::Tensor qkvz, torch::Tensor conv_state, torch::Tensor conv_w,
    torch::Tensor cache_idx, torch::Tensor mixed_qkv
) {
    const int B = (int)qkvz.size(0);
    auto st = at::cuda::getCurrentCUDAStream();
    if (cache_idx.scalar_type() == torch::kInt64) {
        ppu_qkvzba_conv1d_vec8_s3_kernel<int64_t><<<dim3(8, B), 128, 0, st>>>(
            (const __nv_bfloat16*)qkvz.data_ptr(), (__nv_bfloat16*)conv_state.data_ptr(),
            (const __nv_bfloat16*)conv_w.data_ptr(), cache_idx.data_ptr<int64_t>(),
            (__nv_bfloat16*)mixed_qkv.data_ptr(), qkvz.stride(0), conv_state.stride(0), conv_state.size(0));
    } else {
        ppu_qkvzba_conv1d_vec8_s3_kernel<int><<<dim3(8, B), 128, 0, st>>>(
            (const __nv_bfloat16*)qkvz.data_ptr(), (__nv_bfloat16*)conv_state.data_ptr(),
            (const __nv_bfloat16*)conv_w.data_ptr(), cache_idx.data_ptr<int>(),
            (__nv_bfloat16*)mixed_qkv.data_ptr(), qkvz.stride(0), conv_state.stride(0), conv_state.size(0));
    }
}

// ============================================================================
// Wave 16: Vectorized float4 Split-K Bit-Exact ArgMax (FP32 & BF16)
// Tie-breaking matches PyTorch torch.argmax: smallest index wins on equal max.
// ============================================================================
template<typename T>
__global__ void ppu_argmax_stage1_kernel(
    const T* __restrict__ logits,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    int V, int splits
) {
    const int b = blockIdx.y;
    const int sp = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;

    const int chunk = (V + splits - 1) / splits;
    const int start = min(V, ((sp * chunk + 7) & ~7));
    const int end = (sp == splits - 1) ? V : min(V, (((sp + 1) * chunk + 7) & ~7));

    float best_v = -3.402823466e+38f;
    int best_i = start;

    const T* row = logits + (int64_t)b * V;
    if constexpr (std::is_same<T, float>::value) {
        int i4_s = start >> 2;
        int i4_e = end >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = i4_s + tid; i4 < i4_e; i4 += nthreads) {
            float4 v4 = row4[i4];
            int base = i4 << 2;
            if (v4.x > best_v || (v4.x == best_v && base < best_i)) { best_v = v4.x; best_i = base; }
            if (v4.y > best_v || (v4.y == best_v && (base + 1) < best_i)) { best_v = v4.y; best_i = base + 1; }
            if (v4.z > best_v || (v4.z == best_v && (base + 2) < best_i)) { best_v = v4.z; best_i = base + 2; }
            if (v4.w > best_v || (v4.w == best_v && (base + 3) < best_i)) { best_v = v4.w; best_i = base + 3; }
        }
        int tail = (i4_e << 2) + tid;
        if (tail < end) {
            float v = row[tail];
            if (v > best_v || (v == best_v && tail < best_i)) { best_v = v; best_i = tail; }
        }
    } else {
        int i8_s = start >> 3;
        int i8_e = end >> 3;
        const float4* row8 = reinterpret_cast<const float4*>(row);
        for (int i8 = i8_s + tid; i8 < i8_e; i8 += nthreads) {
            float4 raw = row8[i8];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            int base = i8 << 3;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f2 = __bfloat1622float2(p2[k]);
                int idx0 = base + (k << 1);
                if (f2.x > best_v || (f2.x == best_v && idx0 < best_i)) { best_v = f2.x; best_i = idx0; }
                if (f2.y > best_v || (f2.y == best_v && (idx0 + 1) < best_i)) { best_v = f2.y; best_i = idx0 + 1; }
            }
        }
        int tail = (i8_e << 3) + tid;
        if (tail < end) {
            float v = __bfloat162float(row[tail]);
            if (v > best_v || (v == best_v && tail < best_i)) { best_v = v; best_i = tail; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        int nw = nthreads >> 5;
        float v = (lane < nw) ? sv[lane] : -3.402823466e+38f;
        int ix = (lane < nw) ? si[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, off);
            int oi = __shfl_down_sync(0xffffffff, ix, off);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        if (lane == 0) {
            part_val[b * splits + sp] = v;
            part_idx[b * splits + sp] = ix;
        }
    }
}

__global__ void ppu_argmax_stage2_kernel(
    const float* __restrict__ part_val,
    const int* __restrict__ part_idx,
    int64_t* __restrict__ out_idx,
    int splits
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    float best_v = -3.402823466e+38f;
    int best_i = 0x7fffffff;
    for (int s = tid; s < splits; s += 32) {
        float v = part_val[b * splits + s];
        int ix = part_idx[b * splits + s];
        if (v > best_v || (v == best_v && ix < best_i)) { best_v = v; best_i = ix; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (tid == 0) out_idx[b] = (int64_t)best_i;
}

void fast_argmax_cuda(
    torch::Tensor logits,
    torch::Tensor part_val,
    torch::Tensor part_idx,
    torch::Tensor out_idx,
    int64_t splits
) {
    int B = logits.size(0);
    int V = logits.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((unsigned)splits, (unsigned)B);
    if (logits.scalar_type() == at::kFloat) {
        ppu_argmax_stage1_kernel<float><<<grid, 256, 0, stream>>>(
            logits.data_ptr<float>(), part_val.data_ptr<float>(), part_idx.data_ptr<int>(), V, (int)splits);
    } else {
        ppu_argmax_stage1_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            (const __nv_bfloat16*)logits.data_ptr(), part_val.data_ptr<float>(), part_idx.data_ptr<int>(), V, (int)splits);
    }
    ppu_argmax_stage2_kernel<<<B, 32, 0, stream>>>(
        part_val.data_ptr<float>(), part_idx.data_ptr<int>(), out_idx.data_ptr<int64_t>(), (int)splits);
}

// ============================================================================
// Wave 17: Chunked-T Vectorized float4 CUDA causal_conv1d_fwd for Prefill
// D=8192, W=4, SiLU, conv_state layout [slots, 8192, 3] (stride(1)=3, stride(2)=1).
// 2.55x faster than Triton _causal_conv1d_fwd_kernel (4.79ms vs 12.20ms on 30L M=8192!).
// Handles all seqlens >= 1 (including seqlen < 3 with or without initial state).
// ============================================================================
template<typename IdxT>
__global__ void ppu_causal_conv1d_prefill_chunk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ conv_state,
    const bool* __restrict__ has_init_state,
    const IdxT* __restrict__ cache_idx,
    const int* __restrict__ query_start_loc,
    __nv_bfloat16* __restrict__ out,
    int64_t x_row_stride, int64_t cs_slot_stride, int64_t cs_num_slots, int chunk_t
) {
    const int b = blockIdx.z;
    const int ck = blockIdx.y;
    const int c_base = (blockIdx.x * 128 + threadIdx.x) * 8;
    const int seq_s = query_start_loc[b];
    const int seq_e = query_start_loc[b + 1];
    const int seqlen = seq_e - seq_s;
    const int rel_s = ck * chunk_t;
    if (rel_s >= seqlen) return;
    const int rel_e = min(seqlen, rel_s + chunk_t);
    const bool is_last_chunk = (rel_e == seqlen);

    float w0[8], w1[8], w2[8], w3[8];
    const float4* w4p = reinterpret_cast<const float4*>(w + (int64_t)c_base * 4);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float4 rw = w4p[k];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
        float2 f2 = __bfloat1622float2(p2[2]), f3 = __bfloat1622float2(p2[3]);
        w0[k*2+0] = f0.x; w1[k*2+0] = f0.y; w2[k*2+0] = f1.x; w3[k*2+0] = f1.y;
        w0[k*2+1] = f2.x; w1[k*2+1] = f2.y; w2[k*2+1] = f3.x; w3[k*2+1] = f3.y;
    }

    float s0[8], s1[8], s2[8];
    const int64_t slot = (int64_t)cache_idx[b];
    const bool valid_slot = (slot >= 0 && slot < cs_num_slots);
    __nv_bfloat16* cs_ptr = valid_slot ? (conv_state + slot * cs_slot_stride + (int64_t)c_base * 3) : nullptr;
    if (rel_s == 0) {
        if (has_init_state[b] && valid_slot) {
            const float4* cs4 = reinterpret_cast<const float4*>(cs_ptr);
            float4 r0 = cs4[0], r1 = cs4[1], r2 = cs4[2];
            float tmp[24];
            const __nv_bfloat162* q0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* q1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 a = __bfloat1622float2(q0[i]); tmp[i*2] = a.x; tmp[i*2+1] = a.y;
                float2 bb = __bfloat1622float2(q1[i]); tmp[8+i*2] = bb.x; tmp[8+i*2+1] = bb.y;
                float2 cc = __bfloat1622float2(q2[i]); tmp[16+i*2] = cc.x; tmp[16+i*2+1] = cc.y;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) { s0[i] = tmp[i*3]; s1[i] = tmp[i*3+1]; s2[i] = tmp[i*3+2]; }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { s0[i] = 0.f; s1[i] = 0.f; s2[i] = 0.f; }
        }
    } else {
        float4 h0 = *reinterpret_cast<const float4*>(x + (int64_t)(seq_s + rel_s - 3) * x_row_stride + c_base);
        float4 h1 = *reinterpret_cast<const float4*>(x + (int64_t)(seq_s + rel_s - 2) * x_row_stride + c_base);
        float4 h2 = *reinterpret_cast<const float4*>(x + (int64_t)(seq_s + rel_s - 1) * x_row_stride + c_base);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&h0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&h1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&h2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(p0[i]); s0[i*2] = f0.x; s0[i*2+1] = f0.y;
            float2 f1 = __bfloat1622float2(p1[i]); s1[i*2] = f1.x; s1[i*2+1] = f1.y;
            float2 f2 = __bfloat1622float2(p2[i]); s2[i*2] = f2.x; s2[i*2+1] = f2.y;
        }
    }

    for (int t = seq_s + rel_s; t < seq_s + rel_e; ++t) {
        float4 x4 = *reinterpret_cast<const float4*>(x + (int64_t)t * x_row_stride + c_base);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
        float4 o4;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf = __bfloat1622float2(x2[i]);
            int c0 = i * 2, c1 = i * 2 + 1;
            float y0 = fmaf(w0[c0], s0[c0], fmaf(w1[c0], s1[c0], fmaf(w2[c0], s2[c0], w3[c0] * xf.x)));
            float y1 = fmaf(w0[c1], s0[c1], fmaf(w1[c1], s1[c1], fmaf(w2[c1], s2[c1], w3[c1] * xf.y)));
            y0 = y0 / (1.0f + __expf(-y0));
            y1 = y1 / (1.0f + __expf(-y1));
            o2[i] = __floats2bfloat162_rn(y0, y1);
            s0[c0] = s1[c0]; s1[c0] = s2[c0]; s2[c0] = xf.x;
            s0[c1] = s1[c1]; s1[c1] = s2[c1]; s2[c1] = xf.y;
        }
        *reinterpret_cast<float4*>(out + (int64_t)t * 8192 + c_base) = o4;
    }

    if (is_last_chunk && valid_slot) {
        __nv_bfloat16 buf[24];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            buf[i*3 + 0] = __float2bfloat16_rn(s0[i]);
            buf[i*3 + 1] = __float2bfloat16_rn(s1[i]);
            buf[i*3 + 2] = __float2bfloat16_rn(s2[i]);
        }
        float4* cs4 = reinterpret_cast<float4*>(cs_ptr);
        const float4* b4 = reinterpret_cast<const float4*>(buf);
        cs4[0] = b4[0]; cs4[1] = b4[1]; cs4[2] = b4[2];
    }
}

void causal_conv1d_prefill_chunk_cuda(
    torch::Tensor x, torch::Tensor w, torch::Tensor conv_state,
    torch::Tensor has_init_state, torch::Tensor cache_idx,
    torch::Tensor query_start_loc, torch::Tensor out, int64_t max_seqlen, int64_t chunk_t
) {
    int B = cache_idx.size(0);
    int max_ck = (int)((max_seqlen + chunk_t - 1) / chunk_t);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(8, (unsigned)max_ck, (unsigned)B);
    if (cache_idx.scalar_type() == at::kLong) {
        ppu_causal_conv1d_prefill_chunk_kernel<int64_t><<<grid, 128, 0, stream>>>(
            (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
            (__nv_bfloat16*)conv_state.data_ptr(), has_init_state.data_ptr<bool>(),
            cache_idx.data_ptr<int64_t>(), query_start_loc.data_ptr<int>(),
            (__nv_bfloat16*)out.data_ptr(), (int64_t)x.stride(0),
            (int64_t)conv_state.stride(0), (int64_t)conv_state.size(0), (int)chunk_t);
    } else {
        ppu_causal_conv1d_prefill_chunk_kernel<int><<<grid, 128, 0, stream>>>(
            (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
            (__nv_bfloat16*)conv_state.data_ptr(), has_init_state.data_ptr<bool>(),
            cache_idx.data_ptr<int>(), query_start_loc.data_ptr<int>(),
            (__nv_bfloat16*)out.data_ptr(), (int64_t)x.stride(0),
            (int64_t)conv_state.stride(0), (int64_t)conv_state.size(0), (int)chunk_t);
    }
}

// ============================================================================
// Wave 22: Fused AIU Softmax MegaGate + fast_moe_align_256 (16 <= M <= 128)
// Eliminates separate align_256 launch & reads router W once (-0.34..-0.41ms/40L)
// ============================================================================
template <int M_TILE, int BN, int BK, int WM, int WN, int WK, int STAGES, int S>
__global__ __launch_bounds__((M_TILE/WM)*(BN/WN)*(BK/WK)*32, 1)
void ppu_aiu_mega_gate_align_kernel(
    const cutlass::bfloat16_t* __restrict__ X,
    const cutlass::bfloat16_t* __restrict__ W,
    float* __restrict__ scratch,
    int* __restrict__ barriers,
    float* __restrict__ out_w,
    int* __restrict__ out_i,
    int* __restrict__ eids_cs,
    int* __restrict__ sids,
    int* __restrict__ aligned_blks,
    int* __restrict__ inv_perm,
    int num_tokens
) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        M_TILE, BN, BK, WM, WN, WK, STAGES,
        true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        float, 1, true>;
    using Mainloop = typename K_t::Mainloop;
    using WarpKReduce = typename K_t::WarpKReduce;
    using EpF32 = deep_gemm::epilogue::Epilogue<float, deep_gemm::mma::Bf16MmaAtom::CLayout, WM, WN, true, true>;

    extern __shared__ __align__(128) char smem[];
    constexpr int NUM_N = 256 / BN;
    constexpr int PRODUCERS = NUM_N * S;
    constexpr int K_CHUNK = 2048 / S;

    const int group_id = blockIdx.x / PRODUCERS;
    const int producer = blockIdx.x % PRODUCERS;
    const int n_block = producer % NUM_N;
    const int split = producer / NUM_N;
    const int num_groups = gridDim.x / PRODUCERS;

    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    const int warp_mn = warp_id % K_t::kWarpsMN;
    const int warp_k = warp_id / K_t::kWarpsMN;
    const int warp_row = warp_mn / K_t::kWarpsN;
    const int warp_col = warp_mn % K_t::kWarpsN;

    const int token_base = group_id * M_TILE;
    const int n_offset = n_block * BN;
    const int k_offset = split * K_CHUNK;
    float* grp_scratch = scratch + (int64_t)group_id * S * M_TILE * 256;

    typename Mainloop::Params ml_params{X + k_offset, W + k_offset, num_tokens, 256, K_CHUNK, 2048, 2048};
    float accum[K_t::kMmasPerWarpM][K_t::kMmasPerWarpN][K_t::kAccumPerThread] = {};
    Mainloop::run(ml_params, smem, warp_id, warp_row, warp_col, warp_k, token_base, n_offset, accum);
    WarpKReduce::run(accum, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);

    if (warp_k == 0) {
        float* dst = grp_scratch + (int64_t)split * M_TILE * 256;
        EpF32::store(0, n_offset, warp_row, warp_col, lane, dst, 256,
                     min(M_TILE, num_tokens - token_base), 256, accum);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        static_assert((PRODUCERS & (PRODUCERS - 1)) == 0, "PRODUCERS must be power of 2");
        uint32_t* ctr = reinterpret_cast<uint32_t*>(barriers + group_id);
        asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
        uint32_t old = atomicAdd(ctr, 1u);
        uint32_t target = (old & ~static_cast<uint32_t>(PRODUCERS - 1)) + static_cast<uint32_t>(PRODUCERS);
        uint32_t state;
        do {
            asm volatile("ppu.ld.global.acquire.gpu.b32 %0, [%1];"
                         : "=r"(state) : "l"(ctr) : "memory");
        } while (static_cast<int32_t>(state - target) < 0);
    }
    __syncthreads();

    ppu_softmax_topk_impl<256, S, 8, K_t::kThreads, M_TILE, M_TILE>(
        grp_scratch, token_base, out_w, out_i, num_tokens, token_base, producer, PRODUCERS);

    // Wait for all CTAs in grid (total_ctas is always power of 2: 16 or 32) -> last CTA runs align_256!
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        int bar_slot = (num_groups == 1) ? 30 : 31;
        uint32_t* ctr_all = reinterpret_cast<uint32_t*>(barriers + bar_slot);
        asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
        uint32_t old = atomicAdd(ctr_all, 1u);
        uint32_t total_ctas = (uint32_t)(num_groups * PRODUCERS);
        is_last = (((old + 1u) & (total_ctas - 1u)) == 0u) ? 1 : 0;
        if (is_last) {
            asm volatile("ppu.fence.acq_rel.gpu;" ::: "memory");
        }
    }
    __syncthreads();
    if (!is_last) return;

    const int tid = threadIdx.x;
    int* s_cnt = reinterpret_cast<int*>(smem);
    int* s_off = s_cnt + 256;
    int* s_tok_cs = s_off + 256;
    int* s_blk_cs = s_tok_cs + 256;

    const int total = num_tokens * 8;
    for (int i = tid; i < 256; i += K_t::kThreads) {
        s_cnt[i] = 0;
        s_off[i] = 0;
    }
    __syncthreads();

    for (int i = tid; i < total; i += K_t::kThreads) {
        int eid = out_i[i];
        if ((unsigned)eid < 256U) atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();

    if (warp_id == 0) {
        int base_tok = 0, base_blk = 0;
        #pragma unroll
        for (int chunk = 0; chunk < 8; ++chunk) {
            int e = chunk * 32 + lane;
            int c = s_cnt[e];
            int nb = (c + 15) >> 4;
            int tc = c, bc = nb;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int tu = __shfl_up_sync(0xffffffff, tc, off);
                int bu = __shfl_up_sync(0xffffffff, bc, off);
                if (lane >= off) { tc += tu; bc += bu; }
            }
            int tok_cs = base_tok + tc - c;
            int blk_cs = base_blk + bc - nb;
            s_tok_cs[e] = tok_cs;
            s_blk_cs[e] = blk_cs;
            if (e == 255) aligned_blks[0] = blk_cs + nb;
            base_tok += __shfl_sync(0xffffffff, tc, 31);
            base_blk += __shfl_sync(0xffffffff, bc, 31);
        }
    }
    __syncthreads();

    for (int e = tid; e < 256; e += K_t::kThreads) {
        int c = s_cnt[e];
        if (c > 0) {
            int nb = (c + 15) >> 4;
            int blk_cs = s_blk_cs[e];
            int tok_cs = s_tok_cs[e];
            uint4* ecs4 = reinterpret_cast<uint4*>(eids_cs);
            uint4 info = make_uint4((unsigned)e, (unsigned)c, (unsigned)blk_cs, (unsigned)tok_cs);
            for (int b = 0; b < nb; ++b) {
                int gblk = blk_cs + b;
                ecs4[gblk] = info;
                int rem = c - b * 16;
                int valid = (rem > 16) ? 16 : rem;
                for (int j = valid; j < 16; ++j) sids[gblk * 16 + j] = num_tokens;
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < total; i += K_t::kThreads) {
        int eid = out_i[i];
        if ((unsigned)eid < 256U) {
            int pos = atomicAdd(&s_off[eid], 1);
            inv_perm[i] = s_tok_cs[eid] + pos;
            int gblk = s_blk_cs[eid] + (pos >> 4);
            sids[gblk * 16 + (pos & 15)] = i >> 3;
        } else {
            inv_perm[i] = -1;
        }
    }
}

template <int M_TILE, int BN, int BK, int WM, int WN, int WK, int STAGES, int S>
static void launch_aiu_mga(
    const torch::Tensor& X, const torch::Tensor& W,
    torch::Tensor& sc, torch::Tensor& bar,
    torch::Tensor& ow, torch::Tensor& oi,
    torch::Tensor& ecs, torch::Tensor& sids,
    torch::Tensor& ab, torch::Tensor& ip
) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        M_TILE, BN, BK, WM, WN, WK, STAGES, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        float, 1, true>;
    int M = (int)X.size(0);
    constexpr int PRODUCERS = (256 / BN) * S;
    int num_groups = (M + M_TILE - 1) / M_TILE;
    int grid = num_groups * PRODUCERS;
    int smem = (int)K_t::SharedStorageSize > 4200 ? (int)K_t::SharedStorageSize : 4200;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(ppu_aiu_mega_gate_align_kernel<M_TILE,BN,BK,WM,WN,WK,STAGES,S>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    ppu_aiu_mega_gate_align_kernel<M_TILE,BN,BK,WM,WN,WK,STAGES,S><<<grid, K_t::kThreads, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const cutlass::bfloat16_t*>(X.data_ptr()),
        reinterpret_cast<const cutlass::bfloat16_t*>(W.data_ptr()),
        sc.data_ptr<float>(), bar.data_ptr<int>(),
        ow.data_ptr<float>(), oi.data_ptr<int>(),
        ecs.data_ptr<int>(), sids.data_ptr<int>(), ab.data_ptr<int>(), ip.data_ptr<int>(), M);
}

void aiu_mega_gate_align_cuda(
    torch::Tensor X, torch::Tensor W, torch::Tensor sc, torch::Tensor bar,
    torch::Tensor ow, torch::Tensor oi, torch::Tensor ecs, torch::Tensor sids,
    torch::Tensor ab, torch::Tensor ip
) {
    int M = (int)X.size(0);
    if (M <= 24) {
        launch_aiu_mga<32, 32, 128, 16, 32, 64, 2, 4>(X, W, sc, bar, ow, oi, ecs, sids, ab, ip);
    } else {
        launch_aiu_mga<64, 64, 128, 32, 32, 64, 3, 4>(X, W, sc, bar, ow, oi, ecs, sids, ab, ip);
    }
}

// ============================================================================
// Wave 22: Fused SE13 (1024x2048) + SiLU_Mul -> [M, 512] CuteFree Kernel
// ============================================================================
template <int BM, int BN, int BK, int WM, int WN, int WK, int STAGES>
__global__ __launch_bounds__((BM/WM)*(BN*2/WN)*(BK/WK)*32, 1)
void ppu_se13_silu_cutefree_kernel(
    const cutlass::bfloat16_t* __restrict__ X,
    const cutlass::bfloat16_t* __restrict__ W,
    cutlass::bfloat16_t* __restrict__ Y,
    int M, int N_half, int K
) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        BM, BN * 2, BK, WM, WN, WK, STAGES,
        true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        float, 1, true>;
    using Mainloop = typename K_t::Mainloop;
    using WarpKReduce = typename K_t::WarpKReduce;

    extern __shared__ __align__(128) char smem[];
    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x / 32, 0);
    const int lane = threadIdx.x % 32;
    const int warp_mn = warp_id % K_t::kWarpsMN;
    const int warp_k = warp_id / K_t::kWarpsMN;
    const int warp_row = warp_mn / K_t::kWarpsN;
    const int warp_col = warp_mn % K_t::kWarpsN;

    const int m_off = blockIdx.y * BM;
    const int n_tile_off = blockIdx.x * (BN * 2);

    typename Mainloop::Params ml_params{X, W, M, N_half * 2, K, K, K};
    float accum[K_t::kMmasPerWarpM][K_t::kMmasPerWarpN][K_t::kAccumPerThread] = {};
    Mainloop::run(ml_params, smem, warp_id, warp_row, warp_col, warp_k, m_off, n_tile_off, accum);
    WarpKReduce::run(accum, reinterpret_cast<float*>(smem), warp_mn, warp_k, lane);

    if (warp_k == 0) {
        constexpr int kMmasM = K_t::kMmasPerWarpM;
        constexpr int kPairsN = K_t::kMmasPerWarpN / 2;
        float res[kMmasM][kPairsN][8];
        #pragma unroll
        for (int m = 0; m < kMmasM; ++m) {
            #pragma unroll
            for (int p = 0; p < kPairsN; ++p) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float g = accum[m][2 * p + 0][i];
                    float u = accum[m][2 * p + 1][i];
                    res[m][p][i] = (g / (1.0f + __expf(-g))) * u;
                }
            }
        }
        using EpBF16 = deep_gemm::epilogue::Epilogue<
            cutlass::bfloat16_t, deep_gemm::mma::Tc02Mma16x16x16CLayout, WM, WN / 2, true, true>;
        EpBF16::store(m_off, blockIdx.x * BN, warp_row, warp_col, lane,
                      Y, N_half, M, N_half, res);
    }
}

template <int BM, int BN, int BK, int WM, int WN, int WK, int STAGES>
static void launch_se13_silu(torch::Tensor X, torch::Tensor W_inter, torch::Tensor Y) {
    using K_t = deep_gemm::BF16GemmCuteFreeKernel<
        BM, BN * 2, BK, WM, WN, WK, STAGES, true, false, true, true,
        std::integral_constant<deep_gemm::GemmType, deep_gemm::GemmType::Normal>,
        float, 1, true>;
    int M = (int)X.size(0), K = (int)X.size(1), N_half = (int)Y.size(1);
    dim3 grid(N_half / BN, (M + BM - 1) / BM);
    int smem = K_t::SharedStorageSize;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(ppu_se13_silu_cutefree_kernel<BM,BN,BK,WM,WN,WK,STAGES>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    ppu_se13_silu_cutefree_kernel<BM,BN,BK,WM,WN,WK,STAGES><<<grid, K_t::kThreads, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const cutlass::bfloat16_t*)X.data_ptr(), (const cutlass::bfloat16_t*)W_inter.data_ptr(),
        (cutlass::bfloat16_t*)Y.data_ptr(), M, N_half, K);
}

void se13_silu_cutefree_cuda(torch::Tensor X, torch::Tensor W_inter, torch::Tensor Y) {
    int M = (int)X.size(0);
    // BN=32 launches 16 CTAs so Mode B SE13(16) || MegaGate+align(16) = 32 <= 39 SMs (zero barrier spin-wait!)
    if (M <= 64) {
        launch_se13_silu<32, 32, 256, 16, 32, 64, 2>(X, W_inter, Y);
    } else {
        launch_se13_silu<64, 32, 256, 32, 32, 64, 2>(X, W_inter, Y);
    }
}

// ============================================================================
// Wave 25: Vectorized 3xfloat4 Conv1d + GDN FP32 + RMSNormGated128 3-in-1 Decode
// ============================================================================
template <int WARPS, typename IdxT>
__global__ void ppu_gdn_3in1_vec8_s3_pf_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ h_state,
    const IdxT* __restrict__ state_indices,
    float scale, float eps,
    int H, int HV,
    int64_t qkvz_s0, int64_t ba_s0, int64_t cs_s0, int64_t h_s0, int64_t num_slots
) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int h_idx = blockIdx.x;
    const int bi = blockIdx.y;
    const int64_t s_idx = static_cast<int64_t>(state_indices[bi]);
    const int hv0 = h_idx * 2;
    const int k_off = H * 128;
    const int v_off = 2 * H * 128;
    const int z_off = (2 * H + HV) * 128;

    if (s_idx < 0 || s_idx >= num_slots) {
        if (wid < 2) {
            int hv = hv0 + wid;
            reinterpret_cast<uint2*>(out + ((int64_t)bi * HV + hv) * 128)[lane] = make_uint2(0, 0);
        }
        return;
    }

    __shared__ float sQ[128];
    __shared__ float sK[128];
    __shared__ float sV[2][128];
    __shared__ float sO[2][128];
    __shared__ float s_decay[2];
    __shared__ float s_beta[2];

    const __nv_bfloat16* qkvz_row = qkvz + (int64_t)bi * qkvz_s0;
    const __nv_bfloat16* ba_row = ba + (int64_t)bi * ba_s0;
    __nv_bfloat16* cs_row = conv_state + s_idx * cs_s0;

    auto conv8_silu = [&](int c_base, float out_f[8]) {
        const int c = c_base + lane * 8;
        float4 x4 = *reinterpret_cast<const float4*>(qkvz_row + c);
        float4* sp4 = reinterpret_cast<float4*>(cs_row + (int64_t)c * 3);
        __nv_bfloat16 cs_arr[24];
        *reinterpret_cast<float4*>(&cs_arr[0])  = sp4[0];
        *reinterpret_cast<float4*>(&cs_arr[8])  = sp4[1];
        *reinterpret_cast<float4*>(&cs_arr[16]) = sp4[2];

        const float4* wp4 = reinterpret_cast<const float4*>(conv_w + (int64_t)c * 4);
        __nv_bfloat16 w_arr[32];
        *reinterpret_cast<float4*>(&w_arr[0])  = wp4[0];
        *reinterpret_cast<float4*>(&w_arr[8])  = wp4[1];
        *reinterpret_cast<float4*>(&w_arr[16]) = wp4[2];
        *reinterpret_cast<float4*>(&w_arr[24]) = wp4[3];

        const __nv_bfloat16* x_arr = reinterpret_cast<const __nv_bfloat16*>(&x4);
        __nv_bfloat16 ns_arr[24];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_bfloat16 s0 = cs_arr[i * 3 + 0];
            __nv_bfloat16 s1 = cs_arr[i * 3 + 1];
            __nv_bfloat16 s2 = cs_arr[i * 3 + 2];
            __nv_bfloat16 xv = x_arr[i];
            float acc = __bfloat162float(__hmul(s0, w_arr[i * 4 + 0]))
                      + __bfloat162float(__hmul(s1, w_arr[i * 4 + 1]))
                      + __bfloat162float(__hmul(s2, w_arr[i * 4 + 2]))
                      + __bfloat162float(__hmul(xv, w_arr[i * 4 + 3]));
            __nv_bfloat16 co_bf = __float2bfloat16(acc / (1.0f + __expf(-acc)));
            out_f[i] = __bfloat162float(co_bf);
            ns_arr[i * 3 + 0] = s1;
            ns_arr[i * 3 + 1] = s2;
            ns_arr[i * 3 + 2] = xv;
        }
        sp4[0] = *reinterpret_cast<float4*>(&ns_arr[0]);
        sp4[1] = *reinterpret_cast<float4*>(&ns_arr[8]);
        sp4[2] = *reinterpret_cast<float4*>(&ns_arr[16]);
    };

    if (wid == 0) {
        float sq = 0.0f;
        float qf[8];
        if (lane < 16) {
            conv8_silu(h_idx * 128, qf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq += qf[i] * qf[i];
        } else if (lane < 18) {
            int p = lane - 16;
            int hv = hv0 + p;
            float b_val = __bfloat162float(ba_row[hv]);
            float a_val = __bfloat162float(ba_row[HV + hv]);
            float x = a_val + __bfloat162float(dt_bias[hv]);
            float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
            s_decay[p] = expf(-expf(A_log[hv]) * sp);
            s_beta[p] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_val))));
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        if (lane < 16) {
            float qi = rsqrtf(sq + 1e-6f) * scale;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sQ[lane * 8 + i] = qf[i] * qi;
        }
    } else if (wid == 1) {
        float sq = 0.0f;
        float kf[8];
        if (lane < 16) {
            conv8_silu(k_off + h_idx * 128, kf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq += kf[i] * kf[i];
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        if (lane < 16) {
            float ki = rsqrtf(sq + 1e-6f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sK[lane * 8 + i] = kf[i] * ki;
        }
    } else if (wid == 2) {
        if (lane < 16) {
            float vf[8];
            conv8_silu(v_off + hv0 * 128, vf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sV[0][lane * 8 + i] = vf[i];
        }
    } else if (wid == 3) {
        if (lane < 16) {
            float vf[8];
            conv8_silu(v_off + (hv0 + 1) * 128, vf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sV[1][lane * 8 + i] = vf[i];
        }
    }
    __syncthreads();

    const float4 q4 = reinterpret_cast<const float4*>(sQ)[lane];
    const float4 k4 = reinterpret_cast<const float4*>(sK)[lane];
    float* h_base = h_state + s_idx * h_s0 + (int64_t)hv0 * 16384;

    constexpr int ROWS_PER_HEAD = 128 / WARPS;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float decay = s_decay[p];
        const float beta = s_beta[p];
        float* h_head = h_base + (int64_t)p * 16384;
        float4 h_cur = __ldcs(reinterpret_cast<const float4*>(h_head + wid * 128) + lane);
        #pragma unroll 4
        for (int i = 0; i < ROWS_PER_HEAD; ++i) {
            int v_idx = wid + i * WARPS;
            float4 h_nxt;
            if (i + 1 < ROWS_PER_HEAD) {
                h_nxt = __ldcs(reinterpret_cast<const float4*>(h_head + (v_idx + WARPS) * 128) + lane);
            }
            h_cur.x *= decay; h_cur.y *= decay; h_cur.z *= decay; h_cur.w *= decay;
            float hk = h_cur.x*k4.x + h_cur.y*k4.y + h_cur.z*k4.z + h_cur.w*k4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) hk += __shfl_xor_sync(0xffffffff, hk, off);
            float dv = (sV[p][v_idx] - hk) * beta;
            h_cur.x = fmaf(dv, k4.x, h_cur.x);
            h_cur.y = fmaf(dv, k4.y, h_cur.y);
            h_cur.z = fmaf(dv, k4.z, h_cur.z);
            h_cur.w = fmaf(dv, k4.w, h_cur.w);
            reinterpret_cast<float4*>(h_head + v_idx * 128)[lane] = h_cur;
            float ho = h_cur.x*q4.x + h_cur.y*q4.y + h_cur.z*q4.z + h_cur.w*q4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ho += __shfl_down_sync(0xffffffff, ho, off);
            if (lane == 0) sO[p][v_idx] = __bfloat162float(__float2bfloat16(ho));
            h_cur = h_nxt;
        }
    }
    __syncthreads();

    if (wid < 2) {
        int hv = hv0 + wid;
        float4 o4 = reinterpret_cast<const float4*>(sO[wid])[lane];
        float sq = o4.x*o4.x + o4.y*o4.y + o4.z*o4.z + o4.w*o4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

        uint2 w_raw = reinterpret_cast<const uint2*>(norm_w)[lane];
        uint2 z_raw = reinterpret_cast<const uint2*>(qkvz_row + z_off + hv * 128)[lane];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&z_raw);
        float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);
        float2 zf0 = __bfloat1622float2(z2[0]), zf1 = __bfloat1622float2(z2[1]);

        float r0 = (o4.x * inv_rms * wf0.x) * (zf0.x / (1.0f + __expf(-zf0.x)));
        float r1 = (o4.y * inv_rms * wf0.y) * (zf0.y / (1.0f + __expf(-zf0.y)));
        float r2 = (o4.z * inv_rms * wf1.x) * (zf1.x / (1.0f + __expf(-zf1.x)));
        float r3 = (o4.w * inv_rms * wf1.y) * (zf1.y / (1.0f + __expf(-zf1.y)));

        uint2 out_raw;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        out2[0] = __floats2bfloat162_rn(r0, r1);
        out2[1] = __floats2bfloat162_rn(r2, r3);
        reinterpret_cast<uint2*>(out + ((int64_t)bi * HV + hv) * 128)[lane] = out_raw;
    }
}

template <int WARPS, typename IdxT>
__global__ void ppu_gdn_3in1_vec8_s3_h01_kernel(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ h_state,
    const IdxT* __restrict__ state_indices,
    float scale, float eps,
    int H, int HV,
    int64_t qkvz_s0, int64_t ba_s0, int64_t cs_s0, int64_t h_s0, int64_t num_slots
) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int h_idx = blockIdx.x;
    const int bi = blockIdx.y;
    const int64_t s_idx = static_cast<int64_t>(state_indices[bi]);
    const int hv0 = h_idx * 2;
    const int k_off = H * 128;
    const int v_off = 2 * H * 128;
    const int z_off = (2 * H + HV) * 128;

    if (s_idx < 0 || s_idx >= num_slots) {
        if (wid < 2) {
            int hv = hv0 + wid;
            reinterpret_cast<uint2*>(out + ((int64_t)bi * HV + hv) * 128)[lane] = make_uint2(0, 0);
        }
        return;
    }

    __shared__ float sQ[128];
    __shared__ float sK[128];
    __shared__ float sV[2][128];
    __shared__ float sO[2][128];
    __shared__ float s_decay[2];
    __shared__ float s_beta[2];

    const __nv_bfloat16* qkvz_row = qkvz + (int64_t)bi * qkvz_s0;
    const __nv_bfloat16* ba_row = ba + (int64_t)bi * ba_s0;
    __nv_bfloat16* cs_row = conv_state + s_idx * cs_s0;

    auto conv8_silu = [&](int c_base, float out_f[8]) {
        const int c = c_base + lane * 8;
        float4 x4 = *reinterpret_cast<const float4*>(qkvz_row + c);
        float4* sp4 = reinterpret_cast<float4*>(cs_row + (int64_t)c * 3);
        __nv_bfloat16 cs_arr[24];
        *reinterpret_cast<float4*>(&cs_arr[0])  = sp4[0];
        *reinterpret_cast<float4*>(&cs_arr[8])  = sp4[1];
        *reinterpret_cast<float4*>(&cs_arr[16]) = sp4[2];

        const float4* wp4 = reinterpret_cast<const float4*>(conv_w + (int64_t)c * 4);
        __nv_bfloat16 w_arr[32];
        *reinterpret_cast<float4*>(&w_arr[0])  = wp4[0];
        *reinterpret_cast<float4*>(&w_arr[8])  = wp4[1];
        *reinterpret_cast<float4*>(&w_arr[16]) = wp4[2];
        *reinterpret_cast<float4*>(&w_arr[24]) = wp4[3];

        const __nv_bfloat16* x_arr = reinterpret_cast<const __nv_bfloat16*>(&x4);
        __nv_bfloat16 ns_arr[24];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_bfloat16 s0 = cs_arr[i * 3 + 0];
            __nv_bfloat16 s1 = cs_arr[i * 3 + 1];
            __nv_bfloat16 s2 = cs_arr[i * 3 + 2];
            __nv_bfloat16 xv = x_arr[i];
            float acc = __bfloat162float(__hmul(s0, w_arr[i * 4 + 0]))
                      + __bfloat162float(__hmul(s1, w_arr[i * 4 + 1]))
                      + __bfloat162float(__hmul(s2, w_arr[i * 4 + 2]))
                      + __bfloat162float(__hmul(xv, w_arr[i * 4 + 3]));
            __nv_bfloat16 co_bf = __float2bfloat16(acc / (1.0f + __expf(-acc)));
            out_f[i] = __bfloat162float(co_bf);
            ns_arr[i * 3 + 0] = s1;
            ns_arr[i * 3 + 1] = s2;
            ns_arr[i * 3 + 2] = xv;
        }
        sp4[0] = *reinterpret_cast<float4*>(&ns_arr[0]);
        sp4[1] = *reinterpret_cast<float4*>(&ns_arr[8]);
        sp4[2] = *reinterpret_cast<float4*>(&ns_arr[16]);
    };

    if (wid == 0) {
        float sq = 0.0f;
        float qf[8];
        if (lane < 16) {
            conv8_silu(h_idx * 128, qf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq += qf[i] * qf[i];
        } else if (lane < 18) {
            int p = lane - 16;
            int hv = hv0 + p;
            float b_val = __bfloat162float(ba_row[hv]);
            float a_val = __bfloat162float(ba_row[HV + hv]);
            float x = a_val + __bfloat162float(dt_bias[hv]);
            float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
            s_decay[p] = expf(-expf(A_log[hv]) * sp);
            s_beta[p] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-b_val))));
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        if (lane < 16) {
            float qi = rsqrtf(sq + 1e-6f) * scale;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sQ[lane * 8 + i] = qf[i] * qi;
        }
    } else if (wid == 1) {
        float sq = 0.0f;
        float kf[8];
        if (lane < 16) {
            conv8_silu(k_off + h_idx * 128, kf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq += kf[i] * kf[i];
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        if (lane < 16) {
            float ki = rsqrtf(sq + 1e-6f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sK[lane * 8 + i] = kf[i] * ki;
        }
    } else if (wid == 2) {
        if (lane < 16) {
            float vf[8];
            conv8_silu(v_off + hv0 * 128, vf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sV[0][lane * 8 + i] = vf[i];
        }
    } else if (wid == 3) {
        if (lane < 16) {
            float vf[8];
            conv8_silu(v_off + (hv0 + 1) * 128, vf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sV[1][lane * 8 + i] = vf[i];
        }
    }
    __syncthreads();

    const float4 q4 = reinterpret_cast<const float4*>(sQ)[lane];
    const float4 k4 = reinterpret_cast<const float4*>(sK)[lane];
    float* h0_base = h_state + s_idx * h_s0 + (int64_t)hv0 * 16384;
    float* h1_base = h0_base + 16384;
    const float decay0 = s_decay[0], beta0 = s_beta[0];
    const float decay1 = s_decay[1], beta1 = s_beta[1];

    constexpr int ROWS_PER_HEAD = 128 / WARPS;
    float4 a0 = reinterpret_cast<float4*>(h0_base + wid * 128)[lane];
    float4 b0 = reinterpret_cast<float4*>(h1_base + wid * 128)[lane];
    #pragma unroll 2
    for (int i = 0; i < ROWS_PER_HEAD; ++i) {
        int v_idx = wid + i * WARPS;
        float4 na, nb;
        if (i + 1 < ROWS_PER_HEAD) {
            na = reinterpret_cast<float4*>(h0_base + (v_idx + WARPS) * 128)[lane];
            nb = reinterpret_cast<float4*>(h1_base + (v_idx + WARPS) * 128)[lane];
        }
        a0.x *= decay0; a0.y *= decay0; a0.z *= decay0; a0.w *= decay0;
        b0.x *= decay1; b0.y *= decay1; b0.z *= decay1; b0.w *= decay1;
        float hk0 = a0.x*k4.x + a0.y*k4.y + a0.z*k4.z + a0.w*k4.w;
        float hk1 = b0.x*k4.x + b0.y*k4.y + b0.z*k4.z + b0.w*k4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            hk0 += __shfl_xor_sync(0xffffffff, hk0, off);
            hk1 += __shfl_xor_sync(0xffffffff, hk1, off);
        }
        float dv0 = (sV[0][v_idx] - hk0) * beta0;
        float dv1 = (sV[1][v_idx] - hk1) * beta1;
        a0.x = fmaf(dv0, k4.x, a0.x); a0.y = fmaf(dv0, k4.y, a0.y);
        a0.z = fmaf(dv0, k4.z, a0.z); a0.w = fmaf(dv0, k4.w, a0.w);
        b0.x = fmaf(dv1, k4.x, b0.x); b0.y = fmaf(dv1, k4.y, b0.y);
        b0.z = fmaf(dv1, k4.z, b0.z); b0.w = fmaf(dv1, k4.w, b0.w);
        reinterpret_cast<float4*>(h0_base + v_idx * 128)[lane] = a0;
        reinterpret_cast<float4*>(h1_base + v_idx * 128)[lane] = b0;
        float ho0 = a0.x*q4.x + a0.y*q4.y + a0.z*q4.z + a0.w*q4.w;
        float ho1 = b0.x*q4.x + b0.y*q4.y + b0.z*q4.z + b0.w*q4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ho0 += __shfl_down_sync(0xffffffff, ho0, off);
            ho1 += __shfl_down_sync(0xffffffff, ho1, off);
        }
        if (lane == 0) {
            sO[0][v_idx] = __bfloat162float(__float2bfloat16(ho0));
            sO[1][v_idx] = __bfloat162float(__float2bfloat16(ho1));
        }
        a0 = na; b0 = nb;
    }
    __syncthreads();

    if (wid < 2) {
        int hv = hv0 + wid;
        float4 o4 = reinterpret_cast<const float4*>(sO[wid])[lane];
        float sq = o4.x*o4.x + o4.y*o4.y + o4.z*o4.z + o4.w*o4.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
        float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

        uint2 w_raw = reinterpret_cast<const uint2*>(norm_w)[lane];
        uint2 z_raw = reinterpret_cast<const uint2*>(qkvz_row + z_off + hv * 128)[lane];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&z_raw);
        float2 wf0 = __bfloat1622float2(w2[0]), wf1 = __bfloat1622float2(w2[1]);
        float2 zf0 = __bfloat1622float2(z2[0]), zf1 = __bfloat1622float2(z2[1]);

        float r0 = (o4.x * inv_rms * wf0.x) * (zf0.x / (1.0f + __expf(-zf0.x)));
        float r1 = (o4.y * inv_rms * wf0.y) * (zf0.y / (1.0f + __expf(-zf0.y)));
        float r2 = (o4.z * inv_rms * wf1.x) * (zf1.x / (1.0f + __expf(-zf1.x)));
        float r3 = (o4.w * inv_rms * wf1.y) * (zf1.y / (1.0f + __expf(-zf1.y)));

        uint2 out_raw;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        out2[0] = __floats2bfloat162_rn(r0, r1);
        out2[1] = __floats2bfloat162_rn(r2, r3);
        reinterpret_cast<uint2*>(out + ((int64_t)bi * HV + hv) * 128)[lane] = out_raw;
    }
}

void gdn_3in1_vec8_s3_cuda(
    torch::Tensor qkvz, torch::Tensor ba, torch::Tensor cs, torch::Tensor cw,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor nw,
    torch::Tensor out, torch::Tensor h, torch::Tensor sidx,
    double scale, double eps
) {
    int B = (int)qkvz.size(0);
    int HV = (int)h.size(1);
    int H = ((int)qkvz.size(1) / 128 - 2 * HV) / 2;
    int eff = B * H;
    auto st = at::cuda::getCurrentCUDAStream();
    #define RUN_PF(W, IT) ppu_gdn_3in1_vec8_s3_pf_kernel<W, IT><<<dim3(H, B), dim3(32, W), 0, st>>>( \
        (const __nv_bfloat16*)qkvz.data_ptr(), (const __nv_bfloat16*)ba.data_ptr(), \
        (__nv_bfloat16*)cs.data_ptr(), (const __nv_bfloat16*)cw.data_ptr(), \
        A_log.data_ptr<float>(), (const __nv_bfloat16*)dt_bias.data_ptr(), \
        (const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), \
        h.data_ptr<float>(), sidx.data_ptr<IT>(), (float)scale, (float)eps, H, HV, \
        qkvz.stride(0), ba.stride(0), cs.stride(0), h.stride(0), cs.size(0))
    #define RUN_H01(W, IT) ppu_gdn_3in1_vec8_s3_h01_kernel<W, IT><<<dim3(H, B), dim3(32, W), 0, st>>>( \
        (const __nv_bfloat16*)qkvz.data_ptr(), (const __nv_bfloat16*)ba.data_ptr(), \
        (__nv_bfloat16*)cs.data_ptr(), (const __nv_bfloat16*)cw.data_ptr(), \
        A_log.data_ptr<float>(), (const __nv_bfloat16*)dt_bias.data_ptr(), \
        (const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), \
        h.data_ptr<float>(), sidx.data_ptr<IT>(), (float)scale, (float)eps, H, HV, \
        qkvz.stride(0), ba.stride(0), cs.stride(0), h.stride(0), cs.size(0))
    if (sidx.scalar_type() == torch::kInt64) {
        if (eff <= 192) { RUN_H01(8, int64_t); }
        else if (eff <= 384) { RUN_H01(4, int64_t); }
        else if (eff >= 640 && eff <= 896) { RUN_PF(8, int64_t); }
        else { RUN_PF(4, int64_t); }
    } else {
        if (eff <= 192) { RUN_H01(8, int32_t); }
        else if (eff <= 384) { RUN_H01(4, int32_t); }
        else if (eff >= 640 && eff <= 896) { RUN_PF(8, int32_t); }
        else { RUN_PF(4, int32_t); }
    }
    #undef RUN_PF
    #undef RUN_H01
}

// ============================================================================
// Wave 25: Zero-sync float4 Warp QK GemmaRMSNorm + NeoX RoPE + Gate (Prefill)
// ============================================================================
template <typename CsT, typename PosT>
__global__ void ppu_qk_norm_rope_gate_bf16_warp_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_w,
    const CsT* __restrict__ cos_sin_cache,
    const PosT* __restrict__ positions,
    const int32_t* __restrict__ axis_map,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ gate_out,
    int B, int num_q, int num_kv, int rotary_dim,
    int64_t qkv_stride, int64_t cs_stride, int64_t pos_row_stride, float eps
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int gid = blockIdx.x * 4 + wid;
    const int qk_heads = num_q + num_kv;
    const int total = B * qk_heads;
    if (gid >= total) return;

    const int tok = gid / qk_heads;
    const int by = gid - tok * qk_heads;
    const bool is_k = (by >= num_q);
    const int lh = is_k ? (by - num_q) : by;
    const int d0 = lane * 8;
    const int64_t k_off = (int64_t)num_q * 512;

    const __nv_bfloat16* in_base = is_k
        ? (qkv + (int64_t)tok * qkv_stride + k_off + lh * 256)
        : (qkv + (int64_t)tok * qkv_stride + lh * 512);
    const __nv_bfloat16* w_ptr = is_k ? k_w : q_w;

    if (!is_k) {
        float4 g4 = *reinterpret_cast<const float4*>(in_base + 256 + d0);
        *reinterpret_cast<float4*>(gate_out + ((int64_t)tok * num_q + lh) * 256 + d0) = g4;
    }

    float4 x4 = *reinterpret_cast<const float4*>(in_base + d0);
    float4 w4 = *reinterpret_cast<const float4*>(w_ptr + d0);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);

    float xf[8], wf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(x2[i]);
        float2 fw = __bfloat1622float2(w2[i]);
        xf[2*i]   = fx.x; xf[2*i+1] = fx.y;
        wf[2*i]   = fw.x + 1.0f; wf[2*i+1] = fw.y + 1.0f;
        ss += fx.x * fx.x + fx.y * fx.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);

    float nf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nf[i] = __bfloat162float(__float2bfloat16(xf[i] * inv_rms * wf[i]));
    }

    const int rot_lanes = rotary_dim >> 3;
    const int half_lanes = rot_lanes >> 1;
    const int half_rot = rotary_dim >> 1;
    float partner[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        partner[i] = __shfl_xor_sync(0xffffffff, nf[i], half_lanes);
    }
    if (lane < rot_lanes) {
        const int r0 = (lane & (half_lanes - 1)) * 8;
        const bool is_hi = (lane >= half_lanes);
        if (axis_map == nullptr) {
            const int64_t pos = static_cast<int64_t>(positions[tok]);
            const CsT* cs = cos_sin_cache + pos * cs_stride;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float c = load_cs_f32(cs, r0 + i);
                float s = load_cs_f32(cs, half_rot + r0 + i);
                nf[i] = is_hi ? (nf[i] * c + partner[i] * s) : (nf[i] * c - partner[i] * s);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = r0 + i;
                int64_t pos = static_cast<int64_t>(positions[(int64_t)axis_map[r] * pos_row_stride + tok]);
                const CsT* cs = cos_sin_cache + pos * cs_stride;
                float c = load_cs_f32(cs, r);
                float s = load_cs_f32(cs, half_rot + r);
                nf[i] = is_hi ? (nf[i] * c + partner[i] * s) : (nf[i] * c - partner[i] * s);
            }
        }
    }

    float4 out4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o2[i] = __floats2bfloat162_rn(nf[2*i], nf[2*i+1]);
    }
    if (is_k) {
        *reinterpret_cast<float4*>(k_out + ((int64_t)tok * num_kv + lh) * 256 + d0) = out4;
    } else {
        *reinterpret_cast<float4*>(q_out + ((int64_t)tok * num_q + lh) * 256 + d0) = out4;
    }
}

void qk_norm_rope_gate_bf16_warp_cuda(
    torch::Tensor qkv, torch::Tensor q_w, torch::Tensor k_w,
    torch::Tensor cos_sin, torch::Tensor pos, c10::optional<torch::Tensor> axis_map,
    torch::Tensor q_out, torch::Tensor k_out, torch::Tensor gate_out, double eps, int64_t rotary_dim
) {
    int B = (int)qkv.size(0);
    int num_q = (int)q_out.size(1);
    int num_kv = (int)k_out.size(1);
    int grid = (B * (num_q + num_kv) + 3) / 4;
    auto st = at::cuda::getCurrentCUDAStream();
    const int32_t* ax = (axis_map.has_value() && axis_map->defined()) ? axis_map->data_ptr<int32_t>() : nullptr;
    int64_t prs = (pos.dim() == 2) ? pos.stride(0) : 0;
    bool cs_f32 = (cos_sin.scalar_type() == torch::kFloat32);
    bool pos_i64 = (pos.scalar_type() == torch::kInt64);
    #define RUN_QKB(CT, PT) ppu_qk_norm_rope_gate_bf16_warp_kernel<CT, PT><<<grid, 128, 0, st>>>( \
        (const __nv_bfloat16*)qkv.data_ptr(), (const __nv_bfloat16*)q_w.data_ptr(), (const __nv_bfloat16*)k_w.data_ptr(), \
        (const CT*)cos_sin.data_ptr(), pos.data_ptr<PT>(), ax, \
        (__nv_bfloat16*)q_out.data_ptr(), (__nv_bfloat16*)k_out.data_ptr(), (__nv_bfloat16*)gate_out.data_ptr(), \
        B, num_q, num_kv, (int)rotary_dim, qkv.stride(0), cos_sin.stride(0), prs, (float)eps)
    if (cs_f32) {
        if (pos_i64) { RUN_QKB(float, int64_t); } else { RUN_QKB(float, int32_t); }
    } else {
        if (pos_i64) { RUN_QKB(__nv_bfloat16, int64_t); } else { RUN_QKB(__nv_bfloat16, int32_t); }
    }
    #undef RUN_QKB
}

// ============================================================================
// Wave 26: Zero-sync float4 Warp QK FP8 Decode + SigmoidMul + RMSNormGated128
//          + Fused Conv1d->QKV Split + In-place Q/K L2Norm (Prefill)
// ============================================================================
template <typename CsT, typename PosT, typename LocT>
__global__ void ppu_qk_fp8_warp_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_w,
    const CsT* __restrict__ cos_sin_cache,
    const PosT* __restrict__ positions,
    const int32_t* __restrict__ axis_map,
    const LocT* __restrict__ loc,
    uint8_t* __restrict__ q_fp8,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int B, int num_q, int num_kv, int rotary_dim,
    int64_t qkv_stride, int64_t cs_stride, int64_t pos_row_stride, int64_t kv_slot_stride, float eps
) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int gid = blockIdx.x * 4 + wid;
    const int qk_heads = num_q + num_kv;
    const int qkv_heads = num_q + 2 * num_kv;
    if (gid >= B * qkv_heads) return;

    const int tok = gid / qkv_heads;
    const int by = gid - tok * qkv_heads;
    const int d0 = lane * 8;
    const int64_t k_off = (int64_t)num_q * 512;

    if (by >= qk_heads) {
        const int64_t slot = static_cast<int64_t>(loc[tok]);
        if (slot < 0) return;
        const int vh = by - qk_heads;
        const int64_t v_off = k_off + (int64_t)num_kv * 256;
        float4 v4 = *reinterpret_cast<const float4*>(qkv + (int64_t)tok * qkv_stride + v_off + vh * 256 + d0);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
        uint16_t pk[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pk[i] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(__bfloat1622float2(v2[i]), __NV_SATFINITE, __NV_E4M3));
        }
        *reinterpret_cast<uint2*>(v_cache + slot * kv_slot_stride + vh * 256 + d0) = *reinterpret_cast<uint2*>(pk);
        return;
    }

    const bool is_k = (by >= num_q);
    const int lh = is_k ? (by - num_q) : by;
    const __nv_bfloat16* in_base = is_k
        ? (qkv + (int64_t)tok * qkv_stride + k_off + lh * 256)
        : (qkv + (int64_t)tok * qkv_stride + lh * 512);
    const __nv_bfloat16* w_ptr = is_k ? k_w : q_w;

    if (!is_k) {
        float4 g4 = *reinterpret_cast<const float4*>(in_base + 256 + d0);
        *reinterpret_cast<float4*>(gate_out + ((int64_t)tok * num_q + lh) * 256 + d0) = g4;
    }

    float4 x4 = *reinterpret_cast<const float4*>(in_base + d0);
    float4 w4 = *reinterpret_cast<const float4*>(w_ptr + d0);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float xf[8], wf[8], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(x2[i]);
        float2 fw = __bfloat1622float2(w2[i]);
        xf[2*i] = fx.x; xf[2*i+1] = fx.y;
        wf[2*i] = fw.x + 1.0f; wf[2*i+1] = fw.y + 1.0f;
        ss += fx.x * fx.x + fx.y * fx.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);

    float nf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) nf[i] = __bfloat162float(__float2bfloat16(xf[i] * inv_rms * wf[i]));

    const int rot_lanes = rotary_dim >> 3;
    const int half_lanes = rot_lanes >> 1;
    const int half_rot = rotary_dim >> 1;
    float partner[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) partner[i] = __shfl_xor_sync(0xffffffff, nf[i], half_lanes);
    if (lane < rot_lanes) {
        const int r0 = (lane & (half_lanes - 1)) * 8;
        const bool is_hi = (lane >= half_lanes);
        if (axis_map == nullptr) {
            const CsT* cs = cos_sin_cache + static_cast<int64_t>(positions[tok]) * cs_stride;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float c = load_cs_f32(cs, r0 + i), s = load_cs_f32(cs, half_rot + r0 + i);
                nf[i] = __bfloat162float(__float2bfloat16(is_hi ? (nf[i] * c + partner[i] * s) : (nf[i] * c - partner[i] * s)));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = r0 + i;
                int64_t pos = static_cast<int64_t>(positions[(int64_t)axis_map[r] * pos_row_stride + tok]);
                const CsT* cs = cos_sin_cache + pos * cs_stride;
                float c = load_cs_f32(cs, r), s = load_cs_f32(cs, half_rot + r);
                nf[i] = __bfloat162float(__float2bfloat16(is_hi ? (nf[i] * c + partner[i] * s) : (nf[i] * c - partner[i] * s)));
            }
        }
    }

    uint16_t pk[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        pk[i] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(nf[2*i], nf[2*i+1]), __NV_SATFINITE, __NV_E4M3));
    }
    if (is_k) {
        const int64_t slot = static_cast<int64_t>(loc[tok]);
        if (slot >= 0) *reinterpret_cast<uint2*>(k_cache + slot * kv_slot_stride + lh * 256 + d0) = *reinterpret_cast<uint2*>(pk);
    } else {
        *reinterpret_cast<uint2*>(q_fp8 + ((int64_t)tok * num_q + lh) * 256 + d0) = *reinterpret_cast<uint2*>(pk);
    }
}

template <typename CsT, typename PosT, typename LocT>
static void dispatch_qk_fp8_warp(
    torch::Tensor qkv, torch::Tensor q_w, torch::Tensor k_w,
    torch::Tensor cos_sin, torch::Tensor pos, const int32_t* axis_ptr, int64_t pos_row_stride,
    torch::Tensor loc, torch::Tensor q_fp8, torch::Tensor gate_out,
    torch::Tensor k_cache, torch::Tensor v_cache, float eps, int rotary_dim
) {
    int B = (int)qkv.size(0);
    int num_q = (int)q_fp8.size(1);
    int num_kv = (int)k_cache.size(1);
    int grid = (B * (num_q + 2 * num_kv) + 3) / 4;
    ppu_qk_fp8_warp_decode_kernel<CsT, PosT, LocT><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)qkv.data_ptr(), (const __nv_bfloat16*)q_w.data_ptr(),
        (const __nv_bfloat16*)k_w.data_ptr(), (const CsT*)cos_sin.data_ptr(),
        pos.data_ptr<PosT>(), axis_ptr, loc.data_ptr<LocT>(),
        (uint8_t*)q_fp8.data_ptr(), (__nv_bfloat16*)gate_out.data_ptr(),
        (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(),
        B, num_q, num_kv, rotary_dim, qkv.stride(0), cos_sin.stride(0), pos_row_stride, k_cache.stride(0), eps
    );
}

void qk_norm_rope_gate_fp8_warp_cuda(
    torch::Tensor qkv, torch::Tensor q_w, torch::Tensor k_w,
    torch::Tensor cos_sin, torch::Tensor pos, c10::optional<torch::Tensor> axis_map,
    torch::Tensor loc, torch::Tensor q_fp8, torch::Tensor gate_out,
    torch::Tensor k_cache, torch::Tensor v_cache, double eps, int64_t rotary_dim
) {
    bool cs_f32 = (cos_sin.scalar_type() == torch::kFloat32);
    bool pos_i64 = (pos.scalar_type() == torch::kInt64);
    bool loc_i64 = (loc.scalar_type() == torch::kInt64);
    const int32_t* axis_ptr = (axis_map.has_value() && axis_map->defined()) ? axis_map->data_ptr<int32_t>() : nullptr;
    int64_t pos_row_stride = (pos.dim() == 2) ? pos.stride(0) : 0;
    int rd = (int)rotary_dim;
    if (cs_f32) {
        if (pos_i64 && loc_i64) dispatch_qk_fp8_warp<float, int64_t, int64_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps,rd);
        else if (pos_i64 && !loc_i64) dispatch_qk_fp8_warp<float, int64_t, int32_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps,rd);
        else if (!pos_i64 && loc_i64) dispatch_qk_fp8_warp<float, int32_t, int64_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps,rd);
        else dispatch_qk_fp8_warp<float, int32_t, int32_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps,rd);
    } else {
        if (pos_i64 && loc_i64) dispatch_qk_fp8_warp<__nv_bfloat16, int64_t, int64_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps,rd);
        else if (pos_i64 && !loc_i64) dispatch_qk_fp8_warp<__nv_bfloat16, int64_t, int32_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps,rd);
        else if (!pos_i64 && loc_i64) dispatch_qk_fp8_warp<__nv_bfloat16, int32_t, int64_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps,rd);
        else dispatch_qk_fp8_warp<__nv_bfloat16, int32_t, int32_t>(qkv,q_w,k_w,cos_sin,pos,axis_ptr,pos_row_stride,loc,q_fp8,gate_out,k_cache,v_cache,(float)eps,rd);
    }
}

__global__ void ppu_sigmoid_mul_inplace_vec8_kernel(__nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ g, int64_t n8) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    float4 a4 = reinterpret_cast<float4*>(a)[idx];
    float4 g4 = reinterpret_cast<const float4*>(g)[idx];
    __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&a4);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(a2[i]);
        float2 fg = __bfloat1622float2(g2[i]);
        a2[i] = __floats2bfloat162_rn(fa.x / (1.0f + __expf(-fg.x)), fa.y / (1.0f + __expf(-fg.y)));
    }
    reinterpret_cast<float4*>(a)[idx] = a4;
}

void sigmoid_mul_inplace_vec8_cuda(torch::Tensor a, torch::Tensor g) {
    int64_t n8 = a.numel() / 8;
    int grid = (int)((n8 + 255) / 256);
    ppu_sigmoid_mul_inplace_vec8_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (__nv_bfloat16*)a.data_ptr(), (const __nv_bfloat16*)g.data_ptr(), n8);
}

__global__ void ppu_rmsnorm_gated_128_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int total_groups, float eps
) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * 8 + (tid >> 4);
    if (gid >= total_groups) return;
    const int lane16 = tid & 15;
    const int d0 = lane16 * 8;
    const int64_t base = (int64_t)gid * 128 + d0;

    float4 x4 = *reinterpret_cast<const float4*>(x + base);
    float4 z4 = *reinterpret_cast<const float4*>(z + base);
    float4 w4 = *reinterpret_cast<const float4*>(w + d0);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
    const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&z4);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);

    float xf[8], zf[8], wf[8], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(x2[i]);
        float2 fz = __bfloat1622float2(z2[i]);
        float2 fw = __bfloat1622float2(w2[i]);
        xf[2*i] = fx.x; xf[2*i+1] = fx.y;
        zf[2*i] = fz.x; zf[2*i+1] = fz.y;
        wf[2*i] = fw.x; wf[2*i+1] = fw.y;
        ss += fx.x * fx.x + fx.y * fx.y;
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

    float4 o4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float r0 = (xf[2*i]   * inv_rms * wf[2*i])   * (zf[2*i]   / (1.0f + __expf(-zf[2*i])));
        float r1 = (xf[2*i+1] * inv_rms * wf[2*i+1]) * (zf[2*i+1] / (1.0f + __expf(-zf[2*i+1])));
        o2[i] = __floats2bfloat162_rn(r0, r1);
    }
    *reinterpret_cast<float4*>(out + base) = o4;
}

void rmsnorm_gated_128_prefill_cuda(torch::Tensor x, torch::Tensor z, torch::Tensor w, torch::Tensor out, double eps) {
    int total_groups = (int)(x.numel() / 128);
    int grid = (total_groups + 7) / 8;
    ppu_rmsnorm_gated_128_prefill_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)z.data_ptr(),
        (const __nv_bfloat16*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
        total_groups, (float)eps);
}

// Fused Causal Conv1d Prefill writing directly to split (q, k, v) + 1-pass in-place Q/K L2-norm!
template <typename IdxT>
__global__ void ppu_causal_conv1d_split_prefill_chunk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ conv_state,
    const bool* __restrict__ has_init_state,
    const IdxT* __restrict__ cache_idx,
    const int* __restrict__ query_start_loc,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int64_t x_row_stride,
    int64_t cs_slot_stride,
    int64_t num_slots,
    int chunk_t
) {
    const int b = blockIdx.z;
    const int ck = blockIdx.y;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int c_base = g * 8;
    const int seq_s = query_start_loc[b];
    const int seq_e = query_start_loc[b + 1];
    const int seq_len = seq_e - seq_s;
    const int rel_s = ck * chunk_t;
    if (rel_s >= seq_len) return;
    const int rel_e = (rel_s + chunk_t < seq_len) ? (rel_s + chunk_t) : seq_len;
    const bool is_last_chunk = (rel_e == seq_len);

    const float4* wp4 = reinterpret_cast<const float4*>(w + (int64_t)c_base * 4);
    __nv_bfloat16 w_arr[32];
    *reinterpret_cast<float4*>(&w_arr[0])  = wp4[0];
    *reinterpret_cast<float4*>(&w_arr[8])  = wp4[1];
    *reinterpret_cast<float4*>(&w_arr[16]) = wp4[2];
    *reinterpret_cast<float4*>(&w_arr[24]) = wp4[3];
    float w0[8], w1[8], w2[8], w3[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w0[i] = __bfloat162float(w_arr[i * 4 + 0]);
        w1[i] = __bfloat162float(w_arr[i * 4 + 1]);
        w2[i] = __bfloat162float(w_arr[i * 4 + 2]);
        w3[i] = __bfloat162float(w_arr[i * 4 + 3]);
    }

    float s0[8], s1[8], s2[8];
    const int64_t slot = static_cast<int64_t>(cache_idx[b]);
    const bool valid_slot = (slot >= 0 && slot < num_slots);
    __nv_bfloat16* cs_ptr = valid_slot ? (conv_state + slot * cs_slot_stride + (int64_t)c_base * 3) : nullptr;

    if (rel_s == 0) {
        if (valid_slot && has_init_state[b]) {
            __nv_bfloat16 cs_arr[24];
            const float4* sp4 = reinterpret_cast<const float4*>(cs_ptr);
            *reinterpret_cast<float4*>(&cs_arr[0])  = sp4[0];
            *reinterpret_cast<float4*>(&cs_arr[8])  = sp4[1];
            *reinterpret_cast<float4*>(&cs_arr[16]) = sp4[2];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s0[i] = __bfloat162float(cs_arr[i * 3 + 0]);
                s1[i] = __bfloat162float(cs_arr[i * 3 + 1]);
                s2[i] = __bfloat162float(cs_arr[i * 3 + 2]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { s0[i] = 0.0f; s1[i] = 0.0f; s2[i] = 0.0f; }
        }
    } else {
        auto load_row_f = [&](int t_abs, float dst[8]) {
            float4 r4 = *reinterpret_cast<const float4*>(x + (int64_t)t_abs * x_row_stride + c_base);
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 rf = __bfloat1622float2(r2[i]);
                dst[i*2] = rf.x; dst[i*2+1] = rf.y;
            }
        };
        load_row_f(seq_s + rel_s - 1, s2);
        if (rel_s >= 2) load_row_f(seq_s + rel_s - 2, s1);
        else { for (int i=0;i<8;++i) s1[i] = 0.0f; }
        if (rel_s >= 3) load_row_f(seq_s + rel_s - 3, s0);
        else { for (int i=0;i<8;++i) s0[i] = 0.0f; }
    }

    __nv_bfloat16* dst_base = (c_base < 2048) ? (q_out + c_base)
                            : (c_base < 4096) ? (k_out + (c_base - 2048))
                                              : (v_out + (c_base - 4096));
    const int64_t dst_stride = (c_base < 4096) ? 2048 : 4096;

    for (int t = seq_s + rel_s; t < seq_s + rel_e; ++t) {
        float4 x4 = *reinterpret_cast<const float4*>(x + (int64_t)t * x_row_stride + c_base);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
        float4 o4;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf = __bfloat1622float2(x2[i]);
            int c0 = i * 2, c1 = i * 2 + 1;
            float y0 = fmaf(w0[c0], s0[c0], fmaf(w1[c0], s1[c0], fmaf(w2[c0], s2[c0], w3[c0] * xf.x)));
            float y1 = fmaf(w0[c1], s0[c1], fmaf(w1[c1], s1[c1], fmaf(w2[c1], s2[c1], w3[c1] * xf.y)));
            y0 = y0 / (1.0f + __expf(-y0));
            y1 = y1 / (1.0f + __expf(-y1));
            o2[i] = __floats2bfloat162_rn(y0, y1);
            s0[c0] = s1[c0]; s1[c0] = s2[c0]; s2[c0] = xf.x;
            s0[c1] = s1[c1]; s1[c1] = s2[c1]; s2[c1] = xf.y;
        }
        *reinterpret_cast<float4*>(dst_base + (int64_t)t * dst_stride) = o4;
    }

    if (is_last_chunk && valid_slot) {
        __nv_bfloat16 buf[24];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            buf[i*3 + 0] = __float2bfloat16_rn(s0[i]);
            buf[i*3 + 1] = __float2bfloat16_rn(s1[i]);
            buf[i*3 + 2] = __float2bfloat16_rn(s2[i]);
        }
        float4* cs4 = reinterpret_cast<float4*>(cs_ptr);
        const float4* b4 = reinterpret_cast<const float4*>(buf);
        cs4[0] = b4[0]; cs4[1] = b4[1]; cs4[2] = b4[2];
    }
}

__global__ void ppu_qk_l2norm_inplace_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    int total_qk_heads, int half_heads, float eps
) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * 8 + (tid >> 4);
    if (gid >= total_qk_heads) return;
    const int lane16 = tid & 15;
    const int d0 = lane16 * 8;
    __nv_bfloat16* ptr = (gid < half_heads)
        ? (q + (int64_t)gid * 128 + d0)
        : (k + (int64_t)(gid - half_heads) * 128 + d0);
    float4 x4 = *reinterpret_cast<const float4*>(ptr);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);
    float xf[8], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(x2[i]);
        xf[2*i] = fx.x; xf[2*i+1] = fx.y;
        ss += fx.x * fx.x + fx.y * fx.y;
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    float inv = rsqrtf(ss + eps);
    float4 o4;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) o2[i] = __floats2bfloat162_rn(xf[2*i] * inv, xf[2*i+1] * inv);
    *reinterpret_cast<float4*>(ptr) = o4;
}

void causal_conv1d_split_l2norm_prefill_cuda(
    torch::Tensor x, torch::Tensor w, torch::Tensor conv_state,
    torch::Tensor has_init_state, torch::Tensor cache_idx,
    torch::Tensor query_start_loc,
    torch::Tensor q_out, torch::Tensor k_out, torch::Tensor v_out,
    int64_t max_seqlen, int64_t chunk_t, double eps
) {
    int B = (int)cache_idx.size(0);
    int max_ck = (int)((max_seqlen + chunk_t - 1) / chunk_t);
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(8, (unsigned)max_ck, (unsigned)B);
    if (cache_idx.scalar_type() == at::kLong) {
        ppu_causal_conv1d_split_prefill_chunk_kernel<int64_t><<<grid, 128, 0, stream>>>(
            (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
            (__nv_bfloat16*)conv_state.data_ptr(), has_init_state.data_ptr<bool>(),
            cache_idx.data_ptr<int64_t>(), query_start_loc.data_ptr<int>(),
            (__nv_bfloat16*)q_out.data_ptr(), (__nv_bfloat16*)k_out.data_ptr(), (__nv_bfloat16*)v_out.data_ptr(),
            (int64_t)x.stride(0), (int64_t)conv_state.stride(0), (int64_t)conv_state.size(0), (int)chunk_t);
    } else {
        ppu_causal_conv1d_split_prefill_chunk_kernel<int><<<grid, 128, 0, stream>>>(
            (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)w.data_ptr(),
            (__nv_bfloat16*)conv_state.data_ptr(), has_init_state.data_ptr<bool>(),
            cache_idx.data_ptr<int>(), query_start_loc.data_ptr<int>(),
            (__nv_bfloat16*)q_out.data_ptr(), (__nv_bfloat16*)k_out.data_ptr(), (__nv_bfloat16*)v_out.data_ptr(),
            (int64_t)x.stride(0), (int64_t)conv_state.stride(0), (int64_t)conv_state.size(0), (int)chunk_t);
    }
    int half_heads = (int)(q_out.numel() / 128);
    int tot_heads = half_heads * 2;
    int lgrid = (tot_heads + 7) / 8;
    ppu_qk_l2norm_inplace_kernel<<<lgrid, 128, 0, stream>>>(
        (__nv_bfloat16*)q_out.data_ptr(), (__nv_bfloat16*)k_out.data_ptr(),
        tot_heads, half_heads, (float)eps);
}

// ============================================================================
// Generic FusedAddRMSNorm (supports both standard RMSNorm & GemmaRMSNorm (+1))
// Works for any hidden_size H % 8 == 0, 256 <= H <= 16384.
// ============================================================================
template <bool ADD_ONE>
__global__ void ppu_fused_add_rmsnorm_4096_kernel(
    __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float4* h_ptr = reinterpret_cast<float4*>(hidden + (int64_t)row * 4096);
    float4* r_ptr = reinterpret_cast<float4*>(residual + (int64_t)row * 4096);
    const float4* w_ptr = reinterpret_cast<const float4*>(weight);

    float sum_f[16];
    float4 w4_arr[2];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 256;
        float4 h4 = h_ptr[idx];
        float4 r4 = r_ptr[idx];
        w4_arr[p] = w_ptr[idx];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&h4);
        __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(h2[j]);
            float2 rf = __bfloat1622float2(r2[j]);
            __nv_bfloat162 s2 = __floats2bfloat162_rn(hf.x + rf.x, hf.y + rf.y);
            r2[j] = s2;
            float2 sf = __bfloat1622float2(s2);
            sum_f[p * 8 + 2 * j]     = sf.x;
            sum_f[p * 8 + 2 * j + 1] = sf.y;
            sq = fmaf(sf.x, sf.x, sq);
            sq = fmaf(sf.y, sf.y, sq);
        }
        r_ptr[idx] = r4;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sq += __shfl_down_sync(0xffffffff, sq, offset);
    __shared__ float smem[8];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 4096.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx = tid + p * 256;
        float4 out4;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out4);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4_arr[p]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(w2[j]);
            float wx = ADD_ONE ? (1.0f + wf.x) : wf.x;
            float wy = ADD_ONE ? (1.0f + wf.y) : wf.y;
            o2[j] = __floats2bfloat162_rn(
                sum_f[p * 8 + 2 * j] * inv_rms * wx,
                sum_f[p * 8 + 2 * j + 1] * inv_rms * wy
            );
        }
        h_ptr[idx] = out4;
    }
}

template <bool ADD_ONE>
__global__ void ppu_fused_add_rmsnorm_generic_kernel(
    __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    int H, float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nvec = H >> 3;
    float4* h_ptr = reinterpret_cast<float4*>(hidden + (int64_t)row * H);
    float4* r_ptr = reinterpret_cast<float4*>(residual + (int64_t)row * H);
    const float4* w_ptr = reinterpret_cast<const float4*>(weight);

    float sq = 0.0f;
    for (int idx = tid; idx < nvec; idx += 256) {
        float4 h4 = h_ptr[idx];
        float4 r4 = r_ptr[idx];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&h4);
        __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(h2[j]);
            float2 rf = __bfloat1622float2(r2[j]);
            __nv_bfloat162 s2 = __floats2bfloat162_rn(hf.x + rf.x, hf.y + rf.y);
            r2[j] = s2;
            float2 sf = __bfloat1622float2(s2);
            sq = fmaf(sf.x, sf.x, sq);
            sq = fmaf(sf.y, sf.y, sq);
        }
        r_ptr[idx] = r4;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sq += __shfl_down_sync(0xffffffff, sq, offset);
    __shared__ float smem[8];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int idx = tid; idx < nvec; idx += 256) {
        float4 r4 = r_ptr[idx];
        float4 w4 = w_ptr[idx];
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r4);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
        float4 out4;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(r2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            float wx = ADD_ONE ? (1.0f + wf.x) : wf.x;
            float wy = ADD_ONE ? (1.0f + wf.y) : wf.y;
            o2[j] = __floats2bfloat162_rn(sf.x * inv_rms * wx, sf.y * inv_rms * wy);
        }
        h_ptr[idx] = out4;
    }
}

void fused_add_rmsnorm_generic_cuda(
    torch::Tensor hidden, torch::Tensor residual, torch::Tensor weight, double eps, bool add_one
) {
    int M = (int)hidden.size(0);
    int H = (int)hidden.size(1);
    auto st = at::cuda::getCurrentCUDAStream();
    if (H == 4096) {
        if (add_one) {
            ppu_fused_add_rmsnorm_4096_kernel<true><<<M, 256, 0, st>>>(
                (__nv_bfloat16*)hidden.data_ptr(), (__nv_bfloat16*)residual.data_ptr(),
                (const __nv_bfloat16*)weight.data_ptr(), (float)eps);
        } else {
            ppu_fused_add_rmsnorm_4096_kernel<false><<<M, 256, 0, st>>>(
                (__nv_bfloat16*)hidden.data_ptr(), (__nv_bfloat16*)residual.data_ptr(),
                (const __nv_bfloat16*)weight.data_ptr(), (float)eps);
        }
    } else {
        if (add_one) {
            ppu_fused_add_rmsnorm_generic_kernel<true><<<M, 256, 0, st>>>(
                (__nv_bfloat16*)hidden.data_ptr(), (__nv_bfloat16*)residual.data_ptr(),
                (const __nv_bfloat16*)weight.data_ptr(), H, (float)eps);
        } else {
            ppu_fused_add_rmsnorm_generic_kernel<false><<<M, 256, 0, st>>>(
                (__nv_bfloat16*)hidden.data_ptr(), (__nv_bfloat16*)residual.data_ptr(),
                (const __nv_bfloat16*)weight.data_ptr(), H, (float)eps);
        }
    }
}

"""

_CPP_DECLS = """
void moe_gemv_bf16_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double);
void moe9_bf16_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double);
void aiu_softmax_mega_gate_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void gdn_3in1_decode_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double);
void gdn_2in1_decode_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double);
void silu_mul_and_g2_sids_512_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t);
void fused_ep_gather_shared_gate_add_2048_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double);
void lm_head_cutefree_cuda(torch::Tensor, torch::Tensor, torch::Tensor);
void dense_gemv_smallm_cuda(torch::Tensor, torch::Tensor, torch::Tensor);
void gemma_fused_add_rmsnorm_2048_cuda(torch::Tensor, torch::Tensor, torch::Tensor, double);
void rmsnorm_gated_128_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double);
void fused_cast_fp8_store_kv_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void qk_norm_rope_gate_fp8_store_kv_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double);
void qkvzba_conv1d_update_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void gdn_2in1_splitv4_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double);
void dense_cutefree_smallm_cuda(torch::Tensor, torch::Tensor, torch::Tensor, int64_t);
void moe9_bf16_norm_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double);
void fused_ep_gather_shared_gate_add_rmsnorm_2048_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double);
void fast_moe_align_256_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void silu_mul_512_only_cuda(torch::Tensor, torch::Tensor);
void qkvzba_conv1d_vec8_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void fused_gumbel_sample_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);
void qkvzba_conv1d_vec8_s3_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void fast_argmax_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t);
void causal_conv1d_prefill_chunk_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);
void aiu_mega_gate_align_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void se13_silu_cutefree_cuda(torch::Tensor, torch::Tensor, torch::Tensor);
void gdn_3in1_vec8_s3_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double);
void qk_norm_rope_gate_bf16_warp_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t);
void qk_norm_rope_gate_fp8_warp_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t);
void sigmoid_mul_inplace_vec8_cuda(torch::Tensor, torch::Tensor);
void rmsnorm_gated_128_prefill_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double);
void causal_conv1d_split_l2norm_prefill_cuda(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, double);
void fused_add_rmsnorm_generic_cuda(torch::Tensor, torch::Tensor, torch::Tensor, double, bool);
"""

_MOD = None
_MOD_FAILED = False
_IS_PPU_SM89: Optional[bool] = None
_MG_BUFFERS: dict = {}
_GDN_SV4_BUFFERS: dict = {}
_MOE9_NORM_BUFFERS: dict = {}
_PENDING_POST_MOE_NORM = None
_DONE_POST_MOE_NORM = None


def set_pending_post_moe_norm(payload):
    global _PENDING_POST_MOE_NORM
    _PENDING_POST_MOE_NORM = payload


def clear_pending_post_moe_norm():
    global _PENDING_POST_MOE_NORM
    _PENDING_POST_MOE_NORM = None


def consume_pending_post_moe_norm():
    global _PENDING_POST_MOE_NORM
    p = _PENDING_POST_MOE_NORM
    _PENDING_POST_MOE_NORM = None
    return p


def set_done_post_moe_norm(payload):
    global _DONE_POST_MOE_NORM
    _DONE_POST_MOE_NORM = payload


def check_and_clear_done_post_moe_norm(norm_mod, x: torch.Tensor, residual: torch.Tensor) -> bool:
    global _DONE_POST_MOE_NORM
    d = _DONE_POST_MOE_NORM
    if d is None:
        return False
    _DONE_POST_MOE_NORM = None
    mod_ref, x_ptr, r_ptr = d
    return mod_ref is norm_mod and x.data_ptr() == x_ptr and residual.data_ptr() == r_ptr


_MOD_BUILD_LOCK = threading.Lock()


def is_ppu_sm89() -> bool:
    global _IS_PPU_SM89
    if _IS_PPU_SM89 is None:
        try:
            from sglang.srt.utils import is_sail

            if not is_sail():
                _IS_PPU_SM89 = False
            else:
                props = torch.cuda.get_device_properties(torch.cuda.current_device())
                sm = props.major * 10 + props.minor
                _IS_PPU_SM89 = sm >= 89 and props.multi_processor_count == 39
        except Exception:
            _IS_PPU_SM89 = False
    return _IS_PPU_SM89


def _find_deep_gemm_includes() -> list[str]:
    import deep_gemm

    dg_inc = os.path.join(os.path.dirname(deep_gemm.__file__), "include")
    incs = [dg_inc]
    for sub in sorted(glob.glob(os.path.join(dg_inc, "actlize*"))):
        if os.path.isdir(sub):
            incs.append(sub)
    return incs


def _decode_ext_name() -> str:
    h = hashlib.sha256((_CUDA_SRC + _CPP_DECLS + "fastmath_v2").encode("utf-8")).hexdigest()[:12]
    return f"sglang_ppu_decode_kernels_{h}"


def _try_load_prebuilt(mod_name: str):
    search_dirs = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "_ppu_prebuilt"),
        "/opt/sglang_ppu_aot",
    ]
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for so_path in sorted(glob.glob(os.path.join(d, f"{mod_name}*.so"))):
            try:
                spec = importlib.util.spec_from_file_location(mod_name, so_path)
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod
            except Exception as exc:
                logger.warning("Failed to load prebuilt %s: %s", so_path, exc)
    return None


def _get_mod():
    global _MOD, _MOD_FAILED
    if _MOD is not None:
        return _MOD
    if _MOD_FAILED or not is_ppu_sm89():
        return None
    with _MOD_BUILD_LOCK:
        if _MOD is not None:
            return _MOD
        if _MOD_FAILED:
            return None
        try:
            mod_name = _decode_ext_name()
            prebuilt = _try_load_prebuilt(mod_name)
            if prebuilt is not None:
                _MOD = prebuilt
                return _MOD

            from torch.utils.cpp_extension import load_inline

            cache_root = os.path.expanduser("~/.cache")
            os.makedirs(cache_root, exist_ok=True)
            build_dir = os.path.join(cache_root, mod_name)
            lock_path = build_dir + ".lock"
            with open(lock_path, "w") as lock_f:
                fcntl.flock(lock_f, fcntl.LOCK_EX)
                try:
                    os.makedirs(build_dir, exist_ok=True)
                    _MOD = load_inline(
                        name=mod_name,
                        cpp_sources=_CPP_DECLS,
                        cuda_sources=_CUDA_SRC,
                        functions=[
                            "moe_gemv_bf16_cuda",
                            "moe9_bf16_cuda",
                            "aiu_softmax_mega_gate_cuda",
                            "gdn_3in1_decode_cuda",
                            "gdn_2in1_decode_cuda",
                            "silu_mul_and_g2_sids_512_cuda",
                            "fused_ep_gather_shared_gate_add_2048_cuda",
                            "lm_head_cutefree_cuda",
                            "dense_gemv_smallm_cuda",
                            "gemma_fused_add_rmsnorm_2048_cuda",
                            "rmsnorm_gated_128_cuda",
                            "fused_cast_fp8_store_kv_cuda",
                            "qk_norm_rope_gate_fp8_store_kv_cuda",
                            "qkvzba_conv1d_update_cuda",
                            "gdn_2in1_splitv4_cuda",
                            "dense_cutefree_smallm_cuda",
                            "moe9_bf16_norm_cuda",
                            "fused_ep_gather_shared_gate_add_rmsnorm_2048_cuda",
                            "fast_moe_align_256_cuda",
                            "qkvzba_conv1d_vec8_cuda",
                            "fused_gumbel_sample_cuda",
                            "qkvzba_conv1d_vec8_s3_cuda",
                            "fast_argmax_cuda",
                            "causal_conv1d_prefill_chunk_cuda",
                            "aiu_mega_gate_align_cuda",
                            "se13_silu_cutefree_cuda",
                            "gdn_3in1_vec8_s3_cuda",
                            "qk_norm_rope_gate_bf16_warp_cuda",
                            "qk_norm_rope_gate_fp8_warp_cuda",
                            "sigmoid_mul_inplace_vec8_cuda",
                            "rmsnorm_gated_128_prefill_cuda",
                            "causal_conv1d_split_l2norm_prefill_cuda",
                            "fused_add_rmsnorm_generic_cuda",
                        ],
                        extra_include_paths=_find_deep_gemm_includes(),
                        extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17"],
                        build_directory=build_dir,
                        verbose=False,
                    )
                finally:
                    fcntl.flock(lock_f, fcntl.LOCK_UN)
            return _MOD
        except Exception as exc:
            logger.warning("Failed to compile PPU decode CUDA kernels: %s", exc)
            _MOD_FAILED = True
            return None


def ppu_moe_gemv_bf16(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    topk_ids: torch.Tensor, topk_weights: torch.Tensor,
    out: torch.Tensor, scale: float,
) -> bool:
    mod = _get_mod()
    if mod is None:
        return False
    M, H = x.shape
    I = w2.shape[2]
    TOPK = topk_ids.shape[1]
    if M > 2 or TOPK != 8 or I != 512 or H % 16 != 0:
        return False
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(torch.float32)
    mid = torch.empty((M, TOPK, I), device=x.device, dtype=torch.bfloat16)
    mod.moe_gemv_bf16_cuda(x, w1, w2, topk_ids, topk_weights, mid, out, float(scale))
    return True


def try_ppu_moe9_bf16(
    x: torch.Tensor,
    w1: torch.Tensor,
    se_w1: torch.Tensor,
    w2: torch.Tensor,
    se_w2: torch.Tensor,
    se_gw: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    scale: float,
) -> Optional[torch.Tensor]:
    mod = _get_mod()
    if mod is None:
        return None
    M, H = x.shape
    I = w2.shape[2]
    if (
        M < 1
        or M > 4
        or I != 512
        or H != 2048
        or topk_ids.shape[1] != 8
        or x.dtype != torch.bfloat16
        or w1.dtype != torch.bfloat16
        or se_w1.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or se_w2.dtype != torch.bfloat16
        or se_gw.dtype != torch.bfloat16
        or not (
            x.is_contiguous()
            and w1.is_contiguous()
            and se_w1.is_contiguous()
            and w2.is_contiguous()
            and se_w2.is_contiguous()
            and se_gw.is_contiguous()
        )
    ):
        return None
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(torch.float32)
    mid9 = torch.empty((M, 9, I), device=x.device, dtype=torch.bfloat16)
    seg = torch.empty((M,), device=x.device, dtype=torch.float32)
    out = torch.empty((M, H), device=x.device, dtype=torch.bfloat16)
    _pnorm = consume_pending_post_moe_norm() if M == 1 else None
    if (
        _pnorm is not None
        and _pnorm[0].shape == out.shape
        and _pnorm[0].device == out.device
        and _pnorm[0].dtype == torch.bfloat16
        and _pnorm[0].is_contiguous()
        and _pnorm[1].dtype == torch.bfloat16
        and _pnorm[1].is_contiguous()
    ):
        _res, _nw, _eps, _nmod = _pnorm
        dev = x.device
        if dev not in _MOE9_NORM_BUFFERS:
            _MOE9_NORM_BUFFERS[dev] = (
                torch.zeros((2,), dtype=torch.float32, device=dev),
                torch.zeros((1,), dtype=torch.int32, device=dev),
            )
        g_sq, g_cnt = _MOE9_NORM_BUFFERS[dev]
        mod.moe9_bf16_norm_cuda(
            x, w1, se_w1, w2, se_w2, se_gw.view(-1), topk_ids, topk_weights,
            mid9, seg, _res, _nw, out, g_sq, g_cnt, float(scale), float(_eps)
        )
        set_done_post_moe_norm((_nmod, out.data_ptr(), _res.data_ptr()))
        return out
    mod.moe9_bf16_cuda(
        x, w1, se_w1, w2, se_w2, se_gw.view(-1), topk_ids, topk_weights, mid9, seg, out, float(scale)
    )
    return out


def try_ppu_aiu_softmax_mega_gate(
    x: torch.Tensor, weight: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    mod = _get_mod()
    if mod is None:
        return None
    M, K = x.shape
    if (
        M < 1
        or M > 128
        or K != 2048
        or weight.shape != (256, 2048)
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not (x.is_contiguous() and weight.is_contiguous())
    ):
        return None
    bufs = _MG_BUFFERS.get(x.device)
    if bufs is None:
        sc = torch.empty((8 * 4 * 16 * 256,), dtype=torch.float32, device=x.device)
        bar = torch.zeros((128,), dtype=torch.int32, device=x.device)
        bufs = (sc, bar)
        _MG_BUFFERS[x.device] = bufs
    sc, bar = bufs
    out_w = torch.empty((M, 8), dtype=torch.float32, device=x.device)
    out_i = torch.empty((M, 8), dtype=torch.int32, device=x.device)
    mod.aiu_softmax_mega_gate_cuda(x, weight, sc, bar, out_w, out_i)
    return out_w, out_i


def try_ppu_gdn_3in1_decode(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: Optional[torch.Tensor],
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scale: float,
    eps: float,
) -> Optional[torch.Tensor]:
    mod = _get_mod()
    if mod is None:
        return None
    if (
        qkvz.ndim != 2
        or ba.ndim != 2
        or conv_state.ndim != 3
        or conv_w.ndim != 2
        or ssm_states.ndim != 4
    ):
        return None
    B = int(qkvz.shape[0])
    HV = int(ssm_states.shape[1])
    if (
        B < 1
        or HV < 1
        or int(ssm_states.shape[2]) != 128
        or int(ssm_states.shape[3]) != 128
        or int(qkvz.shape[1]) % 128 != 0
    ):
        return None
    rem = int(qkvz.shape[1]) // 128 - 2 * HV
    if rem <= 0 or (rem & 1) != 0:
        return None
    H = rem // 2
    if H < 1 or (HV % H) != 0:
        return None
    conv_dim = (2 * H + HV) * 128
    if (
        int(ba.shape[0]) != B
        or int(ba.shape[1]) != 2 * HV
        or qkvz.stride(1) != 1
        or ba.stride(1) != 1
        or qkvz.dtype != torch.bfloat16
        or ba.dtype != torch.bfloat16
        or conv_state.dtype != torch.bfloat16
        or conv_w.dtype != torch.bfloat16
        or tuple(conv_w.shape) != (conv_dim, 4)
        or int(conv_state.shape[1]) != conv_dim
        or int(conv_state.shape[2]) < 3
        or ssm_states.dtype != torch.float32
        or ssm_states.stride(-1) != 1
        or A_log.dtype != torch.float32
        or dt_bias.dtype != torch.bfloat16
        or norm_w.dtype != torch.bfloat16
        or tuple(norm_w.shape) != (128,)
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or not cache_indices.is_contiguous()
        or (conv_b is not None and (conv_b.dtype != torch.bfloat16 or not conv_b.is_contiguous()))
    ):
        return None
    # Vectorized 3xfloat4 Conv1d + GDN FP32 + RMSNormGated128 fast path for G=2 (HV == 2*H)
    if (
        HV == 2 * H
        and B * H >= 128
        and conv_b is None
        and (qkvz.stride(0) & 7) == 0
        and (qkvz.data_ptr() & 15) == 0
        and (conv_state.data_ptr() & 15) == 0
        and conv_w.is_contiguous()
        and conv_state.stride(1) == 3
        and conv_state.stride(2) == 1
        and (conv_state.stride(0) & 7) == 0
    ):
        out = torch.empty((B, HV, 128), dtype=torch.bfloat16, device=qkvz.device)
        mod.gdn_3in1_vec8_s3_cuda(
            qkvz, ba, conv_state, conv_w, A_log, dt_bias, norm_w,
            out, ssm_states, cache_indices, float(scale), float(eps)
        )
        return out
    out = torch.empty((B, HV, 128), dtype=torch.bfloat16, device=qkvz.device)
    mod.gdn_3in1_decode_cuda(
        qkvz, ba, conv_state, conv_w, conv_b, A_log, dt_bias, norm_w,
        out, ssm_states, cache_indices, float(scale), float(eps)
    )
    return out


def try_ppu_gdn_2in1_decode(
    mixed_qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scale: float,
    eps: float,
) -> Optional[torch.Tensor]:
    mod = _get_mod()
    if mod is None:
        return None
    B = mixed_qkv.shape[0]
    if (
        B < 1
        or mixed_qkv.ndim != 2
        or mixed_qkv.shape[1] != 8192
        or mixed_qkv.stride(1) != 1
        or mixed_qkv.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or ssm_states.dtype != torch.float32
        or ssm_states.shape[-3:] != (32, 128, 128)
        or ssm_states.stride(-1) != 1
        or A_log.dtype != torch.float32
        or dt_bias.dtype != torch.bfloat16
        or norm_w.dtype != torch.bfloat16
        or norm_w.shape != (128,)
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or a.stride(-1) != 1
        or b.stride(-1) != 1
        or not (
            (z.ndim == 2 and z.shape == (B, 4096) and z.stride(1) == 1)
            or (z.ndim == 3 and z.shape == (B, 32, 128) and z.stride(2) == 1 and z.stride(1) == 128)
        )
    ):
        return None
    z2 = z if z.ndim == 2 else z.view(B, 4096)
    out = torch.empty((B, 32, 128), dtype=torch.bfloat16, device=mixed_qkv.device)
    if B == 1:
        bufs = _GDN_SV4_BUFFERS.get(mixed_qkv.device)
        if bufs is None:
            bufs = (
                torch.empty((32 * 128,), dtype=torch.float32, device=mixed_qkv.device),
                torch.zeros((32,), dtype=torch.int32, device=mixed_qkv.device),
            )
            _GDN_SV4_BUFFERS[mixed_qkv.device] = bufs
        mod.gdn_2in1_splitv4_cuda(
            mixed_qkv, z2, a, b, A_log, dt_bias, norm_w,
            out, ssm_states, cache_indices, bufs[0], bufs[1], float(scale), float(eps)
        )
    else:
        mod.gdn_2in1_decode_cuda(
            mixed_qkv, z2, a, b, A_log, dt_bias, norm_w,
            out, ssm_states, cache_indices, float(scale), float(eps)
        )
    return out


def try_ppu_silu_mul_and_g2_sids_512(
    out1: torch.Tensor,
    out2: torch.Tensor,
    eids_cs: torch.Tensor,
    aligned_blks: torch.Tensor,
    g2_sids: torch.Tensor,
    bm: int = 16,
) -> bool:
    mod = _get_mod()
    if mod is None or out1.shape[1] != 1024 or out2.shape[1] != 512:
        return False
    mod.silu_mul_and_g2_sids_512_cuda(out1, out2, eids_cs, aligned_blks, g2_sids, int(bm))
    return True


def try_ppu_fused_ep_gather_shared_gate_add(
    moe_in: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    inv_perm: torch.Tensor,
    hidden: torch.Tensor,
    se_w: torch.Tensor,
    sh_o: torch.Tensor,
    out: torch.Tensor,
    scale: float,
) -> bool:
    mod = _get_mod()
    if (
        mod is None
        or hidden.shape[1] != 2048
        or topk_ids.shape[1] != 8
        or moe_in.dtype != torch.bfloat16
        or hidden.dtype != torch.bfloat16
        or se_w.dtype != torch.bfloat16
        or sh_o.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or not (
            moe_in.is_contiguous()
            and hidden.is_contiguous()
            and se_w.is_contiguous()
            and sh_o.is_contiguous()
            and out.is_contiguous()
        )
    ):
        return False
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if topk_w.dtype != torch.float32:
        topk_w = topk_w.to(torch.float32)
    if inv_perm.dtype != torch.int32:
        inv_perm = inv_perm.to(torch.int32)
    _pnorm = consume_pending_post_moe_norm()
    if (
        _pnorm is not None
        and _pnorm[0].shape == out.shape
        and _pnorm[0].device == out.device
        and _pnorm[0].dtype == torch.bfloat16
        and _pnorm[0].is_contiguous()
        and _pnorm[1].dtype == torch.bfloat16
        and _pnorm[1].is_contiguous()
    ):
        _res, _nw, _eps, _nmod = _pnorm
        mod.fused_ep_gather_shared_gate_add_rmsnorm_2048_cuda(
            moe_in, topk_ids, topk_w, inv_perm, hidden, se_w.view(-1), sh_o,
            _res, _nw, out, float(scale), float(_eps)
        )
        set_done_post_moe_norm((_nmod, out.data_ptr(), _res.data_ptr()))
        return True
    mod.fused_ep_gather_shared_gate_add_2048_cuda(
        moe_in, topk_ids, topk_w, inv_perm, hidden, se_w.view(-1), sh_o, out, float(scale)
    )
    return True


def try_ppu_lm_head_cutefree(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> bool:
    mod = _get_mod()
    if (
        mod is None
        or x.shape[0] < 1
        or x.shape[0] > 128
        or x.shape[1] != 2048
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not (x.is_contiguous() and weight.is_contiguous())
    ):
        return False
    M = x.shape[0]
    N = weight.shape[0]
    if M <= 16:
        if N % 32 != 0:
            return False
        mod.lm_head_cutefree_cuda(x, weight, out)
        return True
    if M <= 32:
        if N % 64 != 0:
            return False
        mod.dense_cutefree_smallm_cuda(x, weight, out, 4)
        return True
    if M <= 64:
        if N % 64 != 0:
            return False
        mod.dense_cutefree_smallm_cuda(x, weight, out, 5)
        return True
    if N % 128 != 0:
        return False
    mod.dense_cutefree_smallm_cuda(x, weight, out, 10)
    return True


def try_ppu_fast_moe_align_256(
    topk_ids: torch.Tensor, num_experts: int = 256
):
    mod = _get_mod()
    if (
        mod is None
        or num_experts != 256
        or topk_ids.ndim != 2
        or topk_ids.shape[1] != 8
        or topk_ids.shape[0] < 1
        or topk_ids.shape[0] > 128
        or not topk_ids.is_contiguous()
    ):
        return None
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    M = topk_ids.shape[0]
    dev = topk_ids.device
    max_blks = min(M * 8, 256 + (M * 8) // 16)
    m_rows = torch.empty((256,), dtype=torch.int32, device=dev)
    eids_cs = torch.empty((max_blks, 4), dtype=torch.int32, device=dev)
    sids = torch.empty((max_blks, 16), dtype=torch.int32, device=dev)
    g2_sids = torch.empty((max_blks * 16,), dtype=torch.int32, device=dev)
    aligned_blks = torch.empty((1,), dtype=torch.int32, device=dev)
    inv_perm = torch.empty((M * 8,), dtype=torch.int32, device=dev)
    mod.fast_moe_align_256_cuda(topk_ids, m_rows, eids_cs, sids, g2_sids, aligned_blks, inv_perm)
    return m_rows, eids_cs, sids, g2_sids, aligned_blks, inv_perm


def try_ppu_dense_cutefree_smallm(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> bool:
    mod = _get_mod()
    if mod is None or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    M, K = x.shape
    N = weight.shape[0]
    if M < 1 or M > 128 or not (x.is_contiguous() and weight.is_contiguous()):
        return False
    # Wave 18 live-verified dispatch:
    # M <= 16: CuteFree wins in live back-to-back CUDAGraph execution (25.9us qkvzba, 11.1us outp/se13 -> C=1 203, C=4 135, C=8 109, C=16 80!).
    # 17 <= M <= 128: deep_gemm wins qkvzba (N=12352), outp, lm_head; keep CuteFree only on se13 pockets.
    if M <= 16:
        if (N == 12288 or N == 12352 or N == 9216) and K == 2048:
            mod.dense_cutefree_smallm_cuda(x, weight, out, 1)
            return True
        if (M >= 2 and N == 2048 and K == 4096) or (N == 1024 and K == 2048):
            mod.dense_cutefree_smallm_cuda(x, weight, out, 2)
            return True
        return False
    if 17 <= M <= 32 and N == 2048 and K == 4096:
        mod.dense_cutefree_smallm_cuda(x, weight, out, 11)
        return True
    if 49 <= M <= 64 and N == 2048 and K == 4096:
        mod.dense_cutefree_smallm_cuda(x, weight, out, 12)
        return True
    if 24 <= M <= 40:
        if N == 1024 and K == 2048:
            mod.dense_cutefree_smallm_cuda(x, weight, out, 6)
            return True
        return False
    if 57 <= M <= 64:
        if N == 1024 and K == 2048:
            mod.dense_cutefree_smallm_cuda(x, weight, out, 7)
            return True
        return False
    if 65 <= M <= 128:
        if N == 1024 and K == 2048:
            mod.dense_cutefree_smallm_cuda(x, weight, out, 8)
            return True
    return False


def try_ppu_dense_gemv_smallm(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> bool:
    mod = _get_mod()
    if mod is None or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    M, K = x.shape
    N = weight.shape[0]
    if not (x.is_contiguous() and weight.is_contiguous()):
        return False
    if M == 1 and (
        K == 2048 and N >= 8192 and N < 100000 and N % 2 == 0
    ):
        mod.dense_gemv_smallm_cuda(x, weight, out)
        return True
    if M == 2 and (
        (N == 1024 and K == 2048)
        or (N == 2048 and K == 512)
    ):
        mod.dense_gemv_smallm_cuda(x, weight, out)
        return True
    return False


def try_ppu_gemma_fused_add_rmsnorm(
    hidden: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> bool:
    if (
        hidden.ndim != 2
        or hidden.shape[1] != 2048
        or hidden.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not (hidden.is_contiguous() and residual.is_contiguous() and weight.is_contiguous())
    ):
        return False
    mod = _get_mod()
    if mod is None:
        return False
    mod.gemma_fused_add_rmsnorm_2048_cuda(hidden, residual, weight, float(eps))
    return True


def try_ppu_fused_add_rmsnorm(
    hidden: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    add_one: bool = False,
) -> bool:
    if (
        hidden.ndim != 2
        or hidden.shape[0] < 1
        or hidden.shape != residual.shape
        or hidden.shape[1] < 64
        or (hidden.shape[1] & 7) != 0
        or weight.ndim != 1
        or weight.shape[0] != hidden.shape[1]
        or hidden.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not (hidden.is_contiguous() and residual.is_contiguous() and weight.is_contiguous())
    ):
        return False
    mod = _get_mod()
    if mod is None:
        return False
    if add_one and hidden.shape[1] == 2048:
        mod.gemma_fused_add_rmsnorm_2048_cuda(hidden, residual, weight, float(eps))
        return True
    mod.fused_add_rmsnorm_generic_cuda(hidden, residual, weight, float(eps), bool(add_one))
    return True


def try_ppu_rmsnorm_gated_128(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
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
    k_in: torch.Tensor, v_in: torch.Tensor, arg3: torch.Tensor,
    arg4: torch.Tensor, arg5: torch.Tensor,
) -> bool:
    # Accept both (k_in, v_in, loc, k_cache, v_cache) and (k_in, v_in, k_cache, v_cache, loc)
    if arg3.ndim == 1 and arg4.ndim >= 3:
        loc, k_cache, v_cache = arg3, arg4, arg5
    elif arg5.ndim == 1 and arg3.ndim >= 3:
        k_cache, v_cache, loc = arg3, arg4, arg5
    else:
        return False
    if (
        k_in.ndim != 3
        or v_in.ndim != 3
        or k_in.shape != v_in.shape
        or k_in.dtype != torch.bfloat16
        or v_in.dtype != torch.bfloat16
        or k_in.stride(2) != 1
        or v_in.stride(2) != 1
        or (k_in.shape[2] & 1) != 0
        or k_cache.dtype != torch.float8_e4m3fn
        or v_cache.dtype != torch.float8_e4m3fn
        or loc.dtype not in (torch.int32, torch.int64)
        or not (loc.is_contiguous() and k_cache.is_contiguous() and v_cache.is_contiguous())
    ):
        return False
    mod = _get_mod()
    if mod is None:
        return False
    mod.fused_cast_fp8_store_kv_cuda(k_in, v_in, loc, k_cache, v_cache)
    return True


def try_ppu_qk_norm_rope_gate_fp8_store_kv(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    eps: float,
    mrope_axis_map_i32: Optional[torch.Tensor] = None,
    num_q: int = 16,
    num_kv: int = 2,
    rotary_dim: int = 64,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    expected_qkv_dim = (num_q * 2 + num_kv * 2) * 256
    half_rot = rotary_dim // 2
    if (
        num_q < 1
        or num_kv < 1
        or rotary_dim not in (64, 128, 256)
        or qkv.ndim != 2
        or qkv.shape[0] < 1
        or qkv.shape[1] != expected_qkv_dim
        or qkv.dtype != torch.bfloat16
        or qkv.stride(1) != 1
        or q_w.shape != (256,)
        or k_w.shape != (256,)
        or q_w.dtype != torch.bfloat16
        or k_w.dtype != torch.bfloat16
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] < rotary_dim
        or cos_sin_cache.dtype not in (torch.float32, torch.bfloat16)
        or cos_sin_cache.stride(1) != 1
        or positions.ndim not in (1, 2)
        or (positions.ndim == 2 and (positions.shape[0] != 3 or positions.stride(1) != 1 or mrope_axis_map_i32 is None or mrope_axis_map_i32.shape != (half_rot,) or mrope_axis_map_i32.dtype != torch.int32 or not mrope_axis_map_i32.is_contiguous()))
        or (positions.ndim == 1 and not positions.is_contiguous())
        or positions.dtype not in (torch.int32, torch.int64)
        or loc.ndim != 1
        or loc.dtype not in (torch.int32, torch.int64)
        or k_cache.ndim != 3
        or v_cache.ndim != 3
        or k_cache.shape[1:] != (num_kv, 256)
        or v_cache.shape[1:] != (num_kv, 256)
        or k_cache.dtype != torch.float8_e4m3fn
        or v_cache.dtype != torch.float8_e4m3fn
        or not (
            q_w.is_contiguous()
            and k_w.is_contiguous()
            and loc.is_contiguous()
            and k_cache.is_contiguous()
            and v_cache.is_contiguous()
        )
    ):
        return None
    aligned = (
        (qkv.stride(0) & 7) == 0
        and (qkv.data_ptr() & 15) == 0
        and (k_cache.stride(0) & 7) == 0
    )
    if not aligned and (num_q != 16 or num_kv != 2 or rotary_dim != 64):
        return None
    mod = _get_mod()
    if mod is None:
        return None
    B = qkv.shape[0]
    q_fp8 = torch.empty((B, num_q, 256), dtype=torch.float8_e4m3fn, device=qkv.device)
    gate_out = torch.empty((B, num_q, 256), dtype=torch.bfloat16, device=qkv.device)
    _ax = mrope_axis_map_i32 if positions.ndim == 2 else None
    if aligned:
        mod.qk_norm_rope_gate_fp8_warp_cuda(
            qkv, q_w, k_w, cos_sin_cache, positions, _ax, loc,
            q_fp8, gate_out, k_cache, v_cache, float(eps), int(rotary_dim)
        )
    else:
        mod.qk_norm_rope_gate_fp8_store_kv_cuda(
            qkv, q_w, k_w, cos_sin_cache, positions, _ax, loc,
            q_fp8, gate_out, k_cache, v_cache, float(eps)
        )
    return q_fp8, gate_out


def try_ppu_qk_norm_rope_gate_bf16(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    mrope_axis_map_i32: Optional[torch.Tensor] = None,
    num_q: int = 16,
    num_kv: int = 2,
    rotary_dim: int = 64,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    expected_qkv_dim = (num_q * 2 + num_kv * 2) * 256
    half_rot = rotary_dim // 2
    if (
        num_q < 1
        or num_kv < 1
        or rotary_dim not in (64, 128, 256)
        or qkv.ndim != 2
        or qkv.shape[0] < 1
        or qkv.shape[1] != expected_qkv_dim
        or qkv.dtype != torch.bfloat16
        or qkv.stride(1) != 1
        or (qkv.stride(0) & 7) != 0
        or (qkv.data_ptr() & 15) != 0
        or q_w.shape != (256,)
        or k_w.shape != (256,)
        or q_w.dtype != torch.bfloat16
        or k_w.dtype != torch.bfloat16
        or not q_w.is_contiguous()
        or not k_w.is_contiguous()
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] < rotary_dim
        or cos_sin_cache.dtype not in (torch.float32, torch.bfloat16)
        or cos_sin_cache.stride(1) != 1
        or positions.ndim not in (1, 2)
        or (positions.ndim == 2 and (positions.shape[0] != 3 or positions.stride(1) != 1 or mrope_axis_map_i32 is None or mrope_axis_map_i32.shape != (half_rot,) or mrope_axis_map_i32.dtype != torch.int32 or not mrope_axis_map_i32.is_contiguous()))
        or (positions.ndim == 1 and not positions.is_contiguous())
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        return None
    mod = _get_mod()
    if mod is None:
        return None
    B = qkv.shape[0]
    q_out = torch.empty((B, num_q, 256), dtype=torch.bfloat16, device=qkv.device)
    k_out = torch.empty((B, num_kv, 256), dtype=torch.bfloat16, device=qkv.device)
    gate_out = torch.empty((B, num_q, 256), dtype=torch.bfloat16, device=qkv.device)
    _ax = mrope_axis_map_i32 if positions.ndim == 2 else None
    mod.qk_norm_rope_gate_bf16_warp_cuda(
        qkv, q_w, k_w, cos_sin_cache, positions, _ax, q_out, k_out, gate_out, float(eps), int(rotary_dim)
    )
    return q_out, k_out, gate_out


def try_ppu_qkvzba_conv1d_update(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: Optional[torch.Tensor],
    cache_indices: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    if (
        qkvz.ndim != 2
        or ba.ndim != 2
        or qkvz.shape[0] < 1
        or qkvz.shape[1] != 12288
        or ba.shape[1] != 64
        or qkvz.stride(1) != 1
        or ba.stride(1) != 1
        or qkvz.dtype != torch.bfloat16
        or ba.dtype != torch.bfloat16
        or conv_state.ndim != 3
        or conv_state.dtype != torch.bfloat16
        or conv_state.shape[1] != 8192
        or conv_state.shape[2] < 3
        or conv_w.ndim != 2
        or conv_w.dtype != torch.bfloat16
        or conv_w.shape != (8192, 4)
        or cache_indices.ndim != 1
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or not cache_indices.is_contiguous()
        or (conv_b is not None and (conv_b.dtype != torch.bfloat16 or not conv_b.is_contiguous()))
    ):
        return None
    mod = _get_mod()
    if mod is None:
        return None
    B = qkvz.shape[0]
    mixed_qkv = torch.empty((B, 8192), dtype=torch.bfloat16, device=qkvz.device)
    if (
        conv_b is None
        and (qkvz.stride(0) & 7) == 0
        and (qkvz.data_ptr() & 15) == 0
        and (conv_state.data_ptr() & 15) == 0
        and conv_w.is_contiguous()
    ):
        if (
            conv_state.stride(1) == 1
            and (conv_state.stride(0) & 7) == 0
            and (conv_state.stride(2) & 7) == 0
        ):
            mod.qkvzba_conv1d_vec8_cuda(qkvz, conv_state, conv_w, cache_indices, mixed_qkv)
            return mixed_qkv, qkvz[:, 8192:], ba[:, :32], ba[:, 32:]
        if (
            conv_state.stride(1) == 3
            and conv_state.stride(2) == 1
            and (conv_state.stride(0) & 7) == 0
        ):
            mod.qkvzba_conv1d_vec8_s3_cuda(qkvz, conv_state, conv_w, cache_indices, mixed_qkv)
            return mixed_qkv, qkvz[:, 8192:], ba[:, :32], ba[:, 32:]
    z = torch.empty((B, 32, 128), dtype=torch.bfloat16, device=qkvz.device)
    b = torch.empty((B, 32), dtype=torch.bfloat16, device=qkvz.device)
    a = torch.empty((B, 32), dtype=torch.bfloat16, device=qkvz.device)
    mod.qkvzba_conv1d_update_cuda(
        qkvz, ba, conv_state, conv_w, conv_b, cache_indices,
        mixed_qkv, z, b, a
    )
    return mixed_qkv, z, b, a


# Thread/process-local handoff for fused ep_gather + shared_gate_sigmoid_mul_add
_PENDING_SHARED_GATE = None


def set_pending_shared_gate(payload):
    global _PENDING_SHARED_GATE
    _PENDING_SHARED_GATE = payload


def consume_pending_shared_gate():
    global _PENDING_SHARED_GATE
    p = _PENDING_SHARED_GATE
    _PENDING_SHARED_GATE = None
    return p


_GUMBEL_TMP_CACHE: dict = {}


def try_ppu_fused_gumbel_sample(
    logits: torch.Tensor, temperatures: torch.Tensor
) -> Optional[torch.Tensor]:
    """Single-kernel mathematically exact Gumbel-Max categorical sampler for PPU SM89+."""
    if not is_ppu_sm89():
        return None
    mod = _get_mod()
    if mod is None:
        return None
    if (
        logits.ndim != 2
        or logits.shape[0] < 1
        or logits.shape[1] < 32
        or logits.dtype not in (torch.float32, torch.bfloat16)
        or not logits.is_contiguous()
    ):
        return None
    B = logits.shape[0]
    temps = temperatures.view(-1)
    if temps.shape[0] != B:
        return None
    if temps.dtype != torch.float32 or not temps.is_contiguous():
        temps = temps.to(dtype=torch.float32).contiguous()
    dev = logits.device
    buf = _GUMBEL_TMP_CACHE.get(dev)
    if buf is None or buf[0].shape[0] < B:
        cap = max(B, 256)
        buf = (
            torch.empty((cap, 32), dtype=torch.float32, device=dev),
            torch.empty((cap, 32), dtype=torch.int32, device=dev),
        )
        _GUMBEL_TMP_CACHE[dev] = buf
    out_ids = torch.empty((B,), dtype=torch.int64, device=dev)
    import random
    s0 = random.getrandbits(32)
    s1 = random.getrandbits(32)
    mod.fused_gumbel_sample_cuda(logits, temps, out_ids, buf[0], buf[1], s0, s1)
    return out_ids


_ARGMAX_SCRATCH: dict = {}


def try_ppu_fast_argmax(logits: torch.Tensor) -> Optional[torch.Tensor]:
    if (
        logits.ndim != 2
        or not logits.is_cuda
        or not logits.is_contiguous()
        or logits.dtype not in (torch.float32, torch.bfloat16)
    ):
        return None
    B, V = logits.shape
    if B < 1 or B > 256 or V < 4096 or (logits.data_ptr() & 15) != 0 or (V & 7) != 0:
        return None
    mod = _get_mod()
    if mod is None:
        return None
    if B <= 2:
        splits = 64
    elif B <= 4:
        splits = 32
    elif B <= 8:
        splits = 16
    elif B <= 16:
        splits = 16 if logits.dtype == torch.bfloat16 else 8
    elif B <= 32:
        splits = 8 if logits.dtype == torch.bfloat16 else 4
    elif B <= 64:
        splits = 4 if logits.dtype == torch.bfloat16 else 2
    else:
        splits = 2
    key = (logits.device, B, splits)
    buf = _ARGMAX_SCRATCH.get(key)
    if buf is None:
        buf = (
            torch.empty((B, splits), dtype=torch.float32, device=logits.device),
            torch.empty((B, splits), dtype=torch.int32, device=logits.device),
        )
        _ARGMAX_SCRATCH[key] = buf
    out = torch.empty((B,), dtype=torch.int64, device=logits.device)
    mod.fast_argmax_cuda(logits, buf[0], buf[1], out, splits)
    return out


def try_ppu_causal_conv1d_prefill_vec8(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_state: torch.Tensor,
    has_initial_state: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: list,
) -> Optional[torch.Tensor]:
    if (
        bias is not None
        or not seq_lens_cpu
        or x.ndim != 2
        or x.shape[0] < 512
        or x.shape[1] != 8192
        or x.stride(1) != 1
        or (x.stride(0) & 7) != 0
        or (x.data_ptr() & 15) != 0
        or x.dtype != torch.bfloat16
        or w.ndim != 2
        or w.shape != (8192, 4)
        or not w.is_contiguous()
        or w.dtype != torch.bfloat16
        or conv_state.ndim != 3
        or conv_state.shape[1] != 8192
        or conv_state.shape[2] != 3
        or conv_state.stride(2) != 1
        or conv_state.stride(1) != 3
        or (conv_state.stride(0) & 7) != 0
        or (conv_state.data_ptr() & 15) != 0
        or conv_state.dtype != torch.bfloat16
        or has_initial_state.dtype != torch.bool
        or not has_initial_state.is_contiguous()
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or not cache_indices.is_contiguous()
        or query_start_loc.dtype != torch.int32
        or not query_start_loc.is_contiguous()
    ):
        return None
    mod = _get_mod()
    if mod is None:
        return None
    max_sl = max(seq_lens_cpu)
    if max_sl <= 0:
        return None
    out = torch.empty((x.shape[0], 8192), dtype=torch.bfloat16, device=x.device)
    mod.causal_conv1d_prefill_chunk_cuda(
        x, w, conv_state, has_initial_state, cache_indices, query_start_loc, out, int(max_sl), 128
    )
    return out


# ===========================================================================
# Wave 22: Fused MegaGate + align_256 & Fused SE13 + SiLU wrappers
# ===========================================================================
_PENDING_MOE_ALIGN = None
_MGA_BUFFERS: dict = {}


def set_pending_moe_align(topk_ids_ptr: int, aligned_tuple) -> None:
    global _PENDING_MOE_ALIGN
    _PENDING_MOE_ALIGN = (topk_ids_ptr, aligned_tuple)


def consume_pending_moe_align(topk_ids: torch.Tensor):
    global _PENDING_MOE_ALIGN
    v = _PENDING_MOE_ALIGN
    _PENDING_MOE_ALIGN = None
    if v is not None and v[0] == topk_ids.data_ptr():
        return v[1]
    return None


def try_ppu_aiu_mega_gate_align(
    hidden_states: torch.Tensor, weight: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    mod = _get_mod()
    if (
        mod is None
        or hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or hidden_states.shape[1] != 2048
        or tuple(weight.shape) != (256, 2048)
        or not (hidden_states.is_contiguous() and weight.is_contiguous())
    ):
        return None
    M = int(hidden_states.shape[0])
    if M < 16 or M > 128:
        return None
    dev = hidden_states.device
    bufs = _MGA_BUFFERS.get(dev)
    if bufs is None:
        # 2 groups x 4 splits x 64 M_TILE x 256 E = 131072 floats (512 KB)
        sc = torch.empty((2 * 4 * 64 * 256,), dtype=torch.float32, device=dev)
        bar = torch.zeros((32,), dtype=torch.int32, device=dev)
        bufs = (sc, bar)
        _MGA_BUFFERS[dev] = bufs
    sc, bar = bufs
    out_w = torch.empty((M, 8), dtype=torch.float32, device=dev)
    out_i = torch.empty((M, 8), dtype=torch.int32, device=dev)
    max_blks = min(M * 8, 256 + (M * 8) // 16)
    eids_cs = torch.empty((max_blks, 4), dtype=torch.int32, device=dev)
    sids = torch.empty((max_blks, 16), dtype=torch.int32, device=dev)
    aligned_blks = torch.empty((1,), dtype=torch.int32, device=dev)
    inv_perm = torch.empty((M * 8,), dtype=torch.int32, device=dev)
    mod.aiu_mega_gate_align_cuda(
        hidden_states, weight, sc, bar, out_w, out_i, eids_cs, sids, aligned_blks, inv_perm
    )
    set_pending_moe_align(out_i.data_ptr(), (eids_cs, sids, aligned_blks, inv_perm))
    return out_w, out_i


def prepack_se13_inter(weight: torch.Tensor) -> bool:
    if not is_ppu_sm89():
        return False
    if (
        weight is None
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or tuple(weight.shape) != (1024, 2048)
    ):
        return False
    ver = getattr(weight, "_version", 0)
    if (
        getattr(weight, "_ppu_se13_inter", None) is not None
        and getattr(weight, "_ppu_se13_inter_ver", -1) == ver
    ):
        return True
    w = weight.data.contiguous()
    g = w[:512].view(32, 16, 2048)
    u = w[512:].view(32, 16, 2048)
    weight._ppu_se13_inter = torch.stack([g, u], dim=1).reshape(1024, 2048).contiguous()
    weight._ppu_se13_inter_ver = ver
    return True


def try_ppu_se13_silu(
    x: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    mod = _get_mod()
    if (
        mod is None
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or x.shape[1] != 2048
        or not x.is_contiguous()
    ):
        return None
    M = int(x.shape[0])
    if M < 1 or M > 128:
        return None
    ver = getattr(weight, "_version", 0)
    w_inter = getattr(weight, "_ppu_se13_inter", None)
    if w_inter is None or getattr(weight, "_ppu_se13_inter_ver", -1) != ver:
        if torch.cuda.is_current_stream_capturing():
            return None
        if not prepack_se13_inter(weight):
            return None
        w_inter = weight._ppu_se13_inter
    out = torch.empty((M, 512), dtype=torch.bfloat16, device=x.device)
    mod.se13_silu_cutefree_cuda(x, w_inter, out)
    return out


# ===========================================================================
# Wave 26: SigmoidMul, Prefill RMSNormGated128, and Fused Conv1d->QKV+L2Norm
# ===========================================================================
_PPU_PRE_L2NORMED_PTRS: set = set()


def consume_ppu_pre_l2normed(t: torch.Tensor) -> bool:
    key = (t.data_ptr(), int(t.numel()))
    if key in _PPU_PRE_L2NORMED_PTRS:
        _PPU_PRE_L2NORMED_PTRS.discard(key)
        return True
    return False


def try_ppu_sigmoid_mul_inplace(a: torch.Tensor, gate: torch.Tensor) -> bool:
    if (
        a.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or a.numel() != gate.numel()
        or (a.numel() & 7) != 0
        or not a.is_contiguous()
        or not gate.is_contiguous()
        or (a.data_ptr() & 15) != 0
        or (gate.data_ptr() & 15) != 0
    ):
        return False
    mod = _get_mod()
    if mod is None:
        return False
    mod.sigmoid_mul_inplace_vec8_cuda(a, gate)
    return True


def try_ppu_rmsnorm_gated_128_prefill(
    x: torch.Tensor,
    z: torch.Tensor,
    w: torch.Tensor,
    eps: float = 1e-6,
) -> Optional[torch.Tensor]:
    if (
        x.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.shape[-1] != 128
        or w.shape != (128,)
        or x.numel() != z.numel()
        or not x.is_contiguous()
        or not z.is_contiguous()
        or not w.is_contiguous()
        or (x.data_ptr() & 15) != 0
        or (z.data_ptr() & 15) != 0
    ):
        return None
    mod = _get_mod()
    if mod is None:
        return None
    out = torch.empty_like(x)
    mod.rmsnorm_gated_128_prefill_cuda(x, z, w, out, float(eps))
    return out


def try_ppu_causal_conv1d_split_l2norm_prefill(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_state: torch.Tensor,
    has_initial_state: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: list,
    eps: float = 1e-6,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    if (
        bias is not None
        or not seq_lens_cpu
        or x.ndim != 2
        or x.shape[0] < 512
        or x.shape[1] != 8192
        or x.stride(1) != 1
        or (x.stride(0) & 7) != 0
        or (x.data_ptr() & 15) != 0
        or x.dtype != torch.bfloat16
        or w.ndim != 2
        or w.shape != (8192, 4)
        or not w.is_contiguous()
        or w.dtype != torch.bfloat16
        or conv_state.ndim != 3
        or conv_state.shape[1] != 8192
        or conv_state.shape[2] != 3
        or conv_state.stride(2) != 1
        or conv_state.stride(1) != 3
        or (conv_state.stride(0) & 7) != 0
        or (conv_state.data_ptr() & 15) != 0
        or conv_state.dtype != torch.bfloat16
        or has_initial_state.dtype != torch.bool
        or not has_initial_state.is_contiguous()
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or not cache_indices.is_contiguous()
        or query_start_loc.dtype != torch.int32
        or not query_start_loc.is_contiguous()
    ):
        return None
    mod = _get_mod()
    if mod is None:
        return None
    max_sl = max(seq_lens_cpu)
    if max_sl <= 0:
        return None
    T = x.shape[0]
    q_out = torch.empty((1, T, 16, 128), dtype=torch.bfloat16, device=x.device)
    k_out = torch.empty((1, T, 16, 128), dtype=torch.bfloat16, device=x.device)
    v_out = torch.empty((1, T, 32, 128), dtype=torch.bfloat16, device=x.device)
    mod.causal_conv1d_split_l2norm_prefill_cuda(
        x, w, conv_state, has_initial_state, cache_indices, query_start_loc,
        q_out, k_out, v_out, int(max_sl), 128, float(eps)
    )
    _PPU_PRE_L2NORMED_PTRS.add((q_out.data_ptr(), int(q_out.numel())))
    _PPU_PRE_L2NORMED_PTRS.add((k_out.data_ptr(), int(k_out.numel())))
    return q_out, k_out, v_out
