"""Hand-tuned PPU-890P CUDA C++ kernels for Kimi-K3.1-Pro (Prefill + Decode).

Provides three CUDA-Graph-safe, zero-register-spill kernels compiled via hgcc:
  1. attn_res_fused_ppu: vectorized float4 (bf16x8) online-softmax Attention
     Residual aggregation + fused output RMSNorm (replaces Triton
     _aggregate_sm8x_kernel for H=7168).
  2. ep_gather_ppu: vectorized float4 MoE top-k gather-accumulate with
     small-batch high-occupancy split along H (replaces Triton
     _fwd_kernel_ep_gather).
  3. situ_and_mul_post_quant_mxfp4_ppu: fused Kimi-K3 SiTU activation
     (__ppu_tanhf + __ppu_sgmdf) + group-32 MXFP4 quantization (eliminates
     intermediate BF16 HBM round-trip on all 92 MoE layers).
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

logger = logging.getLogger(__name__)

_MOD = None
_MOD_FAILED = False
_MOD_LOCK = threading.Lock()

_CPP_HDR = r"""
#include <torch/extension.h>
void attn_res_fused_ppu_cuda(
    torch::Tensor prefix_sum,
    torch::Tensor delta,
    torch::Tensor prefix_out,
    torch::Tensor bank,
    torch::Tensor cw,
    torch::Tensor out_weight,
    torch::Tensor out,
    int64_t nvb,
    double eps,
    bool has_delta,
    bool write_bank);

void ep_gather_ppu_cuda(
    torch::Tensor input_tensor,
    torch::Tensor recv_topk_ids,
    torch::Tensor recv_topk_weight,
    torch::Tensor input_index,
    torch::Tensor output_tensor,
    double routed_scaling_factor);

void situ_and_mul_post_quant_mxfp4_ppu_cuda(
    torch::Tensor gateup,
    torch::Tensor out_quant,
    torch::Tensor out_scale,
    double beta,
    double linear_beta,
    bool has_linear_beta);

void attn_res_fused_prefill_ppu_cuda(
    torch::Tensor prefix_sum,
    torch::Tensor delta,
    torch::Tensor prefix_out,
    torch::Tensor bank,
    torch::Tensor cw,
    torch::Tensor out_weight,
    torch::Tensor out,
    int64_t nvb,
    double eps,
    bool has_delta,
    bool write_bank);

void split_qkv_transpose_l2norm_ppu_cuda(
    torch::Tensor conv_out_dt,
    torch::Tensor q_out,
    torch::Tensor k_out,
    torch::Tensor v_out,
    int64_t num_heads,
    double eps);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ float ppu_tanhf_fast(float x) {
#if defined(__HGGC_ARCH__)
    return __ppu_tanhf(x);
#else
    return tanhf(x);
#endif
}

__device__ __forceinline__ float ppu_sigmoidf_fast(float x) {
#if defined(__HGGC_ARCH__)
    return __ppu_sgmdf(x);
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void load_bf16x16_to_fp32(const __nv_bfloat16* ptr, float out[16]) {
    const float4 v0 = *reinterpret_cast<const float4*>(ptr);
    const float4 v1 = *reinterpret_cast<const float4*>(ptr + 8);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b0[i]);
        out[2 * i]     = f0.x;
        out[2 * i + 1] = f0.y;
        float2 f1 = __bfloat1622float2(b1[i]);
        out[8 + 2 * i]     = f1.x;
        out[8 + 2 * i + 1] = f1.y;
    }
}

__device__ __forceinline__ void store_fp32_to_bf16x16(__nv_bfloat16* ptr, const float in[16]) {
    float4 v0, v1;
    __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&v0);
    __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        b0[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
        b1[i] = __floats2bfloat162_rn(in[8 + 2 * i], in[8 + 2 * i + 1]);
    }
    *reinterpret_cast<float4*>(ptr) = v0;
    *reinterpret_cast<float4*>(ptr + 8) = v1;
}

__device__ __forceinline__ void round_bf16x16(float v[16]) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = __bfloat162float(__float2bfloat16_rn(v[i]));
    }
}

// ============================================================================
// 1. AttnRes Fused Aggregation + Output RMSNorm (H = 7168)
//    448 threads = 14 warps, 16 elements/thread = 2x float4 -> zero spills!
// ============================================================================
template <bool kHasDelta, bool kWriteBank>
__global__ __launch_bounds__(448) void attn_res_fused_h7168_kernel(
    const __nv_bfloat16* __restrict__ prefix_sum,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16* __restrict__ prefix_out,
    __nv_bfloat16* __restrict__ bank,
    const __nv_bfloat16* __restrict__ cw,
    const __nv_bfloat16* __restrict__ out_weight,
    __nv_bfloat16* __restrict__ out,
    int64_t stride_pm,
    int64_t stride_dm,
    int64_t stride_bm,
    int64_t stride_bb,
    int64_t stride_om,
    int nvb,
    float eps) {
    constexpr int kH = 7168;
    constexpr float kInvH = 1.0f / 7168.0f;
    constexpr int kWarps = 14;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int col = tid * 16;

    __shared__ float s_sq[kWarps];
    __shared__ float s_dot[kWarps];
    __shared__ float s_old_scale;
    __shared__ float s_scale;
    __shared__ float s_max_score;
    __shared__ float s_denom;
    __shared__ float s_out_inv_rms;

    // Load prefix_sum (+ optional delta, rounded to BF16 to match Triton exactly)
    float up[16];
    load_bf16x16_to_fp32(prefix_sum + (int64_t)t * stride_pm + col, up);
    if constexpr (kHasDelta) {
        float d[16];
        load_bf16x16_to_fp32(delta + (int64_t)t * stride_dm + col, d);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            up[i] = __bfloat162float(__float2bfloat16_rn(up[i] + d[i]));
        }
        store_fp32_to_bf16x16(prefix_out + (int64_t)t * stride_pm + col, up);
    }
    if constexpr (kWriteBank) {
        store_fp32_to_bf16x16(
            bank + (int64_t)t * stride_bm + (int64_t)nvb * stride_bb + col, up);
    }

    float mixed[16];
    if (nvb == 0) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            mixed[i] = up[i];
        }
    } else {
        float cw_f[16];
        load_bf16x16_to_fp32(cw + col, cw_f);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            mixed[i] = 0.0f;
        }
        if (tid == 0) {
            s_max_score = -1.0e30f;
            s_denom = 0.0f;
        }
        __syncthreads();

        const __nv_bfloat16* bank_t = bank + (int64_t)t * stride_bm;

        for (int r = 0; r <= nvb; ++r) {
            float v[16];
            if (r < nvb) {
                load_bf16x16_to_fp32(bank_t + (int64_t)r * stride_bb + col, v);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    v[i] = up[i];
                }
            }

            float l_sq = 0.0f;
            float l_dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                l_sq += v[i] * v[i];
                l_dot += v[i] * cw_f[i];
            }
            l_sq = warp_reduce_sum(l_sq);
            l_dot = warp_reduce_sum(l_dot);
            if (lane == 0) {
                s_sq[warp_id] = l_sq;
                s_dot[warp_id] = l_dot;
            }
            __syncthreads();

            if (warp_id == 0) {
                float w_sq = (lane < kWarps) ? s_sq[lane] : 0.0f;
                float w_dot = (lane < kWarps) ? s_dot[lane] : 0.0f;
                w_sq = warp_reduce_sum(w_sq);
                w_dot = warp_reduce_sum(w_dot);
                if (lane == 0) {
                    const float inv_rms = rsqrtf(w_sq * kInvH + eps);
                    const float score = w_dot * inv_rms;
                    const float cur_max = s_max_score;
                    const float new_max = fmaxf(cur_max, score);
                    const float old_sc = (r == 0) ? 0.0f : expf(cur_max - new_max);
                    const float sc = expf(score - new_max);
                    s_denom = s_denom * old_sc + sc;
                    s_max_score = new_max;
                    s_old_scale = old_sc;
                    s_scale = sc;
                }
            }
            __syncthreads();

            const float old_sc = s_old_scale;
            const float sc = s_scale;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                mixed[i] = mixed[i] * old_sc + sc * v[i];
            }
        }

        const float inv_denom = 1.0f / s_denom;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            mixed[i] *= inv_denom;
        }
    }

    // Output RMSNorm
    float out_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        out_sq += mixed[i] * mixed[i];
    }
    out_sq = warp_reduce_sum(out_sq);
    if (lane == 0) {
        s_sq[warp_id] = out_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float w_sq = (lane < kWarps) ? s_sq[lane] : 0.0f;
        w_sq = warp_reduce_sum(w_sq);
        if (lane == 0) {
            s_out_inv_rms = rsqrtf(w_sq * kInvH + eps);
        }
    }
    __syncthreads();

    const float out_inv_rms = s_out_inv_rms;
    float ow[16];
    load_bf16x16_to_fp32(out_weight + col, ow);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        mixed[i] = mixed[i] * out_inv_rms * ow[i];
    }
    store_fp32_to_bf16x16(out + (int64_t)t * stride_om + col, mixed);
}

// ============================================================================
// 2. Vectorized PPU ep_gather (float4 = bf16x8, supports arbitrary H%8==0)
// ============================================================================
template <typename IdT, typename IdxT, typename WtT, int kBlockThreads>
__global__ __launch_bounds__(kBlockThreads) void ep_gather_ppu_kernel(
    const __nv_bfloat16* __restrict__ input_tensor,
    const IdT* __restrict__ recv_topk_ids,
    const WtT* __restrict__ recv_topk_weight,
    const IdxT* __restrict__ input_index,
    __nv_bfloat16* __restrict__ output_tensor,
    int64_t stride_in0,
    int64_t stride_id0,
    int64_t stride_w0,
    int64_t stride_idx0,
    int64_t stride_out0,
    int num_tokens,
    int hidden_size,
    int topk,
    float scale) {
    const int col = (blockIdx.x * kBlockThreads + threadIdx.x) * 8;
    const int tid = threadIdx.x;

    __shared__ int64_t s_src[32];
    __shared__ float s_w[32];

    for (int t = blockIdx.y; t < num_tokens; t += gridDim.y) {
        if (tid < topk) {
            const IdT eid = recv_topk_ids[(int64_t)t * stride_id0 + tid];
            if (eid >= 0) {
                s_src[tid] = static_cast<int64_t>(input_index[(int64_t)t * stride_idx0 + tid]);
                s_w[tid] = static_cast<float>(recv_topk_weight[(int64_t)t * stride_w0 + tid]) * scale;
            } else {
                s_src[tid] = -1;
                s_w[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (col + 8 <= hidden_size) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < topk; ++k) {
                const int64_t row = s_src[k];
                if (row >= 0) {
                    const float w = s_w[k];
                    const float4 v = *reinterpret_cast<const float4*>(
                        input_tensor + row * stride_in0 + col);
                    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(b[i]);
                        acc[2 * i]     += w * f.x;
                        acc[2 * i + 1] += w * f.y;
                    }
                }
            }
            float4 out_v;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ob[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
            }
            *reinterpret_cast<float4*>(output_tensor + (int64_t)t * stride_out0 + col) = out_v;
        }
        __syncthreads();
    }
}

// ============================================================================
// 3. Fused SiTU + Group-32 MXFP4 Quantization (matches downcast_to_mxfp4)
//    4 threads per group-32 (8 elems/thread = 1 float4), zero smem, zero sync!
// ============================================================================
__device__ __forceinline__ uint32_t pack_4xe2m1x2(
    float q0, float q1, float q2, float q3,
    float q4, float q5, float q6, float q7) {
    uint32_t packed;
    asm volatile(
        "{\n\t"
        ".reg .b8 r0, r1, r2, r3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 r0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 r1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 r2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 r3, %8, %7;\n\t"
        "mov.b32 %0, {r0, r1, r2, r3};\n\t"
        "}\n"
        : "=r"(packed)
        : "f"(q0), "f"(q1), "f"(q2), "f"(q3), "f"(q4), "f"(q5), "f"(q6), "f"(q7));
    return packed;
}

template <bool kHasLinearBeta>
__global__ __launch_bounds__(128) void situ_and_mul_post_quant_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__ out_quant,
    uint8_t* __restrict__ out_scale_bytes,
    int64_t stride_in_n,
    int64_t stride_out_n,
    int64_t stride_scale_p_bytes,
    int64_t stride_scale_n_bytes,
    int N_tokens,
    int H,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta) {
    // Each thread handles 8 elements; 4 consecutive threads = 1 group of 32.
    const int tid = threadIdx.x;
    const int col = (blockIdx.x * blockDim.x + tid) * 8;
    if (col >= H) return;

    const int group_idx = col >> 5;          // col / 32
    const int lane_in_group = tid & 3;       // 0..3
    const int scale_pair_idx = group_idx >> 1;
    const int scale_lo_hi = group_idx & 1;

    for (int t = blockIdx.y; t < N_tokens; t += gridDim.y) {
        const __nv_bfloat16* row = input + (int64_t)t * stride_in_n;
        const float4 vg = *reinterpret_cast<const float4*>(row + col);
        const float4 vu = *reinterpret_cast<const float4*>(row + H + col);
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
        const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&vu);

        __nv_bfloat162 prod_v2[4];
        __nv_bfloat162 absmax_v2 = __float2bfloat162_rn(0.0f);

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 gf = __bfloat1622float2(bg[i]);
            float2 uf = __bfloat1622float2(bu[i]);

            float g0 = beta * ppu_tanhf_fast(gf.x * inv_beta) * ppu_sigmoidf_fast(gf.x);
            float g1 = beta * ppu_tanhf_fast(gf.y * inv_beta) * ppu_sigmoidf_fast(gf.y);
            float u0 = uf.x;
            float u1 = uf.y;
            if constexpr (kHasLinearBeta) {
                u0 = linear_beta * ppu_tanhf_fast(uf.x * inv_linear_beta);
                u1 = linear_beta * ppu_tanhf_fast(uf.y * inv_linear_beta);
            }
            prod_v2[i] = __floats2bfloat162_rn(g0 * u0, g1 * u1);
            absmax_v2 = __hmax2(absmax_v2, __habs2(prod_v2[i]));
        }

        float local_absmax = fmaxf(
            __bfloat162float(__low2bfloat16(absmax_v2)),
            __bfloat162float(__high2bfloat16(absmax_v2)));
        // Group-32 max across 4 threads (offsets 2 and 1)
        local_absmax = fmaxf(local_absmax, __shfl_xor_sync(0xFFFFFFFFu, local_absmax, 2));
        local_absmax = fmaxf(local_absmax, __shfl_xor_sync(0xFFFFFFFFu, local_absmax, 1));
        local_absmax = fmaxf(local_absmax, 1e-10f);

        // UE8M0 scale (exact match to silu_and_mul_post_quant_mxfp4.cuh)
        const float dequant_scale = local_absmax * (1.0f / 6.0f);
        const uint32_t ds_u32 = __float_as_uint(dequant_scale);
        const uint32_t ds_e8m0 = (ds_u32 + 0x007FFFFFu) & 0x7F800000u;
        const float quant_scale = __uint_as_float(0x7F000000u - ds_e8m0);
        const uint8_t scale_byte = static_cast<uint8_t>(ds_e8m0 >> 23);

        const __nv_bfloat162 qs_v2 = __float2bfloat162_rn(quant_scale);
        float q[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 s = __hmul2(prod_v2[i], qs_v2);
            float2 sf = __bfloat1622float2(s);
            q[2 * i]     = sf.x;
            q[2 * i + 1] = sf.y;
        }

        const uint32_t packed = pack_4xe2m1x2(
            q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
        *reinterpret_cast<uint32_t*>(out_quant + (int64_t)t * stride_out_n + (col >> 1)) = packed;

        if (lane_in_group == 0) {
            out_scale_bytes[
                (int64_t)scale_pair_idx * stride_scale_p_bytes
                + (int64_t)t * stride_scale_n_bytes
                + scale_lo_hi] = scale_byte;
        }
    }
}

}  // namespace

void attn_res_fused_ppu_cuda(
    torch::Tensor prefix_sum,
    torch::Tensor delta,
    torch::Tensor prefix_out,
    torch::Tensor bank,
    torch::Tensor cw,
    torch::Tensor out_weight,
    torch::Tensor out,
    int64_t nvb,
    double eps,
    bool has_delta,
    bool write_bank) {
    const int T = static_cast<int>(prefix_sum.size(0));
    if (T <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* p_ptr = reinterpret_cast<const __nv_bfloat16*>(prefix_sum.data_ptr());
    const auto* d_ptr = has_delta ? reinterpret_cast<const __nv_bfloat16*>(delta.data_ptr()) : nullptr;
    auto* po_ptr = reinterpret_cast<__nv_bfloat16*>(prefix_out.data_ptr());
    auto* b_ptr = reinterpret_cast<__nv_bfloat16*>(bank.data_ptr());
    const auto* cw_ptr = reinterpret_cast<const __nv_bfloat16*>(cw.data_ptr());
    const auto* ow_ptr = reinterpret_cast<const __nv_bfloat16*>(out_weight.data_ptr());
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    const int64_t spm = prefix_sum.stride(0);
    const int64_t sdm = has_delta ? delta.stride(0) : 0;
    const int64_t sbm = bank.stride(0);
    const int64_t sbb = bank.stride(1);
    const int64_t som = out.stride(0);
    const float feps = static_cast<float>(eps);

    if (has_delta && write_bank) {
        attn_res_fused_h7168_kernel<true, true><<<T, 448, 0, stream>>>(
            p_ptr, d_ptr, po_ptr, b_ptr, cw_ptr, ow_ptr, o_ptr,
            spm, sdm, sbm, sbb, som, (int)nvb, feps);
    } else if (has_delta && !write_bank) {
        attn_res_fused_h7168_kernel<true, false><<<T, 448, 0, stream>>>(
            p_ptr, d_ptr, po_ptr, b_ptr, cw_ptr, ow_ptr, o_ptr,
            spm, sdm, sbm, sbb, som, (int)nvb, feps);
    } else if (!has_delta && write_bank) {
        attn_res_fused_h7168_kernel<false, true><<<T, 448, 0, stream>>>(
            p_ptr, d_ptr, po_ptr, b_ptr, cw_ptr, ow_ptr, o_ptr,
            spm, sdm, sbm, sbb, som, (int)nvb, feps);
    } else {
        attn_res_fused_h7168_kernel<false, false><<<T, 448, 0, stream>>>(
            p_ptr, d_ptr, po_ptr, b_ptr, cw_ptr, ow_ptr, o_ptr,
            spm, sdm, sbm, sbb, som, (int)nvb, feps);
    }
}

template <typename IdT, typename IdxT, typename WtT>
void dispatch_ep_gather(
    torch::Tensor input_tensor,
    torch::Tensor recv_topk_ids,
    torch::Tensor recv_topk_weight,
    torch::Tensor input_index,
    torch::Tensor output_tensor,
    float scale) {
    const int num_tokens = static_cast<int>(output_tensor.size(0));
    const int hidden_size = static_cast<int>(input_tensor.size(1));
    const int topk = static_cast<int>(recv_topk_ids.size(1));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const auto* in_ptr = reinterpret_cast<const __nv_bfloat16*>(input_tensor.data_ptr());
    const auto* id_ptr = recv_topk_ids.data_ptr<IdT>();
    const auto* w_ptr = recv_topk_weight.data_ptr<WtT>();
    const auto* idx_ptr = input_index.data_ptr<IdxT>();
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output_tensor.data_ptr());

    const int64_t sin0 = input_tensor.stride(0);
    const int64_t sid0 = recv_topk_ids.stride(0);
    const int64_t sw0 = recv_topk_weight.stride(0);
    const int64_t sidx0 = input_index.stride(0);
    const int64_t sout0 = output_tensor.stride(0);

    if (num_tokens <= 32) {
        constexpr int kThreads = 64;  // 512 elems/CTA -> 7 CTAs/token for H=3584 (high SM occupancy!)
        const int gx = (hidden_size + kThreads * 8 - 1) / (kThreads * 8);
        dim3 grid(gx, num_tokens);
        ep_gather_ppu_kernel<IdT, IdxT, WtT, kThreads><<<grid, kThreads, 0, stream>>>(
            in_ptr, id_ptr, w_ptr, idx_ptr, out_ptr,
            sin0, sid0, sw0, sidx0, sout0, num_tokens, hidden_size, topk, scale);
    } else {
        constexpr int kThreads = 256;  // 2048 elems/CTA for large prefill batches
        const int gx = (hidden_size + kThreads * 8 - 1) / (kThreads * 8);
        const int gy = (num_tokens < 4096) ? num_tokens : 4096;
        dim3 grid(gx, gy);
        ep_gather_ppu_kernel<IdT, IdxT, WtT, kThreads><<<grid, kThreads, 0, stream>>>(
            in_ptr, id_ptr, w_ptr, idx_ptr, out_ptr,
            sin0, sid0, sw0, sidx0, sout0, num_tokens, hidden_size, topk, scale);
    }
}

void ep_gather_ppu_cuda(
    torch::Tensor input_tensor,
    torch::Tensor recv_topk_ids,
    torch::Tensor recv_topk_weight,
    torch::Tensor input_index,
    torch::Tensor output_tensor,
    double routed_scaling_factor) {
    const int num_tokens = static_cast<int>(output_tensor.size(0));
    if (num_tokens <= 0) return;
    const float scale = static_cast<float>(routed_scaling_factor);
    const bool id64 = (recv_topk_ids.scalar_type() == torch::kInt64);
    const bool idx64 = (input_index.scalar_type() == torch::kInt64);

    if (!id64 && !idx64) {
        dispatch_ep_gather<int32_t, int32_t, float>(
            input_tensor, recv_topk_ids, recv_topk_weight, input_index, output_tensor, scale);
    } else if (id64 && !idx64) {
        dispatch_ep_gather<int64_t, int32_t, float>(
            input_tensor, recv_topk_ids, recv_topk_weight, input_index, output_tensor, scale);
    } else if (!id64 && idx64) {
        dispatch_ep_gather<int32_t, int64_t, float>(
            input_tensor, recv_topk_ids, recv_topk_weight, input_index, output_tensor, scale);
    } else {
        dispatch_ep_gather<int64_t, int64_t, float>(
            input_tensor, recv_topk_ids, recv_topk_weight, input_index, output_tensor, scale);
    }
}

void situ_and_mul_post_quant_mxfp4_ppu_cuda(
    torch::Tensor gateup,
    torch::Tensor out_quant,
    torch::Tensor out_scale,
    double beta,
    double linear_beta,
    bool has_linear_beta) {
    const int N_tokens = static_cast<int>(gateup.size(0));
    const int H = static_cast<int>(gateup.size(1) / 2);
    if (N_tokens <= 0 || H <= 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    constexpr int kThreads = 128;  // 1024 elems/CTA (32 groups of 32)
    const int gx = (H + kThreads * 8 - 1) / (kThreads * 8);
    const int gy = (N_tokens < 4096) ? N_tokens : 4096;
    dim3 grid(gx, gy);

    const float fb = static_cast<float>(beta);
    const float finv_b = 1.0f / fb;
    const float flb = static_cast<float>(linear_beta);
    const float finv_lb = has_linear_beta ? (1.0f / flb) : 0.0f;

    const int64_t stride_in_n = gateup.stride(0);
    const int64_t stride_out_n = out_quant.stride(0);
    const int64_t stride_scale_p_bytes = out_scale.stride(0) * 2;  // uint16 -> bytes
    const int64_t stride_scale_n_bytes = out_scale.stride(1) * 2;  // uint16 -> bytes

    if (has_linear_beta) {
        situ_and_mul_post_quant_mxfp4_kernel<true><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gateup.data_ptr()),
            reinterpret_cast<uint8_t*>(out_quant.data_ptr()),
            reinterpret_cast<uint8_t*>(out_scale.data_ptr()),
            stride_in_n, stride_out_n, stride_scale_p_bytes, stride_scale_n_bytes,
            N_tokens, H, fb, finv_b, flb, finv_lb);
    } else {
        situ_and_mul_post_quant_mxfp4_kernel<false><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gateup.data_ptr()),
            reinterpret_cast<uint8_t*>(out_quant.data_ptr()),
            reinterpret_cast<uint8_t*>(out_scale.data_ptr()),
            stride_in_n, stride_out_n, stride_scale_p_bytes, stride_scale_n_bytes,
            N_tokens, H, fb, finv_b, flb, finv_lb);
    }
}

// ============================================================================
// 4. Prefill Persistent-CTA AttnRes (H=7168, 224 threads = 7 warps, 32 elems/t)
//    Caches cw & out_weight (28KB) ONCE in smem per persistent CTA (4 CTAs/SM).
// ============================================================================
template <bool kHasDelta, bool kWriteBank>
__global__ __launch_bounds__(224, 4) void attn_res_fused_prefill_h7168_kernel(
    const __nv_bfloat16* __restrict__ prefix_sum,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16* __restrict__ prefix_out,
    __nv_bfloat16* __restrict__ bank,
    const __nv_bfloat16* __restrict__ cw,
    const __nv_bfloat16* __restrict__ out_weight,
    __nv_bfloat16* __restrict__ out,
    int64_t stride_pm,
    int64_t stride_dm,
    int64_t stride_bm,
    int64_t stride_bb,
    int64_t stride_om,
    int T,
    int nvb,
    float eps) {
    constexpr int kH = 7168;
    constexpr float kInvH = 1.0f / 7168.0f;
    constexpr int kWarps = 7;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int col = tid * 32;

    __shared__ __nv_bfloat16 s_cw[kH];
    __shared__ __nv_bfloat16 s_ow[kH];
    __shared__ float s_sq[kWarps];
    __shared__ float s_dot[kWarps];
    __shared__ float s_old_scale;
    __shared__ float s_scale;
    __shared__ float s_max_score;
    __shared__ float s_denom;
    __shared__ float s_out_inv_rms;

    // Cache cw & out_weight once per persistent CTA (4x float4 = 32 bf16/thread)
    {
        const float4* cw4 = reinterpret_cast<const float4*>(cw + col);
        const float4* ow4 = reinterpret_cast<const float4*>(out_weight + col);
        float4* scw4 = reinterpret_cast<float4*>(s_cw + col);
        float4* sow4 = reinterpret_cast<float4*>(s_ow + col);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            scw4[k] = cw4[k];
            sow4[k] = ow4[k];
        }
    }
    __syncthreads();

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        __nv_bfloat162 up_b[16];
        {
            float up0[16], up1[16];
            load_bf16x16_to_fp32(prefix_sum + (int64_t)t * stride_pm + col, up0);
            load_bf16x16_to_fp32(prefix_sum + (int64_t)t * stride_pm + col + 16, up1);
            if constexpr (kHasDelta) {
                float d0[16], d1[16];
                load_bf16x16_to_fp32(delta + (int64_t)t * stride_dm + col, d0);
                load_bf16x16_to_fp32(delta + (int64_t)t * stride_dm + col + 16, d1);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    up0[i] = __bfloat162float(__float2bfloat16_rn(up0[i] + d0[i]));
                    up1[i] = __bfloat162float(__float2bfloat16_rn(up1[i] + d1[i]));
                }
                store_fp32_to_bf16x16(prefix_out + (int64_t)t * stride_pm + col, up0);
                store_fp32_to_bf16x16(prefix_out + (int64_t)t * stride_pm + col + 16, up1);
            }
            if constexpr (kWriteBank) {
                __nv_bfloat16* bdst = bank + (int64_t)t * stride_bm + (int64_t)nvb * stride_bb + col;
                store_fp32_to_bf16x16(bdst, up0);
                store_fp32_to_bf16x16(bdst + 16, up1);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                up_b[i]     = __floats2bfloat162_rn(up0[2 * i], up0[2 * i + 1]);
                up_b[8 + i] = __floats2bfloat162_rn(up1[2 * i], up1[2 * i + 1]);
            }
        }

        float mixed[32];
        if (nvb == 0) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float2 f = __bfloat1622float2(up_b[i]);
                mixed[2 * i] = f.x;
                mixed[2 * i + 1] = f.y;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                mixed[i] = 0.0f;
            }
            if (tid == 0) {
                s_max_score = -1.0e30f;
                s_denom = 0.0f;
            }
            __syncthreads();

            const __nv_bfloat16* bank_t = bank + (int64_t)t * stride_bm;
            const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(s_cw + col);

            for (int r = 0; r <= nvb; ++r) {
                __nv_bfloat162 v2[16];
                if (r < nvb) {
                    const float4* src4 = reinterpret_cast<const float4*>(
                        bank_t + (int64_t)r * stride_bb + col);
                    float4 tmp[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) tmp[k] = src4[k];
                    const __nv_bfloat162* tb = reinterpret_cast<const __nv_bfloat162*>(tmp);
#pragma unroll
                    for (int i = 0; i < 16; ++i) v2[i] = tb[i];
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) v2[i] = up_b[i];
                }

                float l_sq = 0.0f;
                float l_dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float2 vf = __bfloat1622float2(v2[i]);
                    float2 cf = __bfloat1622float2(cw2[i]);
                    l_sq += vf.x * vf.x + vf.y * vf.y;
                    l_dot += vf.x * cf.x + vf.y * cf.y;
                }
                l_sq = warp_reduce_sum(l_sq);
                l_dot = warp_reduce_sum(l_dot);
                if (lane == 0) {
                    s_sq[warp_id] = l_sq;
                    s_dot[warp_id] = l_dot;
                }
                __syncthreads();

                if (warp_id == 0) {
                    float w_sq = (lane < kWarps) ? s_sq[lane] : 0.0f;
                    float w_dot = (lane < kWarps) ? s_dot[lane] : 0.0f;
                    w_sq = warp_reduce_sum(w_sq);
                    w_dot = warp_reduce_sum(w_dot);
                    if (lane == 0) {
                        float inv_rms = rsqrtf(w_sq * kInvH + eps);
                        float score = w_dot * inv_rms;
                        float new_max = fmaxf(s_max_score, score);
                        float old_sc = (r == 0) ? 0.0f : expf(s_max_score - new_max);
                        float sc = expf(score - new_max);
                        s_max_score = new_max;
                        s_denom = s_denom * old_sc + sc;
                        s_old_scale = old_sc;
                        s_scale = sc;
                    }
                }
                __syncthreads();

                const float old_sc = s_old_scale;
                const float sc = s_scale;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float2 vf = __bfloat1622float2(v2[i]);
                    mixed[2 * i]     = mixed[2 * i] * old_sc + sc * vf.x;
                    mixed[2 * i + 1] = mixed[2 * i + 1] * old_sc + sc * vf.y;
                }
            }

            const float inv_denom = 1.0f / s_denom;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                mixed[i] *= inv_denom;
            }
        }

        float out_sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            out_sq += mixed[i] * mixed[i];
        }
        out_sq = warp_reduce_sum(out_sq);
        if (lane == 0) s_sq[warp_id] = out_sq;
        __syncthreads();

        if (warp_id == 0) {
            float w_sq = (lane < kWarps) ? s_sq[lane] : 0.0f;
            w_sq = warp_reduce_sum(w_sq);
            if (lane == 0) s_out_inv_rms = rsqrtf(w_sq * kInvH + eps);
        }
        __syncthreads();

        const float out_inv_rms = s_out_inv_rms;
        const __nv_bfloat162* ow2 = reinterpret_cast<const __nv_bfloat162*>(s_ow + col);
        float4 out4[4];
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(out4);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float2 of = __bfloat1622float2(ow2[i]);
            ob[i] = __floats2bfloat162_rn(
                mixed[2 * i] * out_inv_rms * of.x,
                mixed[2 * i + 1] * out_inv_rms * of.y);
        }
        float4* dst4 = reinterpret_cast<float4*>(out + (int64_t)t * stride_om + col);
#pragma unroll
        for (int k = 0; k < 4; ++k) dst4[k] = out4[k];
        __syncthreads();
    }
}

void attn_res_fused_prefill_ppu_cuda(
    torch::Tensor prefix_sum,
    torch::Tensor delta,
    torch::Tensor prefix_out,
    torch::Tensor bank,
    torch::Tensor cw,
    torch::Tensor out_weight,
    torch::Tensor out,
    int64_t nvb,
    double eps,
    bool has_delta,
    bool write_bank) {
    const int T = static_cast<int>(prefix_sum.size(0));
    if (T <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* p_ptr = reinterpret_cast<const __nv_bfloat16*>(prefix_sum.data_ptr());
    const auto* d_ptr = has_delta ? reinterpret_cast<const __nv_bfloat16*>(delta.data_ptr()) : nullptr;
    auto* po_ptr = reinterpret_cast<__nv_bfloat16*>(prefix_out.data_ptr());
    auto* b_ptr = reinterpret_cast<__nv_bfloat16*>(bank.data_ptr());
    const auto* cw_ptr = reinterpret_cast<const __nv_bfloat16*>(cw.data_ptr());
    const auto* ow_ptr = reinterpret_cast<const __nv_bfloat16*>(out_weight.data_ptr());
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    const int64_t spm = prefix_sum.stride(0);
    const int64_t sdm = has_delta ? delta.stride(0) : 0;
    const int64_t sbm = bank.stride(0);
    const int64_t sbb = bank.stride(1);
    const int64_t som = out.stride(0);
    const float feps = static_cast<float>(eps);
    const int grid = (T < 156) ? T : 156;

    if (has_delta && write_bank) {
        attn_res_fused_prefill_h7168_kernel<true, true><<<grid, 224, 0, stream>>>(
            p_ptr, d_ptr, po_ptr, b_ptr, cw_ptr, ow_ptr, o_ptr,
            spm, sdm, sbm, sbb, som, T, (int)nvb, feps);
    } else if (has_delta && !write_bank) {
        attn_res_fused_prefill_h7168_kernel<true, false><<<grid, 224, 0, stream>>>(
            p_ptr, d_ptr, po_ptr, b_ptr, cw_ptr, ow_ptr, o_ptr,
            spm, sdm, sbm, sbb, som, T, (int)nvb, feps);
    } else if (!has_delta && write_bank) {
        attn_res_fused_prefill_h7168_kernel<false, true><<<grid, 224, 0, stream>>>(
            p_ptr, d_ptr, po_ptr, b_ptr, cw_ptr, ow_ptr, o_ptr,
            spm, sdm, sbm, sbb, som, T, (int)nvb, feps);
    } else {
        attn_res_fused_prefill_h7168_kernel<false, false><<<grid, 224, 0, stream>>>(
            p_ptr, d_ptr, po_ptr, b_ptr, cw_ptr, ow_ptr, o_ptr,
            spm, sdm, sbm, sbb, som, T, (int)nvb, feps);
    }
}

// ============================================================================
// 5. Fused KDA Prefill Split + Coalesced Transpose [D, T] -> Q/K/V [1, T, H, 128]
//    + Fused Q/K L2-Norm (replaces 3x transpose copies + 2x Triton l2norm_fwd)
// ============================================================================
__global__ __launch_bounds__(256) void split_qkv_transpose_l2norm_h128_kernel(
    const __nv_bfloat16* __restrict__ conv_out_dt,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int T,
    int H,
    float eps) {
    const int t0 = blockIdx.x * 32;
    const int h = blockIdx.y;
    const int part = blockIdx.z;  // 0=Q, 1=K, 2=V
    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..7

    __shared__ __nv_bfloat16 smem[32][129];

    const int base_d = (part * H + h) * 128;
    if ((t0 + 32 <= T) && ((T & 7) == 0)) {
        // Vectorized 128-bit float4 load: 4 threads along T (32 bf16) x 64 along D
        const int tid = ty * 32 + tx;
        const int gt = (tid & 3) * 8;
        const int gr = tid >> 2;  // 0..63
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = gr + pass * 64;
            const float4 v4 = *reinterpret_cast<const float4*>(
                conv_out_dt + (int64_t)(base_d + r) * T + t0 + gt);
            const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&v4);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem[gt + i][r] = bv[i];
            }
        }
    } else {
        const int t_in = t0 + tx;
        if (t_in < T) {
#pragma unroll
            for (int r = ty; r < 128; r += 8) {
                smem[tx][r] = conv_out_dt[(int64_t)(base_d + r) * T + t_in];
            }
        }
    }
    __syncthreads();

    __nv_bfloat16* dst_base = (part == 0) ? q_out : ((part == 1) ? k_out : v_out);
    const bool do_norm = (part < 2);

#pragma unroll
    for (int lt = ty; lt < 32; lt += 8) {
        const int t = t0 + lt;
        if (t >= T) break;
        const int c = tx * 4;
        float x0 = __bfloat162float(smem[lt][c]);
        float x1 = __bfloat162float(smem[lt][c + 1]);
        float x2 = __bfloat162float(smem[lt][c + 2]);
        float x3 = __bfloat162float(smem[lt][c + 3]);
        if (do_norm) {
            float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
            sq = warp_reduce_sum(sq);
            float inv = rsqrtf(sq + eps);
            x0 *= inv;
            x1 *= inv;
            x2 *= inv;
            x3 *= inv;
        }
        uint64_t pack;
        __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&pack);
        pb[0] = __floats2bfloat162_rn(x0, x1);
        pb[1] = __floats2bfloat162_rn(x2, x3);
        *reinterpret_cast<uint64_t*>(
            dst_base + ((int64_t)t * H + h) * 128 + c) = pack;
    }
}

void split_qkv_transpose_l2norm_ppu_cuda(
    torch::Tensor conv_out_dt,
    torch::Tensor q_out,
    torch::Tensor k_out,
    torch::Tensor v_out,
    int64_t num_heads,
    double eps) {
    const int T = static_cast<int>(conv_out_dt.size(1));
    const int H = static_cast<int>(num_heads);
    if (T <= 0 || H <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((T + 31) / 32, H, 3);
    dim3 block(32, 8);
    split_qkv_transpose_l2norm_h128_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(conv_out_dt.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
        T, H, static_cast<float>(eps));
}
"""


def is_ppu_k3_kernels_enabled() -> bool:
    return os.environ.get("SGLANG_PPU_K3_KERNELS", "1") != "0"


def _ext_name() -> str:
    h = hashlib.sha256((_CPP_HDR + _CUDA_SRC).encode("utf-8")).hexdigest()[:12]
    return f"ppu_kimi_k3_kernels_{h}"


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
    if _MOD_FAILED or not is_ppu_k3_kernels_enabled():
        return None
    with _MOD_LOCK:
        if _MOD is not None:
            return _MOD
        if _MOD_FAILED:
            return None
        mod_name = _ext_name()
        prebuilt = _try_load_prebuilt(mod_name)
        if prebuilt is not None:
            _MOD = prebuilt
            return _MOD
        try:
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
                        cpp_sources=_CPP_HDR,
                        cuda_sources=_CUDA_SRC,
                        functions=[
                            "attn_res_fused_ppu_cuda",
                            "ep_gather_ppu_cuda",
                            "situ_and_mul_post_quant_mxfp4_ppu_cuda",
                            "attn_res_fused_prefill_ppu_cuda",
                            "split_qkv_transpose_l2norm_ppu_cuda",
                        ],
                        extra_cuda_cflags=["-O3"],
                        build_directory=build_dir,
                        verbose=False,
                    )
                finally:
                    fcntl.flock(lock_f, fcntl.LOCK_UN)
            return _MOD
        except Exception as e:
            logger.warning("ppu_kimi_k3_kernels load failed, falling back: %s", e)
            _MOD_FAILED = True
            return None


def try_attn_res_fused_ppu(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    cw: torch.Tensor,
    out_weight: torch.Tensor,
    eps: float,
    delta: Optional[torch.Tensor] = None,
    write_bank_row: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if (
        prefix_sum.dtype != torch.bfloat16
        or bank.dtype != torch.bfloat16
        or cw.dtype != torch.bfloat16
        or out_weight.dtype != torch.bfloat16
        or prefix_sum.ndim != 2
        or prefix_sum.shape[1] != 7168
    ):
        return None
    if delta is not None and delta.dtype != torch.bfloat16:
        return None
    mod = _get_mod()
    if mod is None:
        return None
    if prefix_sum.shape[0] == 0:
        return torch.empty_like(prefix_sum), prefix_sum
    out = torch.empty_like(prefix_sum)
    has_delta = delta is not None
    prefix_out = torch.empty_like(prefix_sum) if has_delta else prefix_sum
    delta_arg = delta if has_delta else prefix_sum
    mod.attn_res_fused_ppu_cuda(
        prefix_sum,
        delta_arg,
        prefix_out,
        bank,
        cw.contiguous(),
        out_weight.contiguous(),
        out,
        int(nvb),
        float(eps),
        bool(has_delta),
        bool(write_bank_row),
    )
    return out, prefix_out


def try_ep_gather_ppu(
    input_tensor: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    recv_topk_weight: torch.Tensor,
    input_index: torch.Tensor,
    output_tensor: torch.Tensor,
    routed_scaling_factor: float = 1.0,
) -> bool:
    if (
        input_tensor.dtype != torch.bfloat16
        or output_tensor.dtype != torch.bfloat16
        or recv_topk_weight.dtype != torch.float32
        or recv_topk_ids.dtype not in (torch.int32, torch.int64)
        or input_index.dtype not in (torch.int32, torch.int64)
        or input_tensor.shape[1] % 8 != 0
        or recv_topk_ids.shape[1] > 32
        or input_tensor.stride(1) != 1
        or output_tensor.stride(1) != 1
        or recv_topk_ids.stride(1) != 1
        or recv_topk_weight.stride(1) != 1
        or input_index.stride(1) != 1
    ):
        return False
    mod = _get_mod()
    if mod is None:
        return False
    mod.ep_gather_ppu_cuda(
        input_tensor,
        recv_topk_ids,
        recv_topk_weight,
        input_index,
        output_tensor,
        float(routed_scaling_factor),
    )
    return True


def try_situ_and_mul_post_quant_mxfp4_ppu(
    gateup: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if gateup.ndim != 2 or gateup.dtype != torch.bfloat16:
        return None
    N, two_H = gateup.shape
    H = two_H // 2
    if two_H % 2 != 0 or H <= 0 or H % 64 != 0:
        return None
    mod = _get_mod()
    if mod is None:
        return None
    gateup = gateup.contiguous()
    S = H // 64
    out_quant = torch.empty((N, H // 2), dtype=torch.uint8, device=gateup.device)
    out_scale = torch.empty((S, N), dtype=torch.uint16, device=gateup.device)
    if N == 0:
        return out_quant, out_scale.t()
    has_lb = linear_beta is not None
    mod.situ_and_mul_post_quant_mxfp4_ppu_cuda(
        gateup,
        out_quant,
        out_scale,
        float(beta),
        float(linear_beta) if has_lb else 0.0,
        bool(has_lb),
    )
    return out_quant, out_scale.t()


def try_attn_res_fused_prefill_ppu(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    cw: torch.Tensor,
    out_weight: torch.Tensor,
    eps: float,
    delta: Optional[torch.Tensor] = None,
    write_bank_row: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if (
        prefix_sum.dtype != torch.bfloat16
        or bank.dtype != torch.bfloat16
        or cw.dtype != torch.bfloat16
        or out_weight.dtype != torch.bfloat16
        or prefix_sum.ndim != 2
        or prefix_sum.shape[1] != 7168
    ):
        return None
    if delta is not None and delta.dtype != torch.bfloat16:
        return None
    mod = _get_mod()
    if mod is None:
        return None
    if prefix_sum.shape[0] == 0:
        return torch.empty_like(prefix_sum), prefix_sum
    out = torch.empty_like(prefix_sum)
    has_delta = delta is not None
    prefix_out = torch.empty_like(prefix_sum) if has_delta else prefix_sum
    delta_arg = delta if has_delta else prefix_sum
    mod.attn_res_fused_prefill_ppu_cuda(
        prefix_sum,
        delta_arg,
        prefix_out,
        bank,
        cw.contiguous(),
        out_weight.contiguous(),
        out,
        int(nvb),
        float(eps),
        bool(has_delta),
        bool(write_bank_row),
    )
    return out, prefix_out


def try_split_qkv_transpose_l2norm_ppu(
    conv_out_dt: torch.Tensor,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    head_dim: int = 128,
    eps: float = 1e-6,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    if (
        conv_out_dt.ndim != 2
        or conv_out_dt.dtype != torch.bfloat16
        or not conv_out_dt.is_contiguous()
        or head_dim != 128
        or q_dim != k_dim
        or k_dim != v_dim
        or q_dim % 128 != 0
        or conv_out_dt.shape[0] != q_dim + k_dim + v_dim
    ):
        return None
    mod = _get_mod()
    if mod is None:
        return None
    T = conv_out_dt.shape[1]
    H = q_dim // 128
    q_out = torch.empty((1, T, H, 128), dtype=torch.bfloat16, device=conv_out_dt.device)
    k_out = torch.empty((1, T, H, 128), dtype=torch.bfloat16, device=conv_out_dt.device)
    v_out = torch.empty((1, T, H, 128), dtype=torch.bfloat16, device=conv_out_dt.device)
    if T == 0:
        return q_out, k_out, v_out
    mod.split_qkv_transpose_l2norm_ppu_cuda(
        conv_out_dt,
        q_out,
        k_out,
        v_out,
        int(H),
        float(eps),
    )
    return q_out, k_out, v_out
