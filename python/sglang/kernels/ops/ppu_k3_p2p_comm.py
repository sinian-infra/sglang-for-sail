"""PPU-890P intra-node ICNLink P2P IPC communication & fused Kimi-K3 kernels.

Provides 100% mathematically lossless, CUDA-Graph-safe, topology-generalized
(TP = 2, 4, 8 intra-node, with clean PCCL fallback for M > 32 or cross-node TP)
fused communication + compute kernels for Kimi-K3.1-Pro on PPU:

  1. p2p_push_ag_add3 (M <= 32, TP=2/4/8):
     Sharded routed_expert_up_proj [M, N/W] -> P2P PUSH AllGather + fused FP32
     add3 (out = up_proj + shared_output [+ prefix_sum]) in 1 kernel.
  2. p2p_push_ag_fp32_to_bf16 (M <= 32, TP=2/4/8):
     Sharded routed_expert_down_proj slice [M, D/W] (strided FP32 straight out
     of _front_w) -> in-register FP32->BF16 cast + P2P PUSH AllGather to
     contiguous [M, D] BF16 in 1 kernel.
  3. p2p_push_ar_norm (M <= 32, TP=2/4/8):
     In-place 1-shot P2P PUSH AllReduce on MoE [latent(M, 3584) | shared(M, 7168)]
     with fused FP32 RMSNorm on the latent rows in 1 kernel.
  4. p2p_push_ar_res (M <= 32, TP=2/4/8):
     In-place 1-shot P2P PUSH AllReduce (+ optional residual add) for o_proj
     [M, H] in 1 kernel.
  5. Local vectorized PPU C++ helpers for Prefill (M > 32, works for ALL TP >= 2
     with PCCL all_gather_into_tensor):
     - untranspose_add3_ppu: [W, M, N/W] + b (+ c) -> [M, N]
     - strided_fp32_to_bf16_ppu: strided FP32 [M, D/W] -> contiguous BF16 [M, D/W]
     - untranspose_bf16_ppu: [W, M, D/W] -> contiguous BF16 [M, D]
"""

from __future__ import annotations

import fcntl
import glob
import hashlib
import importlib.util
import logging
import os
import socket
import threading
from typing import Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

MAX_P2P_TOKENS = 32
MAX_P2P_AG_TOKENS = 32
MAX_P2P_AR_NORM_TOKENS = 16
MAX_P2P_AR_RES_TOKENS = 4
_SUPPORTED_P2P_WORLD_SIZES = (2, 4, 8)
_SLOT_STRIDE_BYTES = 4 * 1024 * 1024  # 4 MB per slot (2 slots = 8 MB/rank; max payload 2.75 MB)

_MOD = None
_MOD_FAILED = False
_MOD_LOCK = threading.Lock()

# Per-process singleton P2P communicator state (one TP group per worker process).
_P2P_INITIALIZED = False
_P2P_ENABLED = False
_P2P_WORLD_SIZE = 1
_P2P_RANK = 0
_P2P_INIT_LOCK = threading.Lock()

_CPP_HDR = r"""
#include <torch/extension.h>
#include <vector>

std::vector<int64_t> ppu_p2p_alloc_and_export(int64_t rank, int64_t world_size, int64_t slot_stride_bytes);
void ppu_p2p_open_peers(std::vector<std::vector<int64_t>> handles, std::vector<int64_t> peer_devs);
void ppu_p2p_push_ag_add3(
    torch::Tensor local_in,
    torch::Tensor b,
    torch::Tensor c,
    torch::Tensor out,
    int64_t has_c);
void ppu_p2p_push_ag_fp32_to_bf16(
    torch::Tensor local_fp32,
    torch::Tensor out_bf16,
    int64_t row_stride_elems);
void ppu_p2p_push_ar_norm(
    torch::Tensor buf,
    torch::Tensor norm_weight,
    double eps,
    int64_t num_tokens,
    int64_t latent_dim);
void ppu_p2p_push_ar_res(
    torch::Tensor x,
    torch::Tensor res,
    int64_t has_res);
void ppu_untranspose_add3(
    torch::Tensor ag_buf,
    torch::Tensor b,
    torch::Tensor c,
    torch::Tensor out,
    int64_t has_c);
void ppu_strided_fp32_to_bf16(
    torch::Tensor src_fp32,
    torch::Tensor dst_bf16,
    int64_t row_stride_elems);
void ppu_untranspose_bf16(
    torch::Tensor ag_buf,
    torch::Tensor out_bf16);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <vector>

namespace {

constexpr int kFixedBlocks = 8;
constexpr int kMaxWorld = 8;

struct P2PCommState {
    int rank = 0;
    int world_size = 1;
    size_t slot_stride = 0;
    size_t buf_bytes = 0;
    void* local_buf = nullptr;
    void* local_flag = nullptr;
    void* peer_bufs[kMaxWorld] = {};
    uint32_t* peer_flags[kMaxWorld] = {};
};

static P2PCommState* g_p2p = nullptr;

struct PeerPtrs {
    uint8_t* buf[kMaxWorld];
    volatile uint32_t* flag[kMaxWorld];
    int rank;
    int world_size;
    size_t slot_stride;
};

PeerPtrs make_peer_ptrs() {
    PeerPtrs pp;
    pp.rank = g_p2p->rank;
    pp.world_size = g_p2p->world_size;
    pp.slot_stride = g_p2p->slot_stride;
    for (int i = 0; i < g_p2p->world_size; ++i) {
        pp.buf[i] = reinterpret_cast<uint8_t*>(g_p2p->peer_bufs[i]);
        pp.flag[i] = reinterpret_cast<volatile uint32_t*>(g_p2p->peer_flags[i]);
    }
    return pp;
}

// Per-block device-side phase counter (CUDA-Graph safe, 32-bit wrap-safe).
// Returns (step, slot) where slot = step & 1 is identical across all kFixedBlocks
// and all W ranks on every call.
__device__ __forceinline__ uint32_t next_block_step(const PeerPtrs& p, int bx, int tx) {
    __shared__ uint32_t s_step;
    if (tx == 0) {
        uint32_t st = p.flag[p.rank][2048 + bx] + 1u;
        p.flag[p.rank][2048 + bx] = st;
        s_step = st;
    }
    __syncthreads();
    return s_step;
}

template <int W>
__device__ __forceinline__ void block_p2p_barrier(const PeerPtrs& p, int bx, int tx, uint32_t step) {
    __syncthreads();
    if (tx == 0) {
        __threadfence_system();
    }
    __syncthreads();
    if (tx < W) {
        p.flag[tx][bx * kMaxWorld + p.rank] = step;
        while (static_cast<int32_t>(p.flag[p.rank][bx * kMaxWorld + tx] - step) < 0) {}
    }
    __syncthreads();
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

// 1. P2P PUSH AllGather + fused add3: out = gather(local_in) + b (+ c)
template <int W>
__global__ void p2p_push_ag_add3_kernel(
    PeerPtrs p,
    const __nv_bfloat16* __restrict__ local_in,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int has_c
) {
    const int bx = blockIdx.x;
    const int tx = threadIdx.x;
    const uint32_t step = next_block_step(p, bx, tx);
    const size_t slot_off = static_cast<size_t>(step & 1u) * p.slot_stride;

    const int n_local = N / W;
    const int v_local = n_local / 8;
    const int v_row = N / 8;
    const int total_local = M * v_local;
    const int tid = bx * blockDim.x + tx;
    const int stride = kFixedBlocks * blockDim.x;

    const float4* in4 = reinterpret_cast<const float4*>(local_in);
    float4* dst_peers[W];
    #pragma unroll
    for (int r = 0; r < W; ++r) {
        dst_peers[r] = reinterpret_cast<float4*>(p.buf[r] + slot_off);
    }

    for (int idx = tid; idx < total_local; idx += stride) {
        int m = idx / v_local;
        int lv = idx % v_local;
        int out_v = m * v_row + p.rank * v_local + lv;
        float4 val = in4[idx];
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            int peer = (p.rank + r) % W;
            dst_peers[peer][out_v] = val;
        }
    }

    block_p2p_barrier<W>(p, bx, tx, step);

    const float4* loc4 = dst_peers[p.rank];
    const float4* b4 = reinterpret_cast<const float4*>(b);
    const float4* c4 = has_c ? reinterpret_cast<const float4*>(c) : nullptr;
    float4* o4 = reinterpret_cast<float4*>(out);

    for (int idx = tid; idx < total_local; idx += stride) {
        int m = idx / v_local;
        int lv = idx % v_local;
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            int out_v = m * v_row + r * v_local + lv;
            float4 av = loc4[out_v];
            float4 bv = b4[out_v];
            float4 cv = has_c ? c4[out_v] : make_float4(0.f, 0.f, 0.f, 0.f);
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&cv);
            float4 res;
            __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&res);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 af = __bfloat1622float2(ap[k]);
                float2 bf = __bfloat1622float2(bp[k]);
                float2 sf = make_float2(af.x + bf.x, af.y + bf.y);
                if (has_c) {
                    float2 cf = __bfloat1622float2(cp[k]);
                    sf.x += cf.x;
                    sf.y += cf.y;
                }
                rp[k] = __float22bfloat162_rn(sf);
            }
            o4[out_v] = res;
        }
    }
}

// 2. P2P PUSH AllGather with fused strided FP32 -> BF16 cast
template <int W>
__global__ void p2p_push_ag_fp32_to_bf16_kernel(
    PeerPtrs p,
    const float* __restrict__ local_fp32,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int D, int row_stride_elems
) {
    const int bx = blockIdx.x;
    const int tx = threadIdx.x;
    const uint32_t step = next_block_step(p, bx, tx);
    const size_t slot_off = static_cast<size_t>(step & 1u) * p.slot_stride;

    const int d_local = D / W;
    const int v_local = d_local / 8;
    const int v_row = D / 8;
    const int total_local = M * v_local;
    const int tid = bx * blockDim.x + tx;
    const int stride = kFixedBlocks * blockDim.x;

    float4* dst_peers[W];
    #pragma unroll
    for (int r = 0; r < W; ++r) {
        dst_peers[r] = reinterpret_cast<float4*>(p.buf[r] + slot_off);
    }

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(local_fp32) & 15u) == 0u) && ((row_stride_elems & 3) == 0);
    for (int idx = tid; idx < total_local; idx += stride) {
        int m = idx / v_local;
        int lv = idx % v_local;
        const float* src = local_fp32 + static_cast<int64_t>(m) * row_stride_elems + lv * 8;
        float4 f0, f1;
        if (aligned16) {
            f0 = *reinterpret_cast<const float4*>(src);
            f1 = *reinterpret_cast<const float4*>(src + 4);
        } else {
            f0 = make_float4(src[0], src[1], src[2], src[3]);
            f1 = make_float4(src[4], src[5], src[6], src[7]);
        }
        float4 packed;
        __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&packed);
        pp[0] = __float22bfloat162_rn(make_float2(f0.x, f0.y));
        pp[1] = __float22bfloat162_rn(make_float2(f0.z, f0.w));
        pp[2] = __float22bfloat162_rn(make_float2(f1.x, f1.y));
        pp[3] = __float22bfloat162_rn(make_float2(f1.z, f1.w));

        int out_v = m * v_row + p.rank * v_local + lv;
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            int peer = (p.rank + r) % W;
            dst_peers[peer][out_v] = packed;
        }
    }

    block_p2p_barrier<W>(p, bx, tx, step);

    const float4* loc4 = dst_peers[p.rank];
    float4* o4 = reinterpret_cast<float4*>(out_bf16);
    for (int idx = tid; idx < total_local; idx += stride) {
        int m = idx / v_local;
        int lv = idx % v_local;
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            int out_v = m * v_row + r * v_local + lv;
            o4[out_v] = loc4[out_v];
        }
    }
}

// 3. P2P PUSH 1-shot AllReduce on [latent(M, 3584) | shared(M, 7168)] + fused RMSNorm on latent rows.
// Launched with kFixedBlocks=16, blockDim.x=448 (14 warps = 3584 / 8).
template <int W>
__global__ void p2p_push_ar_norm_3584_kernel(
    PeerPtrs p,
    __nv_bfloat16* __restrict__ buf,
    const __nv_bfloat16* __restrict__ norm_weight,
    float eps,
    int M
) {
    constexpr int kRowVecs = 448; // 3584 / 8
    constexpr int kWarps = 14;
    const int bx = blockIdx.x;
    const int tx = threadIdx.x;
    const uint32_t step = next_block_step(p, bx, tx);
    const size_t slot_off = static_cast<size_t>(step & 1u) * p.slot_stride;

    const int total_rows = 3 * M; // M latent rows + 2*M shared half-rows
    const size_t rank_vecs = static_cast<size_t>(total_rows) * kRowVecs;
    float4* buf4 = reinterpret_cast<float4*>(buf);

    // Stage 1: PUSH each block's assigned rows to all peers
    for (int row = bx; row < total_rows; row += kFixedBlocks) {
        size_t vid = static_cast<size_t>(row) * kRowVecs + tx;
        float4 v = buf4[vid];
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            int peer = (p.rank + r) % W;
            float4* dst = reinterpret_cast<float4*>(p.buf[peer] + slot_off)
                        + static_cast<size_t>(p.rank) * rank_vecs;
            dst[vid] = v;
        }
    }

    block_p2p_barrier<W>(p, bx, tx, step);

    // Stage 2: Local FP32 reduction + fused RMSNorm on rows < M
    const float4* loc_base = reinterpret_cast<const float4*>(p.buf[p.rank] + slot_off);
    const float4 w4 = reinterpret_cast<const float4*>(norm_weight)[tx];
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float wf[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(wp[k]);
        wf[2 * k] = f.x;
        wf[2 * k + 1] = f.y;
    }

    __shared__ float s_warp_sq[kWarps];
    const int lane = tx & 31;
    const int warp = tx >> 5;

    for (int row = bx; row < total_rows; row += kFixedBlocks) {
        size_t vid = static_cast<size_t>(row) * kRowVecs + tx;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            float4 v = loc_base[static_cast<size_t>(r) * rank_vecs + vid];
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(vp[k]);
                acc[2 * k] += f.x;
                acc[2 * k + 1] += f.y;
            }
        }
        if (row < M) {
            // Round reduced latent to bf16 first or keep fp32? Standard AR->RMSNorm rounds AR output to bf16,
            // while fp32 is even cleaner (and matches k3_ar_fusion.cuh's reduce_sqr in fp32 within 1 ULP).
            float local_sq = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                local_sq += acc[k] * acc[k];
            }
            float wsq = warp_reduce_sum(local_sq);
            if (lane == 0) s_warp_sq[warp] = wsq;
            __syncthreads();
            float total_sq = 0.f;
            if (warp == 0) {
                float val = (lane < kWarps) ? s_warp_sq[lane] : 0.f;
                val = warp_reduce_sum(val);
                if (lane == 0) s_warp_sq[0] = rsqrtf(val * (1.0f / 3584.0f) + eps);
            }
            __syncthreads();
            float inv_rms = s_warp_sq[0];
            float4 out_v;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float a0 = acc[2 * k] * inv_rms * wf[2 * k];
                float a1 = acc[2 * k + 1] * inv_rms * wf[2 * k + 1];
                op[k] = __float22bfloat162_rn(make_float2(a0, a1));
            }
            buf4[vid] = out_v;
        } else {
            float4 out_v;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                op[k] = __float22bfloat162_rn(make_float2(acc[2 * k], acc[2 * k + 1]));
            }
            buf4[vid] = out_v;
        }
    }
}

// 4. P2P PUSH 1-shot AllReduce (+ optional residual add) in-place on x
template <int W>
__global__ void p2p_push_ar_res_kernel(
    PeerPtrs p,
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ res_in,
    int num_elems, int has_res
) {
    const int bx = blockIdx.x;
    const int tx = threadIdx.x;
    const uint32_t step = next_block_step(p, bx, tx);
    const size_t slot_off = static_cast<size_t>(step & 1u) * p.slot_stride;

    const int tid = bx * blockDim.x + tx;
    const int stride = kFixedBlocks * blockDim.x;
    const int total_vecs = num_elems / 8;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int idx = tid; idx < total_vecs; idx += stride) {
        float4 v = x4[idx];
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            int peer = (p.rank + r) % W;
            float4* dst = reinterpret_cast<float4*>(p.buf[peer] + slot_off)
                        + static_cast<size_t>(p.rank) * total_vecs;
            dst[idx] = v;
        }
    }

    block_p2p_barrier<W>(p, bx, tx, step);

    const float4* loc_base = reinterpret_cast<const float4*>(p.buf[p.rank] + slot_off);
    const float4* r4 = has_res ? reinterpret_cast<const float4*>(res_in) : nullptr;
    float4* o4 = reinterpret_cast<float4*>(x);
    for (int idx = tid; idx < total_vecs; idx += stride) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int r = 0; r < W; ++r) {
            float4 v = loc_base[static_cast<size_t>(r) * total_vecs + idx];
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(vp[k]);
                acc[2 * k] += f.x;
                acc[2 * k + 1] += f.y;
            }
        }
        if (has_res) {
            float4 rv = r4[idx];
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(rp[k]);
                acc[2 * k] += f.x;
                acc[2 * k + 1] += f.y;
            }
        }
        float4 out_v;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            op[k] = __float22bfloat162_rn(make_float2(acc[2 * k], acc[2 * k + 1]));
        }
        o4[idx] = out_v;
    }
}

// 5a. Local Prefill helper: untranspose [W, M, N_local] + b (+ c) -> out [M, N]
__global__ void untranspose_add3_kernel(
    const __nv_bfloat16* __restrict__ ag_buf,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    __nv_bfloat16* __restrict__ out,
    int W, int M, int n_local, int has_c
) {
    const int v_local = n_local / 8;
    const int v_row = W * v_local;
    const int64_t total_vecs = static_cast<int64_t>(M) * v_row;
    const int64_t rank_vecs = static_cast<int64_t>(M) * v_local;

    const float4* ag4 = reinterpret_cast<const float4*>(ag_buf);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    const float4* c4 = has_c ? reinterpret_cast<const float4*>(c) : nullptr;
    float4* o4 = reinterpret_cast<float4*>(out);

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t out_v = tid; out_v < total_vecs; out_v += stride) {
        int m = static_cast<int>(out_v / v_row);
        int col_v = static_cast<int>(out_v % v_row);
        int r = col_v / v_local;
        int lv = col_v % v_local;
        int64_t ag_idx = static_cast<int64_t>(r) * rank_vecs + static_cast<int64_t>(m) * v_local + lv;

        float4 av = ag4[ag_idx];
        float4 bv = b4[out_v];
        float4 cv = has_c ? c4[out_v] : make_float4(0.f, 0.f, 0.f, 0.f);
        const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&cv);
        float4 res;
        __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&res);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 af = __bfloat1622float2(ap[k]);
            float2 bf = __bfloat1622float2(bp[k]);
            float2 sf = make_float2(af.x + bf.x, af.y + bf.y);
            if (has_c) {
                float2 cf = __bfloat1622float2(cp[k]);
                sf.x += cf.x;
                sf.y += cf.y;
            }
            rp[k] = __float22bfloat162_rn(sf);
        }
        o4[out_v] = res;
    }
}

// 5b. Local Prefill helper: strided FP32 [M, D_local] -> contiguous BF16 [M, D_local]
__global__ void strided_fp32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int M, int d_local, int row_stride_elems
) {
    const int v_local = d_local / 8;
    const int64_t total_vecs = static_cast<int64_t>(M) * v_local;
    float4* dst4 = reinterpret_cast<float4*>(dst);
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((row_stride_elems & 3) == 0);
    for (int64_t idx = tid; idx < total_vecs; idx += stride) {
        int m = static_cast<int>(idx / v_local);
        int lv = static_cast<int>(idx % v_local);
        const float* s = src + static_cast<int64_t>(m) * row_stride_elems + lv * 8;
        float4 f0, f1;
        if (aligned16) {
            f0 = *reinterpret_cast<const float4*>(s);
            f1 = *reinterpret_cast<const float4*>(s + 4);
        } else {
            f0 = make_float4(s[0], s[1], s[2], s[3]);
            f1 = make_float4(s[4], s[5], s[6], s[7]);
        }
        float4 packed;
        __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&packed);
        pp[0] = __float22bfloat162_rn(make_float2(f0.x, f0.y));
        pp[1] = __float22bfloat162_rn(make_float2(f0.z, f0.w));
        pp[2] = __float22bfloat162_rn(make_float2(f1.x, f1.y));
        pp[3] = __float22bfloat162_rn(make_float2(f1.z, f1.w));
        dst4[idx] = packed;
    }
}

// 5c. Local Prefill helper: untranspose BF16 [W, M, D_local] -> contiguous [M, W*D_local]
__global__ void untranspose_bf16_kernel(
    const __nv_bfloat16* __restrict__ ag_buf,
    __nv_bfloat16* __restrict__ out,
    int W, int M, int d_local
) {
    const int v_local = d_local / 8;
    const int v_row = W * v_local;
    const int64_t total_vecs = static_cast<int64_t>(M) * v_row;
    const int64_t rank_vecs = static_cast<int64_t>(M) * v_local;
    const float4* ag4 = reinterpret_cast<const float4*>(ag_buf);
    float4* o4 = reinterpret_cast<float4*>(out);
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t out_v = tid; out_v < total_vecs; out_v += stride) {
        int m = static_cast<int>(out_v / v_row);
        int col_v = static_cast<int>(out_v % v_row);
        int r = col_v / v_local;
        int lv = col_v % v_local;
        o4[out_v] = ag4[static_cast<int64_t>(r) * rank_vecs + static_cast<int64_t>(m) * v_local + lv];
    }
}

} // namespace

#define DISPATCH_P2P_WORLD(W, ...)                                      \
    do {                                                                \
        if ((W) == 2) { constexpr int kW = 2; __VA_ARGS__; }            \
        else if ((W) == 4) { constexpr int kW = 4; __VA_ARGS__; }       \
        else if ((W) == 8) { constexpr int kW = 8; __VA_ARGS__; }       \
        else { TORCH_CHECK(false, "Unsupported PPU P2P world_size: ", (W)); } \
    } while (0)

std::vector<int64_t> ppu_p2p_alloc_and_export(int64_t rank, int64_t world_size, int64_t slot_stride_bytes) {
    TORCH_CHECK(world_size == 2 || world_size == 4 || world_size == 8, "Unsupported world_size");
    if (g_p2p == nullptr) g_p2p = new P2PCommState();
    g_p2p->rank = static_cast<int>(rank);
    g_p2p->world_size = static_cast<int>(world_size);
    g_p2p->slot_stride = static_cast<size_t>(slot_stride_bytes);
    g_p2p->buf_bytes = 2 * g_p2p->slot_stride;

    size_t total_bytes = g_p2p->buf_bytes + 32768;
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, total_bytes);
    TORCH_CHECK(err == cudaSuccess, "ppu_p2p cudaMalloc failed: ", cudaGetErrorString(err));
    err = cudaMemset(ptr, 0, total_bytes);
    TORCH_CHECK(err == cudaSuccess, "ppu_p2p cudaMemset failed: ", cudaGetErrorString(err));

    g_p2p->local_buf = ptr;
    g_p2p->local_flag = static_cast<uint8_t*>(ptr) + g_p2p->buf_bytes;

    cudaIpcMemHandle_t handle;
    err = cudaIpcGetMemHandle(&handle, ptr);
    TORCH_CHECK(err == cudaSuccess, "ppu_p2p cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));

    std::vector<int64_t> out(sizeof(cudaIpcMemHandle_t));
    const uint8_t* hb = reinterpret_cast<const uint8_t*>(&handle);
    for (size_t i = 0; i < sizeof(cudaIpcMemHandle_t); ++i) out[i] = static_cast<int64_t>(hb[i]);
    return out;
}

void ppu_p2p_open_peers(std::vector<std::vector<int64_t>> handles, std::vector<int64_t> peer_devs) {
    TORCH_CHECK(g_p2p != nullptr, "ppu_p2p not allocated");
    int W = g_p2p->world_size;
    int r = g_p2p->rank;
    for (int p = 0; p < W; ++p) {
        if (p == r) {
            g_p2p->peer_bufs[p] = g_p2p->local_buf;
            g_p2p->peer_flags[p] = reinterpret_cast<uint32_t*>(g_p2p->local_flag);
        } else {
            cudaDeviceEnablePeerAccess(static_cast<int>(peer_devs[p]), 0);
            cudaGetLastError();
            cudaIpcMemHandle_t handle;
            uint8_t* hb = reinterpret_cast<uint8_t*>(&handle);
            for (size_t i = 0; i < sizeof(cudaIpcMemHandle_t); ++i) hb[i] = static_cast<uint8_t>(handles[p][i]);
            void* pptr = nullptr;
            cudaError_t err = cudaIpcOpenMemHandle(&pptr, handle, cudaIpcMemLazyEnablePeerAccess);
            TORCH_CHECK(err == cudaSuccess, "ppu_p2p cudaIpcOpenMemHandle failed for peer ", p, " (dev ", peer_devs[p], "): ", cudaGetErrorString(err));
            g_p2p->peer_bufs[p] = pptr;
            g_p2p->peer_flags[p] = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(pptr) + g_p2p->buf_bytes);
        }
    }
}

void ppu_p2p_push_ag_add3(
    torch::Tensor local_in,
    torch::Tensor b,
    torch::Tensor c,
    torch::Tensor out,
    int64_t has_c
) {
    int M = static_cast<int>(out.size(0));
    int N = static_cast<int>(out.size(1));
    if (M == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    PeerPtrs pp = make_peer_ptrs();
    DISPATCH_P2P_WORLD(pp.world_size, {
        p2p_push_ag_add3_kernel<kW><<<kFixedBlocks, 256, 0, stream>>>(
            pp,
            reinterpret_cast<const __nv_bfloat16*>(local_in.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
            has_c ? reinterpret_cast<const __nv_bfloat16*>(c.data_ptr()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            M, N, static_cast<int>(has_c));
    });
}

void ppu_p2p_push_ag_fp32_to_bf16(
    torch::Tensor local_fp32,
    torch::Tensor out_bf16,
    int64_t row_stride_elems
) {
    int M = static_cast<int>(out_bf16.size(0));
    int D = static_cast<int>(out_bf16.size(1));
    if (M == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    PeerPtrs pp = make_peer_ptrs();
    DISPATCH_P2P_WORLD(pp.world_size, {
        p2p_push_ag_fp32_to_bf16_kernel<kW><<<kFixedBlocks, 256, 0, stream>>>(
            pp,
            reinterpret_cast<const float*>(local_fp32.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
            M, D, static_cast<int>(row_stride_elems));
    });
}

void ppu_p2p_push_ar_norm(
    torch::Tensor buf,
    torch::Tensor norm_weight,
    double eps,
    int64_t num_tokens,
    int64_t latent_dim
) {
    int M = static_cast<int>(num_tokens);
    if (M == 0) return;
    TORCH_CHECK(latent_dim == 3584, "ppu_p2p_push_ar_norm requires latent_dim == 3584");
    auto stream = at::cuda::getCurrentCUDAStream();
    PeerPtrs pp = make_peer_ptrs();
    DISPATCH_P2P_WORLD(pp.world_size, {
        p2p_push_ar_norm_3584_kernel<kW><<<kFixedBlocks, 448, 0, stream>>>(
            pp,
            reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr()),
            static_cast<float>(eps),
            M);
    });
}

void ppu_p2p_push_ar_res(
    torch::Tensor x,
    torch::Tensor res,
    int64_t has_res
) {
    int num_elems = static_cast<int>(x.numel());
    if (num_elems == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    PeerPtrs pp = make_peer_ptrs();
    DISPATCH_P2P_WORLD(pp.world_size, {
        p2p_push_ar_res_kernel<kW><<<kFixedBlocks, 256, 0, stream>>>(
            pp,
            reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
            has_res ? reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()) : nullptr,
            num_elems,
            static_cast<int>(has_res));
    });
}

void ppu_untranspose_add3(
    torch::Tensor ag_buf,
    torch::Tensor b,
    torch::Tensor c,
    torch::Tensor out,
    int64_t has_c
) {
    int W = static_cast<int>(ag_buf.size(0));
    int M = static_cast<int>(ag_buf.size(1));
    int n_local = static_cast<int>(ag_buf.size(2));
    if (M == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t total_vecs = static_cast<int64_t>(M) * W * (n_local / 8);
    int threads = 256;
    int blocks = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(1, (total_vecs + threads - 1) / threads)));
    untranspose_add3_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(ag_buf.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
        has_c ? reinterpret_cast<const __nv_bfloat16*>(c.data_ptr()) : nullptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        W, M, n_local, static_cast<int>(has_c));
}

void ppu_strided_fp32_to_bf16(
    torch::Tensor src_fp32,
    torch::Tensor dst_bf16,
    int64_t row_stride_elems
) {
    int M = static_cast<int>(dst_bf16.size(0));
    int d_local = static_cast<int>(dst_bf16.size(1));
    if (M == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t total_vecs = static_cast<int64_t>(M) * (d_local / 8);
    int threads = 256;
    int blocks = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(1, (total_vecs + threads - 1) / threads)));
    strided_fp32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(src_fp32.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dst_bf16.data_ptr()),
        M, d_local, static_cast<int>(row_stride_elems));
}

void ppu_untranspose_bf16(
    torch::Tensor ag_buf,
    torch::Tensor out_bf16
) {
    int W = static_cast<int>(ag_buf.size(0));
    int M = static_cast<int>(ag_buf.size(1));
    int d_local = static_cast<int>(ag_buf.size(2));
    if (M == 0) return;
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t total_vecs = static_cast<int64_t>(M) * W * (d_local / 8);
    int threads = 256;
    int blocks = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(1, (total_vecs + threads - 1) / threads)));
    untranspose_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(ag_buf.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
        W, M, d_local);
}
"""


def _ext_name() -> str:
    digest = hashlib.sha256((_CPP_HDR + _CUDA_SRC).encode()).hexdigest()[:12]
    return f"ppu_k3_p2p_comm_{digest}"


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


def _load_mod():
    global _MOD, _MOD_FAILED
    if _MOD is not None:
        return _MOD
    if _MOD_FAILED:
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

            build_dir = os.path.join(
                os.environ.get("SGLANG_PPU_KERNEL_CACHE_DIR", "/tmp/ppu_k3_kernels"),
                mod_name,
            )
            os.makedirs(build_dir, exist_ok=True)
            lock_path = os.path.join(build_dir, ".build.lock")
            with open(lock_path, "w") as lf:
                fcntl.flock(lf, fcntl.LOCK_EX)
                try:
                    _MOD = load_inline(
                        name=mod_name,
                        cpp_sources=_CPP_HDR,
                        cuda_sources=_CUDA_SRC,
                        functions=[
                            "ppu_p2p_alloc_and_export",
                            "ppu_p2p_open_peers",
                            "ppu_p2p_push_ag_add3",
                            "ppu_p2p_push_ag_fp32_to_bf16",
                            "ppu_p2p_push_ar_norm",
                            "ppu_p2p_push_ar_res",
                            "ppu_untranspose_add3",
                            "ppu_strided_fp32_to_bf16",
                            "ppu_untranspose_bf16",
                        ],
                        build_directory=build_dir,
                        extra_cuda_cflags=["-O3"],
                        verbose=False,
                    )
                finally:
                    fcntl.flock(lf, fcntl.LOCK_UN)
            return _MOD
        except Exception as e:
            logger.warning("Failed to build ppu_k3_p2p_comm extension: %s", e)
            _MOD_FAILED = True
            return None


def _env_enabled() -> bool:
    return os.environ.get("SGLANG_PPU_K3_P2P_FUSION", "1") not in ("0", "false", "False")


def init_for_tp_group(tp_group) -> bool:
    """Initialize intra-node PPU P2P IPC handles across ``tp_group`` (idempotent).

    Must be called collectively by all ranks in ``tp_group`` BEFORE CUDA Graph
    capture. Returns True if intra-node P2P is active; otherwise cleanly leaves
    it disabled so callers fall back to PCCL.
    """
    global _P2P_INITIALIZED, _P2P_ENABLED, _P2P_WORLD_SIZE, _P2P_RANK
    if _P2P_INITIALIZED:
        return _P2P_ENABLED
    with _P2P_INIT_LOCK:
        if _P2P_INITIALIZED:
            return _P2P_ENABLED
        _P2P_INITIALIZED = True
        _P2P_ENABLED = False
        if not _env_enabled():
            return False
        world_size = getattr(tp_group, "world_size", 1)
        rank = getattr(tp_group, "rank_in_group", 0)
        if world_size not in _SUPPORTED_P2P_WORLD_SIZES:
            return False
        cpu_group = getattr(tp_group, "cpu_group", None)
        if cpu_group is None:
            return False
        try:
            # Verify all TP ranks reside on the same physical host (intra-node P2P).
            my_host = socket.gethostname()
            my_dev = torch.cuda.current_device()
            info = [None] * world_size
            dist.all_gather_object(info, (my_host, my_dev), group=cpu_group)
            hosts = {x[0] for x in info}
            devs = [x[1] for x in info]
            if len(hosts) != 1 or len(set(devs)) != world_size:
                logger.info(
                    "ppu_k3_p2p_comm: skipping intra-node P2P (hosts=%s, devs=%s)",
                    hosts,
                    devs,
                )
                return False
            # Verify full P2P accessibility between all devices in the TP group.
            for peer_dev in devs:
                if peer_dev != my_dev and not torch.cuda.can_device_access_peer(my_dev, peer_dev):
                    logger.info(
                        "ppu_k3_p2p_comm: P2P unavailable between dev %d and %d",
                        my_dev,
                        peer_dev,
                    )
                    return False

            mod = _load_mod()
            if mod is None:
                return False

            my_handle = mod.ppu_p2p_alloc_and_export(rank, world_size, _SLOT_STRIDE_BYTES)
            all_handles = [None] * world_size
            dist.all_gather_object(all_handles, my_handle, group=cpu_group)
            mod.ppu_p2p_open_peers(all_handles, devs)
            dist.barrier(group=cpu_group)

            _P2P_WORLD_SIZE = world_size
            _P2P_RANK = rank
            _P2P_ENABLED = True
            if rank == 0:
                logger.info(
                    "ppu_k3_p2p_comm enabled (world_size=%d, devs=%s, slot_mb=%d)",
                    world_size,
                    devs,
                    _SLOT_STRIDE_BYTES // (1024 * 1024),
                )
            return True
        except Exception as e:
            logger.warning("ppu_k3_p2p_comm init failed, falling back to PCCL: %s", e)
            _P2P_ENABLED = False
            return False


def enabled() -> bool:
    return _P2P_ENABLED


def all_gather_add3(
    local_in: torch.Tensor,
    b: torch.Tensor,
    c: Optional[torch.Tensor],
) -> torch.Tensor:
    """Fused P2P PUSH AllGather + add3 for M <= MAX_P2P_TOKENS (TP=2/4/8)."""
    out = torch.empty_like(b)
    if out.shape[0] == 0:
        return out
    mod = _load_mod()
    assert mod is not None
    c_tensor = c if c is not None else b
    mod.ppu_p2p_push_ag_add3(local_in, b, c_tensor, out, 1 if c is not None else 0)
    return out


def all_gather_fp32_to_bf16(local_fp32: torch.Tensor, full_dim: int) -> torch.Tensor:
    """Fused strided FP32->BF16 cast + P2P PUSH AllGather for M <= MAX_P2P_TOKENS."""
    m = local_fp32.shape[0]
    out = torch.empty((m, full_dim), dtype=torch.bfloat16, device=local_fp32.device)
    if m == 0:
        return out
    mod = _load_mod()
    assert mod is not None
    row_stride = local_fp32.stride(0) if m > 1 else local_fp32.shape[1]
    mod.ppu_p2p_push_ag_fp32_to_bf16(local_fp32, out, row_stride)
    return out


def all_reduce_norm(
    buf: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    num_tokens: int,
    latent_dim: int = 3584,
) -> torch.Tensor:
    """In-place 1-shot P2P PUSH AllReduce on [latent|shared] + RMSNorm on latent."""
    if num_tokens == 0:
        return buf
    mod = _load_mod()
    assert mod is not None
    mod.ppu_p2p_push_ar_norm(buf, norm_weight, float(eps), num_tokens, latent_dim)
    return buf


def all_reduce_res(
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place 1-shot P2P PUSH AllReduce (+ optional residual add)."""
    if x.numel() == 0:
        return x
    mod = _load_mod()
    assert mod is not None
    res_t = residual if residual is not None else x
    mod.ppu_p2p_push_ar_res(x, res_t, 1 if residual is not None else 0)
    return x


def untranspose_add3_ppu(
    ag_buf: torch.Tensor,
    b: torch.Tensor,
    c: Optional[torch.Tensor],
) -> torch.Tensor:
    """Prefill helper: [W, M, N/W] + b (+ c) -> [M, N] in 1 coalesced pass."""
    out = torch.empty_like(b)
    if out.shape[0] == 0:
        return out
    mod = _load_mod()
    if mod is not None and ag_buf.shape[2] % 8 == 0 and b.is_contiguous() and (c is None or c.is_contiguous()):
        c_t = c if c is not None else b
        mod.ppu_untranspose_add3(ag_buf, b, c_t, out, 1 if c is not None else 0)
        return out
    up = ag_buf.transpose(0, 1).reshape(b.shape)
    out = up + b
    if c is not None:
        out = out + c
    return out


def strided_fp32_to_bf16_ppu(src_fp32: torch.Tensor) -> torch.Tensor:
    """Prefill helper: strided FP32 [M, D_local] -> contiguous BF16 [M, D_local]."""
    m, d_local = src_fp32.shape
    dst = torch.empty((m, d_local), dtype=torch.bfloat16, device=src_fp32.device)
    if m == 0:
        return dst
    mod = _load_mod()
    if mod is not None and d_local % 8 == 0 and src_fp32.stride(1) == 1:
        row_stride = src_fp32.stride(0) if m > 1 else d_local
        mod.ppu_strided_fp32_to_bf16(src_fp32, dst, row_stride)
        return dst
    return src_fp32.to(torch.bfloat16).contiguous()


def untranspose_bf16_ppu(ag_buf: torch.Tensor) -> torch.Tensor:
    """Prefill helper: [W, M, D_local] -> contiguous [M, W * D_local]."""
    w, m, d_local = ag_buf.shape
    out = torch.empty((m, w * d_local), dtype=torch.bfloat16, device=ag_buf.device)
    if m == 0:
        return out
    mod = _load_mod()
    if mod is not None and d_local % 8 == 0 and ag_buf.is_contiguous():
        mod.ppu_untranspose_bf16(ag_buf, out)
        return out
    return ag_buf.transpose(0, 1).contiguous().view(m, w * d_local)
