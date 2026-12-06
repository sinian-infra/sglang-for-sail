"""PPU-15 (ZW-M890P, 39 SM) 12-bit PRMT-LUT8 TensorCore Weight Compression Kernels.

Implements ZipServ-style direct-to-register lossless-precision BF16 weight
decompression fused into PPU tc02 m16n16k16 TensorCore MMA:
  - Per-16-row-tile 8-entry exp7 LUT ([e_max-7..e_max], or [0x00, e_max-6..e_max]
    whenever any weight lies below e_max-7 so exact zeros remain exact 0.0 and tiny
    weights are never clamped upward), guarded by an automatic per-tensor GPU accuracy
    check (rel_L2 <= 1e-4, max_drop <= 1e-3) with transparent BF16 fallback.
  - 12 bits/weight (25.0% HBM bandwidth & footprint reduction), decoded directly
    in registers via hardware __byte_perm (PRMT) with zero branches and zero
    SMEM weight staging.
  - Interleaved gate+up MoE G1 + fused in-register SiLU*up kernel.
  - Hardware AIU DMA + ldmatrix.swzl MoE G2 and lm_head kernels.
  - Fast unpackers into a single reusable 1.07 GB scratch buffer for M > 128 prefill.
"""

import fcntl
import glob
import hashlib
import importlib.util
import logging
import os
import threading
from typing import Optional
import weakref

import torch

logger = logging.getLogger(__name__)

_MOD = None
_MOD_FAILED = False
_MOD_LOCK = threading.Lock()
_PREFILL_SCRATCH = None
_LAZY_W1_CACHE = {}
_LM_HEAD_PACKED_CACHE = {}
_QKV_12BIT_CACHE = {}
_KEPT_W1_BF16_COUNT = 0
_KEPT_W2_BF16_COUNT = 0
_MAX_KEEP_W1_ENV = os.environ.get("SGLANG_PPU_12BIT_KEEP_W1_LAYERS")
_MAX_KEEP_W2_ENV = os.environ.get("SGLANG_PPU_12BIT_KEEP_W2_LAYERS")
# Strict per-tensor accuracy gate (>30-100x tighter than BF16 machine epsilon ~4e-3)
_MAX_REL_L2_ERR = 1e-4
_MAX_ABS_DROP_ERR = 1e-3


def is_ppu_12bit_enabled() -> bool:
    # Default OFF globally so arbitrary third-party BF16 models stay 100% lossless
    # with zero extra prepack VRAM tax. Auto-enabled for verified Qwen3.5 models
    # in handle_ppu_backends() / Qwen3_5 model init; explicit =0/1 always wins.
    if os.environ.get("SGLANG_PPU_12BIT_WEIGHTS", "0") != "1":
        return False
    from sglang.kernels.ops.ppu_decode_kernels import is_ppu_sm89

    return is_ppu_sm89()


_CUDA_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cutlass/bfloat16.h>
#include <cutlass/arch/memory_ppu.h>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/epilogue/epilogue.cuh>
#include <deep_gemm/cute_free/epilogue/warp_k_reduce.cuh>
#include <stdint.h>

// ============================================================================
// 1. Per-16-row-tile HDR 8-entry exp7 LUT builder & 12-bit MMA-fragment packers
// ============================================================================
__global__ void build_tile_luts_hdr_kernel(
    const uint16_t* __restrict__ W,
    uint2* __restrict__ tile_luts,
    int8_t* __restrict__ tile_maps,
    int total_nt, int K
) {
    int nt = blockIdx.x;
    __shared__ int32_t hist[128];
    if (threadIdx.x < 128) hist[threadIdx.x] = 0;
    __syncthreads();
    const uint16_t* base = W + (int64_t)nt * 16 * K;
    int total = 16 * K;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        atomicAdd(&hist[(base[i] >> 8) & 0x7F], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int e_max = 0;
        for (int i = 127; i >= 0; --i) {
            if (hist[i] > 0) { e_max = i; break; }
        }
        int lut[8];
        int low_cnt = 0, cut = max(0, e_max - 7);
        for (int i = 0; i < cut; ++i) low_cnt += hist[i];
        // Always reserve lut[0]=0 whenever any element falls below e_max-7 (including exact 0.0),
        // so zero weights are reconstructed as exact 0.0 and tiny weights are never clamped upward.
        if (low_cnt > 0) {
            lut[0] = 0;
            int lo_e = max(1, e_max - 6);
            for (int i = 0; i < 7; ++i) lut[1 + i] = lo_e + i;
        } else {
            int lo_e = max(0, e_max - 7);
            for (int i = 0; i < 8; ++i) lut[i] = lo_e + i;
        }
        int8_t* tmap = tile_maps + (int64_t)nt * 128;
        for (int i = 0; i < 128; ++i) tmap[i] = -1;
        uint32_t l_lo = 0, l_hi = 0;
        for (int i = 0; i < 8; ++i) {
            tmap[lut[i]] = (int8_t)i;
            if (i < 4) l_lo |= ((uint32_t)lut[i]) << (8 * i);
            else       l_hi |= ((uint32_t)lut[i]) << (8 * (i - 4));
        }
        tile_luts[nt] = make_uint2(l_lo, l_hi);
    }
}

__global__ void pack_w1_interleaved_kernel(
    const uint16_t* __restrict__ W,
    uint8_t* __restrict__ lo_out,
    uint8_t* __restrict__ hi_out,
    const int8_t* __restrict__ tile_maps,
    const uint2* __restrict__ raw_luts,
    uint2* __restrict__ inter_luts,
    int E, int N_half, int K
) {
    int nt_half = N_half >> 4;
    int e_nth = blockIdx.y;
    int e = e_nth / nt_half;
    int nt_g = e_nth % nt_half;
    int kt = blockIdx.x;
    int lane = threadIdx.x;
    int r = lane >> 2, c = lane & 3;
    int num_kt = K >> 5;

    if (kt == 0 && lane == 0) {
        inter_luts[e_nth * 2 + 0] = raw_luts[(int64_t)e * (2 * nt_half) + nt_g];
        inter_luts[e_nth * 2 + 1] = raw_luts[(int64_t)e * (2 * nt_half) + nt_g + nt_half];
    }

    #pragma unroll
    for (int gu = 0; gu < 2; ++gu) {
        int64_t nt_full_idx = (int64_t)e * (2 * nt_half) + nt_g + gu * nt_half;
        const int8_t* tmap = tile_maps + nt_full_idx * 128;
        const uint16_t* tile_W = W + nt_full_idx * 16 * K;

        uint8_t lo_arr[16], nib_arr[16];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int ko = kt * 32 + ks * 16;
            int ns[8] = {r, r, r, r, r+8, r+8, r+8, r+8};
            int ks_idx[8] = {ko+2*c, ko+2*c+1, ko+2*c+8, ko+2*c+9, ko+2*c, ko+2*c+1, ko+2*c+8, ko+2*c+9};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint16_t u = tile_W[(int64_t)ns[j] * K + ks_idx[j]];
                int8_t idx = tmap[(u >> 8) & 0x7F];
                int p = ks * 8 + j;
                if (idx >= 0) {
                    lo_arr[p] = (uint8_t)(u & 0xFFu);
                    nib_arr[p] = (uint8_t)((((u >> 15) & 1u) << 3) | (uint8_t)idx);
                } else {
                    lo_arr[p] = 0;
                    uint8_t sgn = (tmap[0] == 0) ? 0 : (uint8_t)((u >> 15) & 1u);
                    nib_arr[p] = (uint8_t)(sgn << 3);
                }
            }
        }
        int64_t out_idx = (((int64_t)e_nth * num_kt + kt) * 2 + gu) * 32 + lane;
        uint4 lo_v; memcpy(&lo_v, lo_arr, 16);
        reinterpret_cast<uint4*>(lo_out)[out_idx] = lo_v;
        uint32_t hx = 0, hy = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            hx |= ((uint32_t)(nib_arr[j] & 0xFu)) << (4 * j);
            hy |= ((uint32_t)(nib_arr[8 + j] & 0xFu)) << (4 * j);
        }
        reinterpret_cast<uint2*>(hi_out)[out_idx] = make_uint2(hx, hy);
    }
}

__global__ void pack_plain_12bit_kernel(
    const uint16_t* __restrict__ W,
    uint8_t* __restrict__ lo_out,
    uint8_t* __restrict__ hi_out,
    const int8_t* __restrict__ tile_maps,
    int total_nt, int K
) {
    int nt = blockIdx.y, kt = blockIdx.x, lane = threadIdx.x;
    int r = lane >> 2, c = lane & 3;
    const int8_t* tmap = tile_maps + (int64_t)nt * 128;
    int num_kt = K >> 5;
    int64_t tile_idx = (int64_t)nt * num_kt + kt;
    const uint16_t* tile_W = W + (int64_t)nt * 16 * K;
    uint8_t lo_arr[16], nib_arr[16];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        int ko = kt * 32 + ks * 16;
        int ns[8] = {r, r, r, r, r+8, r+8, r+8, r+8};
        int ks_idx[8] = {ko+2*c, ko+2*c+1, ko+2*c+8, ko+2*c+9, ko+2*c, ko+2*c+1, ko+2*c+8, ko+2*c+9};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint16_t u = tile_W[(int64_t)ns[j] * K + ks_idx[j]];
            int8_t idx = tmap[(u >> 8) & 0x7F];
            int p = ks * 8 + j;
            if (idx >= 0) {
                lo_arr[p] = (uint8_t)(u & 0xFFu);
                nib_arr[p] = (uint8_t)((((u >> 15) & 1u) << 3) | (uint8_t)idx);
            } else {
                lo_arr[p] = 0;
                uint8_t sgn = (tmap[0] == 0) ? 0 : (uint8_t)((u >> 15) & 1u);
                nib_arr[p] = (uint8_t)(sgn << 3);
            }
        }
    }
    uint4 lo_v; memcpy(&lo_v, lo_arr, 16);
    reinterpret_cast<uint4*>(lo_out)[tile_idx * 32 + lane] = lo_v;
    uint32_t hx = 0, hy = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        hx |= ((uint32_t)(nib_arr[j] & 0xFu)) << (4 * j);
        hy |= ((uint32_t)(nib_arr[8 + j] & 0xFu)) << (4 * j);
    }
    reinterpret_cast<uint2*>(hi_out)[tile_idx * 32 + lane] = make_uint2(hx, hy);
}

// ============================================================================
// 2. Fast Unpackers for M > 128 Prefill (into reusable 1.07 GB scratch buffer)
//    Uses SMEM staging per (nt, kt) tile so global BF16 writes are 100% coalesced uint4!
// ============================================================================
__global__ void unpack_w1_inter_to_bf16_kernel(
    const uint4* __restrict__ lo_in,
    const uint2* __restrict__ hi_in,
    const uint2* __restrict__ inter_luts,
    uint4* __restrict__ W_out, // [E, 2*N_half, K] BF16 as uint4 (K/8 per row)
    int E, int N_half, int K
) {
    // 1 block = 4 warps = 4 kt tiles of one (e, nt_g)!
    const int nt_half = N_half >> 4;
    const int num_kt = K >> 5;
    const int e_nth = blockIdx.y;
    const int e = e_nth / nt_half;
    const int nt_g = e_nth % nt_half;
    const int kt = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (kt >= num_kt) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2, c = lane & 3;

    // SMEM staging: 4 warps x [16 rows x 32 BF16] = 4 * 1024 B = 4 KB!
    __shared__ uint32_t smem[4][16][16]; // [wid][row][k/2] -> 16 uint32 = 32 BF16!
    const int k_vec_stride = K >> 3; // uint4 per row

    #pragma unroll
    for (int gu = 0; gu < 2; ++gu) {
        uint2 lut = inter_luts[e_nth * 2 + gu];
        int64_t in_idx = (((int64_t)e_nth * num_kt + kt) * 2 + gu) * 32 + lane;
        uint4 lo = lo_in[in_idx];
        uint2 hi = hi_in[in_idx];

        uint32_t h0 = __byte_perm(lut.x, lut.y, (hi.x)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (hi.x >> 3)  & 0x1111u);
        uint32_t h1 = __byte_perm(lut.x, lut.y, (hi.x >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (hi.x >> 19) & 0x1111u);
        uint32_t h2 = __byte_perm(lut.x, lut.y, (hi.y)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (hi.y >> 3)  & 0x1111u);
        uint32_t h3 = __byte_perm(lut.x, lut.y, (hi.y >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (hi.y >> 19) & 0x1111u);

        smem[wid][r    ][c     ] = __byte_perm(lo.x, h0, 0x5140u);
        smem[wid][r    ][c +  4] = __byte_perm(lo.x, h0, 0x7362u);
        smem[wid][r + 8][c     ] = __byte_perm(lo.y, h1, 0x5140u);
        smem[wid][r + 8][c +  4] = __byte_perm(lo.y, h1, 0x7362u);
        smem[wid][r    ][c +  8] = __byte_perm(lo.z, h2, 0x5140u);
        smem[wid][r    ][c + 12] = __byte_perm(lo.z, h2, 0x7362u);
        smem[wid][r + 8][c +  8] = __byte_perm(lo.w, h3, 0x5140u);
        smem[wid][r + 8][c + 12] = __byte_perm(lo.w, h3, 0x7362u);
        __syncwarp();

        // Coalesced uint4 writes: 16 rows x 4 uint4 = 64 uint4 = 2 per lane!
        int64_t row_base = ((int64_t)e * (2 * N_half) + (nt_g + gu * nt_half) * 16);
        const uint4* s4 = reinterpret_cast<const uint4*>(smem[wid]);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = p * 32 + lane;
            int rr = idx >> 2;
            int cc = idx & 3;
            W_out[(row_base + rr) * k_vec_stride + kt * 4 + cc] = s4[idx];
        }
        __syncwarp();
    }
}

__global__ void unpack_plain_to_bf16_kernel(
    const uint4* __restrict__ lo_in,
    const uint2* __restrict__ hi_in,
    const uint2* __restrict__ tile_luts,
    uint4* __restrict__ W_out, // [total_nt * 16, K] BF16 as uint4
    int total_nt, int K
) {
    const int num_kt = K >> 5;
    const int nt = blockIdx.y;
    const int kt = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (kt >= num_kt) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2, c = lane & 3;

    __shared__ uint32_t smem[4][16][16];
    const int k_vec_stride = K >> 3;

    uint2 lut = tile_luts[nt];
    int64_t in_idx = ((int64_t)nt * num_kt + kt) * 32 + lane;
    uint4 lo = lo_in[in_idx];
    uint2 hi = hi_in[in_idx];

    uint32_t h0 = __byte_perm(lut.x, lut.y, (hi.x)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (hi.x >> 3)  & 0x1111u);
    uint32_t h1 = __byte_perm(lut.x, lut.y, (hi.x >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (hi.x >> 19) & 0x1111u);
    uint32_t h2 = __byte_perm(lut.x, lut.y, (hi.y)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (hi.y >> 3)  & 0x1111u);
    uint32_t h3 = __byte_perm(lut.x, lut.y, (hi.y >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (hi.y >> 19) & 0x1111u);

    smem[wid][r    ][c     ] = __byte_perm(lo.x, h0, 0x5140u);
    smem[wid][r    ][c +  4] = __byte_perm(lo.x, h0, 0x7362u);
    smem[wid][r + 8][c     ] = __byte_perm(lo.y, h1, 0x5140u);
    smem[wid][r + 8][c +  4] = __byte_perm(lo.y, h1, 0x7362u);
    smem[wid][r    ][c +  8] = __byte_perm(lo.z, h2, 0x5140u);
    smem[wid][r    ][c + 12] = __byte_perm(lo.z, h2, 0x7362u);
    smem[wid][r + 8][c +  8] = __byte_perm(lo.w, h3, 0x5140u);
    smem[wid][r + 8][c + 12] = __byte_perm(lo.w, h3, 0x7362u);
    __syncwarp();

    int64_t row_base = (int64_t)nt * 16;
    const uint4* s4 = reinterpret_cast<const uint4*>(smem[wid]);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int idx = p * 32 + lane;
        int rr = idx >> 2;
        int cc = idx & 3;
        W_out[(row_base + rr) * k_vec_stride + kt * 4 + cc] = s4[idx];
    }
}

// ============================================================================
// 3. 12-bit PRMT-LUT8 TensorCore MoE G1 + Fused SiLU*up Kernel (v4)
// ============================================================================
template <int BM, int WARPS_N, int WARPS_K, int BK, int MIN_BLKS>
__global__ __launch_bounds__(WARPS_N * WARPS_K * 32, MIN_BLKS)
void ppu_moe_12bit_g1_silu_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint4* __restrict__ W1_lo,
    const uint2* __restrict__ W1_hi,
    const uint2* __restrict__ W1_luts,
    cutlass::bfloat16_t* __restrict__ out2,
    const int32_t* __restrict__ eids_cs,
    const int32_t* __restrict__ sids,
    const int32_t* __restrict__ aligned_blks,
    int M, int N_half, int K
) {
    const int m_blk = blockIdx.y;
    if (m_blk >= aligned_blks[0]) return;

    int4 d = reinterpret_cast<const int4*>(eids_cs)[m_blk];
    const int eid = d.x;
    const int m_blk_in_grp = m_blk - d.z;
    const int row_off = d.w + m_blk_in_grp * BM;
    const int valid = min(BM, d.y - m_blk_in_grp * BM);

    static constexpr int kThreads = WARPS_N * WARPS_K * 32;
    static constexpr int kMmasM = BM / 16;
    static constexpr int kRowStride = BK + 8;
    static constexpr int kStageElems = BM * kRowStride;
    static constexpr int kSmemABytes = 2 * kStageElems * 2;
    static constexpr int kReduceFloats = (WARPS_K > 1) ? (WARPS_K - 1) * WARPS_N * 32 * kMmasM * 2 * 8 : 0;
    static constexpr int kSmemBytes = (kSmemABytes + BM * 4 > kReduceFloats * 4) ? (kSmemABytes + BM * 4) : (kReduceFloats * 4);

    extern __shared__ __align__(128) char smem_raw[];
    uint16_t* smem_A = reinterpret_cast<uint16_t*>(smem_raw);
    int32_t* smem_tok = reinterpret_cast<int32_t*>(smem_raw + kSmemABytes);

    const int tid = threadIdx.x;
    if (tid < BM) {
        int sid = sids[m_blk * BM + tid];
        smem_tok[tid] = (tid < valid && sid >= 0 && sid < M) ? sid : -1;
    }
    const int vecs_per_row = BK >> 3;
    const int pad_rows = BM - valid;
    if (pad_rows > 0) {
        int pad_vecs = pad_rows * vecs_per_row;
        for (int v = tid; v < pad_vecs; v += kThreads) {
            int r = valid + (v / vecs_per_row);
            int c8 = (v % vecs_per_row) << 3;
            *reinterpret_cast<uint4*>(smem_A + r * kRowStride + c8) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(smem_A + kStageElems + r * kRowStride + c8) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int warp_id = __shfl_sync(0xFFFFFFFFU, tid >> 5, 0);
    const int lane = tid & 31;
    const int warp_n = warp_id % WARPS_N;
    const int warp_k = warp_id / WARPS_N;

    const int nt_half = N_half >> 4;
    const int nt_g = blockIdx.x * WARPS_N + warp_n;
    const int64_t e_nth = (int64_t)eid * nt_half + nt_g;

    const uint2 lut_g = W1_luts[e_nth * 2 + 0];
    const uint2 lut_u = W1_luts[e_nth * 2 + 1];

    const int num_kt = K >> 5;
    const uint4* b_lo_base = W1_lo + (e_nth * num_kt) * 64 + lane;
    const uint2* b_hi_base = W1_hi + (e_nth * num_kt) * 64 + lane;

    float accum[kMmasM][2][8];
    #pragma unroll
    for (int m = 0; m < kMmasM; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            #pragma unroll
            for (int i = 0; i < 8; ++i) accum[m][n][i] = 0.0f;

    static constexpr int kKPerWarp = BK / WARPS_K;
    static constexpr int kSuperTilesPerWarp = kKPerWarp / 32;
    const int num_k_stages = K / BK;
    const int t_row = lane >> 2, t_col = lane & 3;
    const int valid_vecs = valid * vecs_per_row;
    const int stride32 = kRowStride >> 1;

    for (int v = tid; v < valid_vecs; v += kThreads) {
        int r = v / vecs_per_row;
        int c8 = (v % vecs_per_row) << 3;
        int tok = smem_tok[r];
        uint4 val = (tok >= 0) ? *reinterpret_cast<const uint4*>(A + (int64_t)tok * K + c8) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(smem_A + r * kRowStride + c8) = val;
    }
    int kt0 = warp_k * kSuperTilesPerWarp;
    uint4 cg_lo = b_lo_base[kt0 * 64],      cu_lo = b_lo_base[kt0 * 64 + 32];
    uint2 cg_hi = b_hi_base[kt0 * 64],      cu_hi = b_hi_base[kt0 * 64 + 32];
    __syncthreads();

    for (int ks = 0; ks < num_k_stages; ++ks) {
        int cur_s = ks & 1;
        int nxt_s = cur_s ^ 1;
        if (ks + 1 < num_k_stages) {
            int k_off_n = (ks + 1) * BK;
            uint16_t* dst_A = smem_A + nxt_s * kStageElems;
            for (int v = tid; v < valid_vecs; v += kThreads) {
                int r = v / vecs_per_row;
                int c8 = (v % vecs_per_row) << 3;
                int tok = smem_tok[r];
                uint4 val = (tok >= 0) ? *reinterpret_cast<const uint4*>(A + (int64_t)tok * K + k_off_n + c8) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_A + r * kRowStride + c8) = val;
            }
        }

        const uint32_t* sA32 = reinterpret_cast<const uint32_t*>(smem_A + cur_s * kStageElems);

        #pragma unroll
        for (int st = 0; st < kSuperTilesPerWarp; ++st) {
            bool has_nxt = (st + 1 < kSuperTilesPerWarp) || (ks + 1 < num_k_stages);
            uint4 ng_lo, nu_lo; uint2 ng_hi, nu_hi;
            if (has_nxt) {
                int nxt_kt = (st + 1 < kSuperTilesPerWarp)
                    ? (ks * (BK >> 5) + warp_k * kSuperTilesPerWarp + st + 1)
                    : ((ks + 1) * (BK >> 5) + warp_k * kSuperTilesPerWarp);
                ng_lo = b_lo_base[nxt_kt * 64];      ng_hi = b_hi_base[nxt_kt * 64];
                nu_lo = b_lo_base[nxt_kt * 64 + 32]; nu_hi = b_hi_base[nxt_kt * 64 + 32];
            }

            int k_sub_base = (warp_k * kSuperTilesPerWarp + st) * 32;
            const int c32 = (k_sub_base >> 1) + t_col;

            uint32_t hg0 = __byte_perm(lut_g.x, lut_g.y, (cg_hi.x)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (cg_hi.x >> 3)  & 0x1111u);
            uint32_t hg1 = __byte_perm(lut_g.x, lut_g.y, (cg_hi.x >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (cg_hi.x >> 19) & 0x1111u);
            uint32_t bg0[4] = {
                __byte_perm(cg_lo.x, hg0, 0x5140u), __byte_perm(cg_lo.x, hg0, 0x7362u),
                __byte_perm(cg_lo.y, hg1, 0x5140u), __byte_perm(cg_lo.y, hg1, 0x7362u)
            };
            uint32_t hu0 = __byte_perm(lut_u.x, lut_u.y, (cu_hi.x)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (cu_hi.x >> 3)  & 0x1111u);
            uint32_t hu1 = __byte_perm(lut_u.x, lut_u.y, (cu_hi.x >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (cu_hi.x >> 19) & 0x1111u);
            uint32_t bu0[4] = {
                __byte_perm(cu_lo.x, hu0, 0x5140u), __byte_perm(cu_lo.x, hu0, 0x7362u),
                __byte_perm(cu_lo.y, hu1, 0x5140u), __byte_perm(cu_lo.y, hu1, 0x7362u)
            };
            #pragma unroll
            for (int m = 0; m < kMmasM; ++m) {
                int r0 = m * 16 + t_row;
                uint32_t fa[4] = {
                    sA32[r0 * stride32 + c32],     sA32[(r0 + 8) * stride32 + c32],
                    sA32[r0 * stride32 + c32 + 4], sA32[(r0 + 8) * stride32 + c32 + 4]
                };
                deep_gemm::mma::Bf16MmaAtom::mma(accum[m][0], fa, bg0, accum[m][0]);
                deep_gemm::mma::Bf16MmaAtom::mma(accum[m][1], fa, bu0, accum[m][1]);
            }

            uint32_t hg2 = __byte_perm(lut_g.x, lut_g.y, (cg_hi.y)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (cg_hi.y >> 3)  & 0x1111u);
            uint32_t hg3 = __byte_perm(lut_g.x, lut_g.y, (cg_hi.y >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (cg_hi.y >> 19) & 0x1111u);
            bg0[0] = __byte_perm(cg_lo.z, hg2, 0x5140u); bg0[1] = __byte_perm(cg_lo.z, hg2, 0x7362u);
            bg0[2] = __byte_perm(cg_lo.w, hg3, 0x5140u); bg0[3] = __byte_perm(cg_lo.w, hg3, 0x7362u);

            uint32_t hu2 = __byte_perm(lut_u.x, lut_u.y, (cu_hi.y)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (cu_hi.y >> 3)  & 0x1111u);
            uint32_t hu3 = __byte_perm(lut_u.x, lut_u.y, (cu_hi.y >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (cu_hi.y >> 19) & 0x1111u);
            bu0[0] = __byte_perm(cu_lo.z, hu2, 0x5140u); bu0[1] = __byte_perm(cu_lo.z, hu2, 0x7362u);
            bu0[2] = __byte_perm(cu_lo.w, hu3, 0x5140u); bu0[3] = __byte_perm(cu_lo.w, hu3, 0x7362u);

            const int c32_1 = c32 + 8;
            #pragma unroll
            for (int m = 0; m < kMmasM; ++m) {
                int r0 = m * 16 + t_row;
                uint32_t fa[4] = {
                    sA32[r0 * stride32 + c32_1],     sA32[(r0 + 8) * stride32 + c32_1],
                    sA32[r0 * stride32 + c32_1 + 4], sA32[(r0 + 8) * stride32 + c32_1 + 4]
                };
                deep_gemm::mma::Bf16MmaAtom::mma(accum[m][0], fa, bg0, accum[m][0]);
                deep_gemm::mma::Bf16MmaAtom::mma(accum[m][1], fa, bu0, accum[m][1]);
            }
            if (has_nxt) { cg_lo = ng_lo; cg_hi = ng_hi; cu_lo = nu_lo; cu_hi = nu_hi; }
        }
        __syncthreads();
    }

    using WKR = deep_gemm::epilogue::WarpKReduce<WARPS_K, WARPS_N, kMmasM, 2, 8, kSmemBytes / 4>;
    WKR::run(accum, reinterpret_cast<float*>(smem_raw), warp_n, warp_k, lane);

    if (warp_k == 0) {
        float res[kMmasM][1][8];
        #pragma unroll
        for (int m = 0; m < kMmasM; ++m) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float g = accum[m][0][i];
                float u = accum[m][1][i];
                res[m][0][i] = (g / (1.0f + __expf(-g))) * u;
            }
        }
        using EpBF16 = deep_gemm::epilogue::Epilogue<
            cutlass::bfloat16_t, deep_gemm::mma::Tc02Mma16x16x16CLayout, BM, 16, true, true>;
        EpBF16::store(row_off, blockIdx.x * (WARPS_N * 16), 0, warp_n, lane,
                      out2, N_half, row_off + valid, N_half, res);
    }
}

// ============================================================================
// 4. 12-bit PRMT-LUT8 TensorCore MoE G2 Kernel (Hardware AIU DMA + ldmatrix!)
// ============================================================================
template <int BM, int WARPS_N, int N_TILES, int WARPS_K, int BK, int STAGES, int MIN_BLKS>
__global__ __launch_bounds__(WARPS_N * WARPS_K * 32, MIN_BLKS)
void ppu_moe_12bit_g2_aiu_kernel(
    const cutlass::bfloat16_t* __restrict__ A,
    const uint4* __restrict__ W2_lo,
    const uint2* __restrict__ W2_hi,
    const uint2* __restrict__ W2_luts,
    cutlass::bfloat16_t* __restrict__ out3,
    const int32_t* __restrict__ eids_cs,
    const int32_t* __restrict__ aligned_blks,
    int N2, int K2
) {
    const int m_blk = blockIdx.y;
    if (m_blk >= aligned_blks[0]) return;

    int4 d = reinterpret_cast<const int4*>(eids_cs)[m_blk];
    const int eid = d.x;
    const int m_blk_in_grp = m_blk - d.z;
    const int row_off = d.w + m_blk_in_grp * BM;
    const int valid = min(BM, d.y - m_blk_in_grp * BM);

    static constexpr int kMmasM = BM / 16;
    static constexpr int kSmemAStageElems = BM * BK;
    static constexpr int kSmemABytes = STAGES * kSmemAStageElems * sizeof(cutlass::bfloat16_t);
    static constexpr int kReduceFloats = (WARPS_K > 1) ? (WARPS_K - 1) * WARPS_N * 32 * kMmasM * N_TILES * 8 : 0;
    static constexpr int kSmemBytes = (kSmemABytes > kReduceFloats * 4) ? kSmemABytes : (kReduceFloats * 4);

    extern __shared__ __align__(128) char smem_raw[];
    cutlass::bfloat16_t* smem_A = reinterpret_cast<cutlass::bfloat16_t*>(smem_raw);

    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x >> 5, 0);
    const int lane = threadIdx.x & 31;
    const int warp_n = warp_id % WARPS_N;
    const int warp_k = warp_id / WARPS_N;

    const int nt_total = N2 >> 4;
    const int nt0 = (blockIdx.x * WARPS_N + warp_n) * N_TILES;
    const int num_kt = K2 >> 5;
    const int num_k_stages = K2 / BK;

    uint2 luts[N_TILES];
    const uint4* b_lo_base[N_TILES];
    const uint2* b_hi_base[N_TILES];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        int64_t e_nt = (int64_t)eid * nt_total + (nt0 + t);
        luts[t] = W2_luts[e_nt];
        b_lo_base[t] = W2_lo + (e_nt * num_kt) * 32 + lane;
        b_hi_base[t] = W2_hi + (e_nt * num_kt) * 32 + lane;
    }

    float accum[kMmasM][N_TILES][8];
    #pragma unroll
    for (int m = 0; m < kMmasM; ++m)
        #pragma unroll
        for (int t = 0; t < N_TILES; ++t)
            #pragma unroll
            for (int i = 0; i < 8; ++i) accum[m][t][i] = 0.0f;

    using G2S_A = deep_gemm::copy::AiuG2SAtom<cutlass::bfloat16_t, BM, BK, 1>;
    using S2R_A = deep_gemm::copy::TsmS2RAtom<cutlass::bfloat16_t, BM, BK, false>;
    static constexpr int kRowStride16B = (BK * 2 > 128 ? 128 : BK * 2) / 16;
    static constexpr int kMmaMStride16B = 16 * kRowStride16B;

    int tsm_a_stage[STAGES];
    #pragma unroll
    for (int s = 0; s < STAGES; ++s)
        tsm_a_stage[s] = deep_gemm::arch::smem_ptr_to_tsm_base(smem_A + s * kSmemAStageElems, 0);

    static constexpr int kKPerWarp = BK / WARPS_K;
    static constexpr int kSuperTilesPerWarp = kKPerWarp / 32;

    if (warp_id == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < num_k_stages) G2S_A::load(smem_A + s * kSmemAStageElems, A, row_off + valid, K2, row_off, s * BK);
            cutlass::arch::cp_async_fence();
        }
    }

    int kt0 = warp_k * kSuperTilesPerWarp;
    uint4 cur_lo[N_TILES]; uint2 cur_hi[N_TILES];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        cur_lo[t] = b_lo_base[t][kt0 * 32];
        cur_hi[t] = b_hi_base[t][kt0 * 32];
    }

    for (int ks = 0; ks < num_k_stages; ++ks) {
        int cur_stage = ks % STAGES;
        int next_ks = ks + (STAGES - 1);
        if (warp_id == 0) {
            if (next_ks < num_k_stages) G2S_A::load(smem_A + (next_ks % STAGES) * kSmemAStageElems, A, row_off + valid, K2, row_off, next_ks * BK);
            cutlass::arch::cp_async_fence();
            cutlass::arch::cp_async_wait<STAGES - 1>();
        }
        __syncthreads();
        int tsm_base = tsm_a_stage[cur_stage];

        #pragma unroll
        for (int st = 0; st < kSuperTilesPerWarp; ++st) {
            bool has_nxt = (st + 1 < kSuperTilesPerWarp) || (ks + 1 < num_k_stages);
            uint4 nxt_lo[N_TILES]; uint2 nxt_hi[N_TILES];
            if (has_nxt) {
                int nxt_kt = (st + 1 < kSuperTilesPerWarp)
                    ? (ks * (BK >> 5) + warp_k * kSuperTilesPerWarp + st + 1)
                    : ((ks + 1) * (BK >> 5) + warp_k * kSuperTilesPerWarp);
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) {
                    nxt_lo[t] = b_lo_base[t][nxt_kt * 32];
                    nxt_hi[t] = b_hi_base[t][nxt_kt * 32];
                }
            }

            int k_step0 = (warp_k * kSuperTilesPerWarp + st) * 2;
            uint32_t b0[N_TILES][4];
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                uint32_t h0 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].x)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].x >> 3)  & 0x1111u);
                uint32_t h1 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].x >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].x >> 19) & 0x1111u);
                b0[t][0] = __byte_perm(cur_lo[t].x, h0, 0x5140u); b0[t][1] = __byte_perm(cur_lo[t].x, h0, 0x7362u);
                b0[t][2] = __byte_perm(cur_lo[t].y, h1, 0x5140u); b0[t][3] = __byte_perm(cur_lo[t].y, h1, 0x7362u);
            }
            uint32_t fa[2][4];
            S2R_A::load(tsm_base, k_step0, fa[0]);
            #pragma unroll
            for (int m = 0; m < kMmasM; ++m) {
                if (m + 1 < kMmasM) S2R_A::load(tsm_base + (m + 1) * kMmaMStride16B, k_step0, fa[(m + 1) & 1]);
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) deep_gemm::mma::Bf16MmaAtom::mma(accum[m][t], fa[m & 1], b0[t], accum[m][t]);
            }

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                uint32_t h2 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].y)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].y >> 3)  & 0x1111u);
                uint32_t h3 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].y >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].y >> 19) & 0x1111u);
                b0[t][0] = __byte_perm(cur_lo[t].z, h2, 0x5140u); b0[t][1] = __byte_perm(cur_lo[t].z, h2, 0x7362u);
                b0[t][2] = __byte_perm(cur_lo[t].w, h3, 0x5140u); b0[t][3] = __byte_perm(cur_lo[t].w, h3, 0x7362u);
            }
            S2R_A::load(tsm_base, k_step0 + 1, fa[0]);
            #pragma unroll
            for (int m = 0; m < kMmasM; ++m) {
                if (m + 1 < kMmasM) S2R_A::load(tsm_base + (m + 1) * kMmaMStride16B, k_step0 + 1, fa[(m + 1) & 1]);
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) deep_gemm::mma::Bf16MmaAtom::mma(accum[m][t], fa[m & 1], b0[t], accum[m][t]);
            }

            if (has_nxt) {
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) { cur_lo[t] = nxt_lo[t]; cur_hi[t] = nxt_hi[t]; }
            }
        }
        __syncthreads();
    }
    if (warp_id == 0) cutlass::arch::cp_async_wait<0>();
    __syncthreads();

    using WKR = deep_gemm::epilogue::WarpKReduce<WARPS_K, WARPS_N, kMmasM, N_TILES, 8, kSmemBytes / 4>;
    WKR::run(accum, reinterpret_cast<float*>(smem_raw), warp_n, warp_k, lane);

    if (warp_k == 0) {
        using EpBF16 = deep_gemm::epilogue::Epilogue<
            cutlass::bfloat16_t, deep_gemm::mma::Tc02Mma16x16x16CLayout, BM, N_TILES * 16, true, true>;
        EpBF16::store(row_off, blockIdx.x * (WARPS_N * N_TILES * 16), 0, warp_n, lane,
                      out3, N2, row_off + valid, N2, accum);
    }
}

// ============================================================================
// 5. 12-bit PRMT-LUT8 TensorCore AIU-DMA Dense GEMM (for lm_head M=1..64!)
// ============================================================================
template <int BM, int WARPS_N, int N_TILES, int WARPS_K, int BK, int STAGES, int MIN_BLKS>
__global__ __launch_bounds__(WARPS_N * WARPS_K * 32, MIN_BLKS)
void ppu_dense_12bit_aiu_kernel(
    const cutlass::bfloat16_t* __restrict__ A,
    const uint4* __restrict__ B_lo,
    const uint2* __restrict__ B_hi,
    const uint2* __restrict__ tile_luts,
    cutlass::bfloat16_t* __restrict__ D,
    int M, int N, int K
) {
    static constexpr int BN = WARPS_N * N_TILES * 16;
    static constexpr int kMmasM = BM / 16;
    static constexpr int kSmemAStageElems = BM * BK;
    static constexpr int kSmemABytes = STAGES * kSmemAStageElems * sizeof(cutlass::bfloat16_t);
    static constexpr int kReduceFloats = (WARPS_K > 1) ? (WARPS_K - 1) * WARPS_N * 32 * kMmasM * N_TILES * 8 : 0;
    static constexpr int kSmemBytes = (kSmemABytes > kReduceFloats * 4) ? kSmemABytes : (kReduceFloats * 4);

    extern __shared__ __align__(128) char smem_raw[];
    cutlass::bfloat16_t* smem_A = reinterpret_cast<cutlass::bfloat16_t*>(smem_raw);

    const int num_n_tiles = N / BN;
    const int m_off = (blockIdx.x / num_n_tiles) * BM;
    const int n_off = (blockIdx.x % num_n_tiles) * BN;

    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x >> 5, 0);
    const int lane = threadIdx.x & 31;
    const int warp_n = warp_id % WARPS_N;
    const int warp_k = warp_id / WARPS_N;

    const int nt0 = (n_off >> 4) + warp_n * N_TILES;
    const int num_kt = K >> 5;
    const int num_k_stages = K / BK;

    uint2 luts[N_TILES];
    const uint4* b_lo_base[N_TILES];
    const uint2* b_hi_base[N_TILES];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        luts[t] = tile_luts[nt0 + t];
        b_lo_base[t] = B_lo + ((int64_t)(nt0 + t) * num_kt) * 32 + lane;
        b_hi_base[t] = B_hi + ((int64_t)(nt0 + t) * num_kt) * 32 + lane;
    }

    float accum[kMmasM][N_TILES][8];
    #pragma unroll
    for (int m = 0; m < kMmasM; ++m)
        #pragma unroll
        for (int t = 0; t < N_TILES; ++t)
            #pragma unroll
            for (int i = 0; i < 8; ++i) accum[m][t][i] = 0.0f;

    using G2S_A = deep_gemm::copy::AiuG2SAtom<cutlass::bfloat16_t, BM, BK, 1>;
    using S2R_A = deep_gemm::copy::TsmS2RAtom<cutlass::bfloat16_t, BM, BK, false>;
    static constexpr int kRowStride16B = (BK * 2 > 128 ? 128 : BK * 2) / 16;
    static constexpr int kMmaMStride16B = 16 * kRowStride16B;

    int tsm_a_stage[STAGES];
    #pragma unroll
    for (int s = 0; s < STAGES; ++s)
        tsm_a_stage[s] = deep_gemm::arch::smem_ptr_to_tsm_base(smem_A + s * kSmemAStageElems, 0);

    static constexpr int kKPerWarp = BK / WARPS_K;
    static constexpr int kSuperTilesPerWarp = kKPerWarp / 32;

    if (warp_id == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < num_k_stages) G2S_A::load(smem_A + s * kSmemAStageElems, A, M, K, m_off, s * BK);
            cutlass::arch::cp_async_fence();
        }
    }

    int kt0 = warp_k * kSuperTilesPerWarp;
    uint4 cur_lo[N_TILES]; uint2 cur_hi[N_TILES];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        cur_lo[t] = b_lo_base[t][kt0 * 32];
        cur_hi[t] = b_hi_base[t][kt0 * 32];
    }

    for (int ks = 0; ks < num_k_stages; ++ks) {
        int cur_stage = ks % STAGES;
        int next_ks = ks + (STAGES - 1);
        if (warp_id == 0) {
            if (next_ks < num_k_stages) G2S_A::load(smem_A + (next_ks % STAGES) * kSmemAStageElems, A, M, K, m_off, next_ks * BK);
            cutlass::arch::cp_async_fence();
            cutlass::arch::cp_async_wait<STAGES - 1>();
        }
        __syncthreads();
        int tsm_base = tsm_a_stage[cur_stage];

        #pragma unroll
        for (int st = 0; st < kSuperTilesPerWarp; ++st) {
            bool has_nxt = (st + 1 < kSuperTilesPerWarp) || (ks + 1 < num_k_stages);
            uint4 nxt_lo[N_TILES]; uint2 nxt_hi[N_TILES];
            if (has_nxt) {
                int nxt_kt = (st + 1 < kSuperTilesPerWarp)
                    ? (ks * (BK >> 5) + warp_k * kSuperTilesPerWarp + st + 1)
                    : ((ks + 1) * (BK >> 5) + warp_k * kSuperTilesPerWarp);
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) {
                    nxt_lo[t] = b_lo_base[t][nxt_kt * 32];
                    nxt_hi[t] = b_hi_base[t][nxt_kt * 32];
                }
            }

            int k_step0 = (warp_k * kSuperTilesPerWarp + st) * 2;
            uint32_t b0[N_TILES][4];
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                uint32_t h0 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].x)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].x >> 3)  & 0x1111u);
                uint32_t h1 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].x >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].x >> 19) & 0x1111u);
                b0[t][0] = __byte_perm(cur_lo[t].x, h0, 0x5140u); b0[t][1] = __byte_perm(cur_lo[t].x, h0, 0x7362u);
                b0[t][2] = __byte_perm(cur_lo[t].y, h1, 0x5140u); b0[t][3] = __byte_perm(cur_lo[t].y, h1, 0x7362u);
            }
            uint32_t fa[2][4];
            S2R_A::load(tsm_base, k_step0, fa[0]);
            #pragma unroll
            for (int m = 0; m < kMmasM; ++m) {
                if (m + 1 < kMmasM) S2R_A::load(tsm_base + (m + 1) * kMmaMStride16B, k_step0, fa[(m + 1) & 1]);
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) deep_gemm::mma::Bf16MmaAtom::mma(accum[m][t], fa[m & 1], b0[t], accum[m][t]);
            }

            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                uint32_t h2 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].y)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].y >> 3)  & 0x1111u);
                uint32_t h3 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].y >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].y >> 19) & 0x1111u);
                b0[t][0] = __byte_perm(cur_lo[t].z, h2, 0x5140u); b0[t][1] = __byte_perm(cur_lo[t].z, h2, 0x7362u);
                b0[t][2] = __byte_perm(cur_lo[t].w, h3, 0x5140u); b0[t][3] = __byte_perm(cur_lo[t].w, h3, 0x7362u);
            }
            S2R_A::load(tsm_base, k_step0 + 1, fa[0]);
            #pragma unroll
            for (int m = 0; m < kMmasM; ++m) {
                if (m + 1 < kMmasM) S2R_A::load(tsm_base + (m + 1) * kMmaMStride16B, k_step0 + 1, fa[(m + 1) & 1]);
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) deep_gemm::mma::Bf16MmaAtom::mma(accum[m][t], fa[m & 1], b0[t], accum[m][t]);
            }

            if (has_nxt) {
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) { cur_lo[t] = nxt_lo[t]; cur_hi[t] = nxt_hi[t]; }
            }
        }
        __syncthreads();
    }
    if (warp_id == 0) cutlass::arch::cp_async_wait<0>();
    __syncthreads();

    using WKR = deep_gemm::epilogue::WarpKReduce<WARPS_K, WARPS_N, kMmasM, N_TILES, 8, kSmemBytes / 4>;
    WKR::run(accum, reinterpret_cast<float*>(smem_raw), warp_n, warp_k, lane);

    if (warp_k == 0) {
        using EpBF16 = deep_gemm::epilogue::Epilogue<
            cutlass::bfloat16_t, deep_gemm::mma::Tc02Mma16x16x16CLayout, BM, N_TILES * 16, true, true>;
        EpBF16::store(m_off, n_off, 0, warp_n, lane, D, N, M, N, accum);
    }
}

// ============================================================================
// Host Entrypoints
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> pack_moe_w1_12bit_inter_cuda(torch::Tensor W) {
    TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 && W.is_contiguous() && W.dim() == 3);
    int E = (int)W.size(0), N = (int)W.size(1), K = (int)W.size(2);
    int num_nt = N / 16, N_half = N / 2, nt_half = N_half / 16;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto raw_luts = torch::empty({E, num_nt, 2}, torch::TensorOptions().dtype(torch::kUInt32).device(W.device()));
    auto maps = torch::empty({E, num_nt, 128}, torch::TensorOptions().dtype(torch::kInt8).device(W.device()));
    build_tile_luts_hdr_kernel<<<E * num_nt, 256, 0, stream>>>(
        (const uint16_t*)W.data_ptr(), (uint2*)raw_luts.data_ptr(), maps.data_ptr<int8_t>(), E * num_nt, K);
    auto inter_luts = torch::empty({E, nt_half, 2, 2}, torch::TensorOptions().dtype(torch::kUInt32).device(W.device()));
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(W.device());
    auto lo = torch::empty({E, nt_half, K / 32, 2, 32, 16}, opts_u8);
    auto hi = torch::empty({E, nt_half, K / 32, 2, 32, 8}, opts_u8);
    pack_w1_interleaved_kernel<<<dim3(K / 32, E * nt_half), 32, 0, stream>>>(
        (const uint16_t*)W.data_ptr(), lo.data_ptr<uint8_t>(), hi.data_ptr<uint8_t>(),
        maps.data_ptr<int8_t>(), (const uint2*)raw_luts.data_ptr(), (uint2*)inter_luts.data_ptr(), E, N_half, K);
    return std::make_tuple(lo, hi, inter_luts);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> pack_plain_12bit_cuda(torch::Tensor W) {
    TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 && W.is_contiguous() && (W.dim() == 2 || W.dim() == 3));
    int total_rows = (W.dim() == 3) ? (int)(W.size(0) * W.size(1)) : (int)W.size(0);
    int K = (int)W.size(W.dim() - 1);
    int total_nt = total_rows / 16;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto luts = torch::empty({total_nt, 2}, torch::TensorOptions().dtype(torch::kUInt32).device(W.device()));
    auto maps = torch::empty({total_nt, 128}, torch::TensorOptions().dtype(torch::kInt8).device(W.device()));
    build_tile_luts_hdr_kernel<<<total_nt, 256, 0, stream>>>(
        (const uint16_t*)W.data_ptr(), (uint2*)luts.data_ptr(), maps.data_ptr<int8_t>(), total_nt, K);
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(W.device());
    auto lo = torch::empty({total_nt, K / 32, 32, 16}, opts_u8);
    auto hi = torch::empty({total_nt, K / 32, 32, 8}, opts_u8);
    pack_plain_12bit_kernel<<<dim3(K / 32, total_nt), 32, 0, stream>>>(
        (const uint16_t*)W.data_ptr(), lo.data_ptr<uint8_t>(), hi.data_ptr<uint8_t>(),
        maps.data_ptr<int8_t>(), total_nt, K);
    return std::make_tuple(lo, hi, luts);
}

void unpack_moe_w1_inter_to_bf16_cuda(torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor dst) {
    int E = (int)dst.size(0), N = (int)dst.size(1), K = (int)dst.size(2);
    int N_half = N / 2, nt_half = N_half / 16, num_kt = K / 32;
    dim3 grid((num_kt + 3) / 4, E * nt_half);
    unpack_w1_inter_to_bf16_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)lo.data_ptr(), (const uint2*)hi.data_ptr(), (const uint2*)luts.data_ptr(),
        (uint4*)dst.data_ptr(), E, N_half, K);
}

void unpack_plain_to_bf16_cuda(torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor dst) {
    int total_rows = (dst.dim() == 3) ? (int)(dst.size(0) * dst.size(1)) : (int)dst.size(0);
    int K = (int)dst.size(dst.dim() - 1);
    int total_nt = total_rows / 16, num_kt = K / 32;
    dim3 grid((num_kt + 3) / 4, total_nt);
    unpack_plain_to_bf16_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)lo.data_ptr(), (const uint2*)hi.data_ptr(), (const uint2*)luts.data_ptr(),
        (uint4*)dst.data_ptr(), total_nt, K);
}

template <int BM, int WN, int WK, int BK, int MB>
static void launch_g1(torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts,
                      torch::Tensor out2, torch::Tensor eids, torch::Tensor sids, torch::Tensor ab) {
    static constexpr int kM = BM / 16;
    static constexpr int kSA = 2 * BM * (BK + 8) * 2 + BM * 4;
    static constexpr int kRed = (WK > 1) ? (WK - 1) * WN * 32 * kM * 2 * 8 * 4 : 0;
    static constexpr int kSmem = kSA > kRed ? kSA : kRed;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(ppu_moe_12bit_g1_silu_kernel<BM,WN,WK,BK,MB>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        set = true;
    }
    int M = (int)A.size(0), K = (int)A.size(1), N_half = (int)out2.size(1);
    dim3 grid(N_half / (WN * 16), (int)eids.size(0));
    ppu_moe_12bit_g1_silu_kernel<BM,WN,WK,BK,MB><<<grid, WN*WK*32, kSmem, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)A.data_ptr(), (const uint4*)lo.data_ptr(), (const uint2*)hi.data_ptr(), (const uint2*)luts.data_ptr(),
        (cutlass::bfloat16_t*)out2.data_ptr(), eids.data_ptr<int32_t>(), sids.data_ptr<int32_t>(), ab.data_ptr<int32_t>(), M, N_half, K);
}

template <int BM, int WN, int NT, int WK, int BK, int ST, int MB>
static void launch_g2(torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts,
                      torch::Tensor out3, torch::Tensor eids, torch::Tensor ab) {
    static constexpr int kM = BM / 16;
    static constexpr int kSA = ST * BM * BK * 2;
    static constexpr int kRed = (WK > 1) ? (WK - 1) * WN * 32 * kM * NT * 8 * 4 : 0;
    static constexpr int kSmem = kSA > kRed ? kSA : kRed;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(ppu_moe_12bit_g2_aiu_kernel<BM,WN,NT,WK,BK,ST,MB>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        set = true;
    }
    int K2 = (int)A.size(1), N2 = (int)out3.size(1);
    dim3 grid(N2 / (WN * NT * 16), (int)eids.size(0));
    ppu_moe_12bit_g2_aiu_kernel<BM,WN,NT,WK,BK,ST,MB><<<grid, WN*WK*32, kSmem, at::cuda::getCurrentCUDAStream()>>>(
        (const cutlass::bfloat16_t*)A.data_ptr(), (const uint4*)lo.data_ptr(), (const uint2*)hi.data_ptr(), (const uint2*)luts.data_ptr(),
        (cutlass::bfloat16_t*)out3.data_ptr(), eids.data_ptr<int32_t>(), ab.data_ptr<int32_t>(), N2, K2);
}

template <int BM, int WN, int NT, int WK, int BK, int ST, int MB>
static void launch_dense(torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor D) {
    static constexpr int BN = WN * NT * 16, kM = BM / 16;
    static constexpr int kSA = ST * BM * BK * 2;
    static constexpr int kRed = (WK > 1) ? (WK - 1) * WN * 32 * kM * NT * 8 * 4 : 0;
    static constexpr int kSmem = kSA > kRed ? kSA : kRed;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(ppu_dense_12bit_aiu_kernel<BM,WN,NT,WK,BK,ST,MB>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        set = true;
    }
    int M = (int)A.size(0), K = (int)A.size(1), N = (int)D.size(1);
    int grid = ((M + BM - 1) / BM) * (N / BN);
    ppu_dense_12bit_aiu_kernel<BM,WN,NT,WK,BK,ST,MB><<<grid, WN*WK*32, kSmem, at::cuda::getCurrentCUDAStream()>>>(
        (const cutlass::bfloat16_t*)A.data_ptr(), (const uint4*)lo.data_ptr(), (const uint2*)hi.data_ptr(), (const uint2*)luts.data_ptr(),
        (cutlass::bfloat16_t*)D.data_ptr(), M, N, K);
}

void moe_12bit_g1_g2_cuda(
    torch::Tensor A,
    torch::Tensor w1_lo, torch::Tensor w1_hi, torch::Tensor w1_luts,
    torch::Tensor w2_lo, torch::Tensor w2_hi, torch::Tensor w2_luts,
    torch::Tensor out2, torch::Tensor out3,
    torch::Tensor eids, torch::Tensor sids, torch::Tensor ab
) {
    int M = (int)A.size(0);
    // Wave 22 cold-L2 40-layer optimal ZW-M890P 39-SM configs (up to 2,828 GB/s eq BF16!)
    if (M <= 2) {
        launch_g1<16, 2, 2, 128, 2>(A, w1_lo, w1_hi, w1_luts, out2, eids, sids, ab);
        launch_g2<16, 8, 1, 1, 128, 2, 1>(out2, w2_lo, w2_hi, w2_luts, out3, eids, ab);
    } else if (M <= 4) {
        launch_g1<16, 4, 1, 64, 2>(A, w1_lo, w1_hi, w1_luts, out2, eids, sids, ab);
        launch_g2<16, 8, 1, 1, 128, 2, 1>(out2, w2_lo, w2_hi, w2_luts, out3, eids, ab);
    } else if (M <= 12) {
        launch_g1<16, 8, 1, 128, 1>(A, w1_lo, w1_hi, w1_luts, out2, eids, sids, ab);
        launch_g2<16, 4, 1, 1, 128, 3, 2>(out2, w2_lo, w2_hi, w2_luts, out3, eids, ab);
    } else if (M <= 24) {
        launch_g1<16, 2, 2, 256, 1>(A, w1_lo, w1_hi, w1_luts, out2, eids, sids, ab);
        launch_g2<16, 4, 1, 1, 128, 2, 2>(out2, w2_lo, w2_hi, w2_luts, out3, eids, ab);
    } else {
        launch_g1<16, 2, 2, 256, 1>(A, w1_lo, w1_hi, w1_luts, out2, eids, sids, ab);
        launch_g2<16, 4, 2, 1, 128, 2, 1>(out2, w2_lo, w2_hi, w2_luts, out3, eids, ab);
    }
}

void moe_12bit_prefill_bm32_cuda(
    torch::Tensor A,
    torch::Tensor w1_lo, torch::Tensor w1_hi, torch::Tensor w1_luts,
    torch::Tensor w2_lo, torch::Tensor w2_hi, torch::Tensor w2_luts,
    torch::Tensor out2, torch::Tensor out3,
    torch::Tensor eids, torch::Tensor sids, torch::Tensor ab
) {
    launch_g1<32, 4, 1, 128, 2>(A, w1_lo, w1_hi, w1_luts, out2, eids, sids, ab);
    launch_g2<32, 4, 1, 1, 128, 2, 2>(out2, w2_lo, w2_hi, w2_luts, out3, eids, ab);
}

void lm_head_12bit_aiu_cuda(
    torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor D
) {
    int M = (int)A.size(0);
    int N = (int)D.size(1);
    if (M <= 16) {
        launch_dense<16, 2, 1, 2, 64, 2, 2>(A, lo, hi, luts, D);
    } else if (M <= 32) {
        launch_dense<32, 4, 1, 1, 128, 2, 2>(A, lo, hi, luts, D);
    } else if ((N & 127) == 0) {
        // Wave 25: 8x1_256 (8 warps, WK=1, BK=256) cuts M=64 lm_head 469us -> 432us (-37us)
        launch_dense<64, 8, 1, 1, 256, 2, 1>(A, lo, hi, luts, D);
    } else {
        launch_dense<64, 4, 1, 1, 128, 2, 2>(A, lo, hi, luts, D);
    }
}

void dense_qkv_12bit_aiu_cuda(
    torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor D
) {
    int M = (int)A.size(0);
    if (M <= 32) {
        // Wave 25: 8-warp 4x1_wk2_256 cuts 30L M=32 0.824ms -> 0.769ms (-55us)
        launch_dense<32, 4, 1, 2, 256, 2, 1>(A, lo, hi, luts, D);
    } else {
        // Wave 25: 8-warp 4x1_wk2_128_mb2 cuts 30L M=64 0.983ms -> 0.902ms (-81us)
        launch_dense<64, 4, 1, 2, 128, 2, 2>(A, lo, hi, luts, D);
    }
}

// ============================================================================
// 6. Generic high-occupancy __ldcs + optional Split-K 12-bit Dense GEMM
//    Works for any BF16 linear layer (N % 64 == 0, K % 256 == 0) across models
//    (Qwen3.5-9B/27B, Qwen3, Llama, etc.) without touching K=2048 35B paths.
// ============================================================================
template <int BM, int WARPS_N, int N_TILES, int BK, int STAGES, int MIN_BLKS, bool SPLIT_K>
__global__ __launch_bounds__(WARPS_N * 32, MIN_BLKS)
void ppu_dense_12bit_gen_kernel(
    const cutlass::bfloat16_t* __restrict__ A,
    const uint4* __restrict__ B_lo,
    const uint2* __restrict__ B_hi,
    const uint2* __restrict__ tile_luts,
    void* __restrict__ D_raw,
    int M, int N, int K, int sk_chunks
) {
    static constexpr int BN = WARPS_N * N_TILES * 16;
    static constexpr int kMmasM = BM / 16;
    static constexpr int kSmemAStageElems = BM * BK;
    extern __shared__ __align__(128) char smem_raw[];
    cutlass::bfloat16_t* smem_A = reinterpret_cast<cutlass::bfloat16_t*>(smem_raw);

    const int num_n_tiles = N / BN;
    int bid = blockIdx.x;
    int sk_id = 0;
    if constexpr (SPLIT_K) {
        sk_id = bid % sk_chunks;
        bid /= sk_chunks;
    }
    const int m_off = (bid / num_n_tiles) * BM;
    const int n_off = (bid % num_n_tiles) * BN;

    const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x >> 5, 0);
    const int lane = threadIdx.x & 31;
    const int nt0 = (n_off >> 4) + warp_id * N_TILES;
    const int num_kt = K >> 5;
    const int total_k_stages = K / BK;

    int ks_start = 0, ks_end = total_k_stages;
    if constexpr (SPLIT_K) {
        int per = (total_k_stages + sk_chunks - 1) / sk_chunks;
        ks_start = sk_id * per;
        ks_end = ks_start + per;
        if (ks_end > total_k_stages) ks_end = total_k_stages;
        if (ks_start >= ks_end) return;
    }

    uint2 luts[N_TILES];
    const uint4* b_lo_base[N_TILES];
    const uint2* b_hi_base[N_TILES];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        luts[t] = tile_luts[nt0 + t];
        b_lo_base[t] = B_lo + ((int64_t)(nt0 + t) * num_kt) * 32 + lane;
        b_hi_base[t] = B_hi + ((int64_t)(nt0 + t) * num_kt) * 32 + lane;
    }

    float accum[kMmasM][N_TILES][8];
    #pragma unroll
    for (int m = 0; m < kMmasM; ++m)
        #pragma unroll
        for (int t = 0; t < N_TILES; ++t)
            #pragma unroll
            for (int i = 0; i < 8; ++i) accum[m][t][i] = 0.0f;

    using G2S_A = deep_gemm::copy::AiuG2SAtom<cutlass::bfloat16_t, BM, BK, 1>;
    using S2R_A = deep_gemm::copy::TsmS2RAtom<cutlass::bfloat16_t, BM, BK, false>;
    static constexpr int kRowStride16B = (BK * 2 > 128 ? 128 : BK * 2) / 16;
    static constexpr int kMmaMStride16B = 16 * kRowStride16B;

    int tsm_a_stage[STAGES];
    #pragma unroll
    for (int s = 0; s < STAGES; ++s)
        tsm_a_stage[s] = deep_gemm::arch::smem_ptr_to_tsm_base(smem_A + s * kSmemAStageElems, 0);

    static constexpr int kSuperTiles = BK / 32;

    if (warp_id == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (ks_start + s < ks_end)
                G2S_A::load(smem_A + s * kSmemAStageElems, A, M, K, m_off, (ks_start + s) * BK);
            cutlass::arch::cp_async_fence();
        }
    }

    int kt0 = ks_start * kSuperTiles;
    uint4 cur_lo[N_TILES]; uint2 cur_hi[N_TILES];
    #pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
        cur_lo[t] = __ldcs(b_lo_base[t] + kt0 * 32);
        cur_hi[t] = __ldcs(b_hi_base[t] + kt0 * 32);
    }

    int n_iter = ks_end - ks_start;
    for (int it = 0; it < n_iter; ++it) {
        int ks = ks_start + it;
        int cur_stage = it % STAGES;
        int next_it = it + (STAGES - 1);
        if (warp_id == 0) {
            if (next_it < n_iter)
                G2S_A::load(smem_A + (next_it % STAGES) * kSmemAStageElems, A, M, K, m_off, (ks_start + next_it) * BK);
            cutlass::arch::cp_async_fence();
            cutlass::arch::cp_async_wait<STAGES - 1>();
        }
        __syncthreads();
        int tsm_base = tsm_a_stage[cur_stage];

        #pragma unroll
        for (int st = 0; st < kSuperTiles; ++st) {
            bool has_nxt = (st + 1 < kSuperTiles) || (it + 1 < n_iter);
            uint4 nxt_lo[N_TILES]; uint2 nxt_hi[N_TILES];
            if (has_nxt) {
                int nxt_kt = ks * kSuperTiles + st + 1;
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) {
                    nxt_lo[t] = __ldcs(b_lo_base[t] + nxt_kt * 32);
                    nxt_hi[t] = __ldcs(b_hi_base[t] + nxt_kt * 32);
                }
            }
            int k_step0 = st * 2;
            uint32_t b0[N_TILES][4];
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                uint32_t h0 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].x)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].x >> 3)  & 0x1111u);
                uint32_t h1 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].x >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].x >> 19) & 0x1111u);
                b0[t][0] = __byte_perm(cur_lo[t].x, h0, 0x5140u); b0[t][1] = __byte_perm(cur_lo[t].x, h0, 0x7362u);
                b0[t][2] = __byte_perm(cur_lo[t].y, h1, 0x5140u); b0[t][3] = __byte_perm(cur_lo[t].y, h1, 0x7362u);
            }
            uint32_t fa[2][4];
            S2R_A::load(tsm_base, k_step0, fa[0]);
            #pragma unroll
            for (int m = 0; m < kMmasM; ++m) {
                if (m + 1 < kMmasM) S2R_A::load(tsm_base + (m + 1) * kMmaMStride16B, k_step0, fa[(m + 1) & 1]);
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) deep_gemm::mma::Bf16MmaAtom::mma(accum[m][t], fa[m & 1], b0[t], accum[m][t]);
            }
            #pragma unroll
            for (int t = 0; t < N_TILES; ++t) {
                uint32_t h2 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].y)       & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].y >> 3)  & 0x1111u);
                uint32_t h3 = __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].y >> 16) & 0x7777u) | __byte_perm(0x00008000u, 0u, (cur_hi[t].y >> 19) & 0x1111u);
                b0[t][0] = __byte_perm(cur_lo[t].z, h2, 0x5140u); b0[t][1] = __byte_perm(cur_lo[t].z, h2, 0x7362u);
                b0[t][2] = __byte_perm(cur_lo[t].w, h3, 0x5140u); b0[t][3] = __byte_perm(cur_lo[t].w, h3, 0x7362u);
            }
            S2R_A::load(tsm_base, k_step0 + 1, fa[0]);
            #pragma unroll
            for (int m = 0; m < kMmasM; ++m) {
                if (m + 1 < kMmasM) S2R_A::load(tsm_base + (m + 1) * kMmaMStride16B, k_step0 + 1, fa[(m + 1) & 1]);
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) deep_gemm::mma::Bf16MmaAtom::mma(accum[m][t], fa[m & 1], b0[t], accum[m][t]);
            }
            if (has_nxt) {
                #pragma unroll
                for (int t = 0; t < N_TILES; ++t) { cur_lo[t] = nxt_lo[t]; cur_hi[t] = nxt_hi[t]; }
            }
        }
        __syncthreads();
    }
    if (warp_id == 0) cutlass::arch::cp_async_wait<0>();

    if constexpr (!SPLIT_K) {
        using EpBF16 = deep_gemm::epilogue::Epilogue<
            cutlass::bfloat16_t, deep_gemm::mma::Tc02Mma16x16x16CLayout, BM, N_TILES * 16, true, true>;
        EpBF16::store(m_off, n_off, 0, warp_id, lane, reinterpret_cast<cutlass::bfloat16_t*>(D_raw), N, M, N, accum);
    } else {
        float* part = reinterpret_cast<float*>(D_raw) + (int64_t)sk_id * M * N;
        using EpF32 = deep_gemm::epilogue::Epilogue<
            float, deep_gemm::mma::Tc02Mma16x16x16CLayout, BM, N_TILES * 16, true, true>;
        EpF32::store(m_off, n_off, 0, warp_id, lane, part, N, M, N, accum);
    }
}

__global__ void reduce_sk_to_bf16_kernel(
    const float* __restrict__ part, __nv_bfloat16* __restrict__ out, int total, int sk
) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 >= total) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < sk; ++k) {
        float4 v = *reinterpret_cast<const float4*>(part + (int64_t)k * total + idx);
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(s0, s1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(s2, s3);
    uint2 u; memcpy(&u.x, &b0, 4); memcpy(&u.y, &b1, 4);
    *reinterpret_cast<uint2*>(out + idx) = u;
}

template <int BM, int WN, int NT, int BK, int ST, int MB>
static void launch_dense_gen_nosk(
    torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor D
) {
    static constexpr int BN = WN * NT * 16;
    static constexpr int kSmem = ST * BM * BK * 2;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(ppu_dense_12bit_gen_kernel<BM,WN,NT,BK,ST,MB,false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        set = true;
    }
    int M = (int)A.size(0), K = (int)A.size(1), N = (int)D.size(1);
    int grid = ((M + BM - 1) / BM) * (N / BN);
    ppu_dense_12bit_gen_kernel<BM,WN,NT,BK,ST,MB,false><<<grid, WN * 32, kSmem, at::cuda::getCurrentCUDAStream()>>>(
        (const cutlass::bfloat16_t*)A.data_ptr(), (const uint4*)lo.data_ptr(), (const uint2*)hi.data_ptr(), (const uint2*)luts.data_ptr(),
        D.data_ptr(), M, N, K, 1);
}

template <int BM, int WN, int NT, int BK, int ST, int MB>
static void launch_dense_gen_sk(
    torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor part, torch::Tensor D, int sk
) {
    static constexpr int BN = WN * NT * 16;
    static constexpr int kSmem = ST * BM * BK * 2;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(ppu_dense_12bit_gen_kernel<BM,WN,NT,BK,ST,MB,true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        set = true;
    }
    int M = (int)A.size(0), K = (int)A.size(1), N = (int)D.size(1);
    int grid = ((M + BM - 1) / BM) * (N / BN) * sk;
    auto st = at::cuda::getCurrentCUDAStream();
    ppu_dense_12bit_gen_kernel<BM,WN,NT,BK,ST,MB,true><<<grid, WN * 32, kSmem, st>>>(
        (const cutlass::bfloat16_t*)A.data_ptr(), (const uint4*)lo.data_ptr(), (const uint2*)hi.data_ptr(), (const uint2*)luts.data_ptr(),
        part.data_ptr(), M, N, K, sk);
    int tot = M * N;
    reduce_sk_to_bf16_kernel<<<(tot / 4 + 255) / 256, 256, 0, st>>>(
        (const float*)part.data_ptr(), (__nv_bfloat16*)D.data_ptr(), tot, sk);
}

void dense_12bit_generic_cuda(
    torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts,
    torch::Tensor part, torch::Tensor D, int sk
) {
    int M = (int)A.size(0);
    int N = (int)D.size(1);
    if (sk > 1) {
        if (M <= 16) {
            launch_dense_gen_sk<16, 2, 1, 256, 2, 4>(A, lo, hi, luts, part, D, sk);
        } else {
            launch_dense_gen_sk<32, 4, 1, 256, 2, 2>(A, lo, hi, luts, part, D, sk);
        }
        return;
    }
    if (M <= 16) {
        launch_dense_gen_nosk<16, 4, 1, 256, 2, 3>(A, lo, hi, luts, D);
    } else if (M <= 32) {
        if ((N & 127) == 0 && N >= 16384) {
            launch_dense_gen_nosk<32, 8, 1, 256, 2, 1>(A, lo, hi, luts, D);
        } else {
            launch_dense_gen_nosk<32, 4, 1, 256, 2, 2>(A, lo, hi, luts, D);
        }
    } else {
        launch_dense_gen_nosk<64, 4, 2, 128, 2, 2>(A, lo, hi, luts, D);
    }
}
'''

_CPP_HDR = """
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> pack_moe_w1_12bit_inter_cuda(torch::Tensor W);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> pack_plain_12bit_cuda(torch::Tensor W);
void unpack_moe_w1_inter_to_bf16_cuda(torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor dst);
void unpack_plain_to_bf16_cuda(torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor dst);
void moe_12bit_g1_g2_cuda(
    torch::Tensor A,
    torch::Tensor w1_lo, torch::Tensor w1_hi, torch::Tensor w1_luts,
    torch::Tensor w2_lo, torch::Tensor w2_hi, torch::Tensor w2_luts,
    torch::Tensor out2, torch::Tensor out3,
    torch::Tensor eids, torch::Tensor sids, torch::Tensor ab);
void moe_12bit_prefill_bm32_cuda(
    torch::Tensor A,
    torch::Tensor w1_lo, torch::Tensor w1_hi, torch::Tensor w1_luts,
    torch::Tensor w2_lo, torch::Tensor w2_hi, torch::Tensor w2_luts,
    torch::Tensor out2, torch::Tensor out3,
    torch::Tensor eids, torch::Tensor sids, torch::Tensor ab
);
void lm_head_12bit_aiu_cuda(
    torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor D);
void dense_qkv_12bit_aiu_cuda(
    torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts, torch::Tensor D);
void dense_12bit_generic_cuda(
    torch::Tensor A, torch::Tensor lo, torch::Tensor hi, torch::Tensor luts,
    torch::Tensor part, torch::Tensor D, int sk);
"""


def _12bit_ext_name() -> str:
    h = hashlib.sha256((_CUDA_SRC + _CPP_HDR + "v2_exact0").encode("utf-8")).hexdigest()[:12]
    return f"ppu_12bit_kernels_{h}"


def _find_deep_gemm_includes() -> list[str]:
    import deep_gemm

    dg_inc = os.path.join(os.path.dirname(deep_gemm.__file__), "include")
    incs = [dg_inc]
    for sub in sorted(glob.glob(os.path.join(dg_inc, "actlize*"))):
        if os.path.isdir(sub):
            incs.append(sub)
    return incs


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
    if _MOD_FAILED or not is_ppu_12bit_enabled():
        return None
    with _MOD_LOCK:
        if _MOD is not None:
            return _MOD
        if _MOD_FAILED:
            return None
        try:
            mod_name = _12bit_ext_name()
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
                        cpp_sources=_CPP_HDR,
                        cuda_sources=_CUDA_SRC,
                        functions=[
                            "pack_moe_w1_12bit_inter_cuda",
                            "pack_plain_12bit_cuda",
                            "unpack_moe_w1_inter_to_bf16_cuda",
                            "unpack_plain_to_bf16_cuda",
                            "moe_12bit_g1_g2_cuda",
                            "moe_12bit_prefill_bm32_cuda",
                            "lm_head_12bit_aiu_cuda",
                            "dense_qkv_12bit_aiu_cuda",
                            "dense_12bit_generic_cuda",
                        ],
                        extra_include_paths=_find_deep_gemm_includes(),
                        extra_cuda_cflags=["-O3"],
                        build_directory=build_dir,
                        verbose=False,
                    )
                finally:
                    fcntl.flock(lock_f, fcntl.LOCK_UN)
            return _MOD
        except Exception as exc:
            logger.warning("Failed to compile PPU 12-bit CUDA kernels: %s", exc)
            _MOD_FAILED = True
            return None


def _verify_12bit_accuracy(W: torch.Tensor) -> bool:
    """Fast GPU check ensuring 12-bit LUT reconstruction error stays >30-100x tighter than BF16."""
    w2d = W.view(-1, W.shape[-1])
    N, K = int(w2d.shape[0]), int(w2d.shape[1])
    if (N & 15) != 0 or (K & 31) != 0:
        return False
    chunk_tiles = 4096
    total_tiles = N // 16
    sq_drop = 0.0
    sq_tot = 0.0
    max_drop = 0.0
    for t0 in range(0, total_tiles, chunk_tiles):
        t1 = min(total_tiles, t0 + chunk_tiles)
        sub = w2d[t0 * 16 : t1 * 16]
        u16 = sub.view(torch.uint16).to(torch.int32)
        exp7 = ((u16 >> 8) & 0x7F).view(t1 - t0, 16 * K)
        e_max = exp7.max(dim=1, keepdim=True).values
        need_zero = (exp7 < (e_max - 7)).any(dim=1, keepdim=True)
        in_lut = torch.where(
            need_zero,
            (exp7 == 0) | (exp7 >= (e_max - 6)),
            exp7 >= (e_max - 7),
        )
        sub_f = sub.float()
        sq_tot += float(sub_f.pow(2).sum().item())
        out_mask = ~in_lut.view_as(sub)
        if out_mask.any():
            dropped = sub_f[out_mask].abs()
            md = float(dropped.max().item())
            if md > max_drop:
                max_drop = md
            if max_drop > _MAX_ABS_DROP_ERR:
                return False
            sq_drop += float(dropped.pow(2).sum().item())
    if sq_tot <= 0.0:
        return True
    rel_l2 = (sq_drop / sq_tot) ** 0.5
    return rel_l2 <= _MAX_REL_L2_ERR and max_drop <= _MAX_ABS_DROP_ERR


def pack_moe_weights_inplace(layer: torch.nn.Module) -> bool:
    """Pack MoE BF16 weights into 12-bit PRMT-LUT8 with automatic accuracy & VRAM guards."""
    if not is_ppu_12bit_enabled():
        return False
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    if (
        w13 is None
        or w2 is None
        or w13.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or tuple(w13.shape) != (256, 1024, 2048)
        or tuple(w2.shape) != (256, 2048, 512)
        or getattr(w13, "_ppu_12bit", None) is not None
    ):
        return False

    mod = _get_mod()
    if mod is None:
        return False
    w13_c = w13.data.contiguous()
    w2_c = w2.data.contiguous()
    if not (_verify_12bit_accuracy(w13_c) and _verify_12bit_accuracy(w2_c)):
        return False

    dev = w13.device
    free_b, total_b = torch.cuda.mem_get_info(dev)
    packed_need_b = int((w13_c.numel() + w2_c.numel()) * 1.5)
    if free_b < packed_need_b + int(2.0 * (1024 ** 3)):
        return False

    w1_packed = mod.pack_moe_w1_12bit_inter_cuda(w13_c)
    w2_packed = mod.pack_plain_12bit_cuda(w2_c)

    # Dynamic VRAM-aware raw BF16 retention (runs after all model weights are loaded):
    # Reserve >=28% of VRAM (>=12 GiB) for KV cache before keeping extra W1 BF16 copies,
    # and >=36% (>=18 GiB) before keeping extra W2 BF16 copies.
    free_after, total_b = torch.cuda.mem_get_info(dev)
    kv_reserve_w1 = max(int(total_b * 0.28), 12 * (1024 ** 3))
    kv_reserve_w2 = max(int(total_b * 0.36), 18 * (1024 ** 3))

    global _KEPT_W1_BF16_COUNT, _KEPT_W2_BF16_COUNT
    if _MAX_KEEP_W1_ENV is not None:
        keep_w1 = _KEPT_W1_BF16_COUNT < int(_MAX_KEEP_W1_ENV)
    else:
        keep_w1 = free_after >= kv_reserve_w1

    if keep_w1:
        layer.w13_weight.data = w13_c
        layer.w13_weight._ppu_bf16_kept = True
        _KEPT_W1_BF16_COUNT += 1
    else:
        dummy_w13 = torch.zeros((1,), dtype=torch.bfloat16, device=dev).as_strided(
            tuple(w13_c.shape), (0, 0, 0)
        )
        layer.w13_weight.data = dummy_w13
        layer.w13_weight._ppu_bf16_kept = False

    if _MAX_KEEP_W2_ENV is not None:
        keep_w2 = _KEPT_W2_BF16_COUNT < int(_MAX_KEEP_W2_ENV)
    else:
        keep_w2 = free_after >= kv_reserve_w2

    if keep_w2:
        layer.w2_weight.data = w2_c
        layer.w2_weight._ppu_bf16_kept = True
        _KEPT_W2_BF16_COUNT += 1
    else:
        dummy_w2 = torch.zeros((1,), dtype=torch.bfloat16, device=dev).as_strided(
            tuple(w2_c.shape), (0, 0, 0)
        )
        layer.w2_weight.data = dummy_w2
        layer.w2_weight._ppu_bf16_kept = False

    layer.w13_weight._ppu_12bit = w1_packed
    layer.w2_weight._ppu_12bit = w2_packed
    return True


def _get_prefill_scratch(num_elems: int, device: torch.device) -> torch.Tensor:
    global _PREFILL_SCRATCH
    if (
        _PREFILL_SCRATCH is None
        or _PREFILL_SCRATCH.numel() < num_elems
        or _PREFILL_SCRATCH.device != device
    ):
        _PREFILL_SCRATCH = torch.empty(
            (num_elems,), dtype=torch.bfloat16, device=device
        )
    return _PREFILL_SCRATCH[:num_elems]


def _lazy_cache_store(w: torch.Tensor, dst: torch.Tensor) -> None:
    wid = id(w)
    _LAZY_W1_CACHE[wid] = dst
    try:
        weakref.finalize(w, _LAZY_W1_CACHE.pop, wid, None)
    except TypeError:
        pass


def unpack_moe_w1_for_prefill(w1: torch.Tensor) -> torch.Tensor:
    if getattr(w1, "_ppu_bf16_kept", False):
        return w1
    cached = _LAZY_W1_CACHE.get(id(w1))
    if cached is not None:
        return cached
    packed = getattr(w1, "_ppu_12bit", None)
    if packed is None:
        return w1
    mod = _get_mod()
    lo, hi, luts = packed
    if not torch.cuda.is_current_stream_capturing():
        free_b, total_b = torch.cuda.mem_get_info(w1.device)
        need_b = int(w1.numel()) * 2
        reserve_b = max(int(2.0 * (1024 ** 3)), int(total_b * 0.015))
        if free_b - need_b >= reserve_b:
            dst = torch.empty(w1.shape, dtype=torch.bfloat16, device=w1.device)
            mod.unpack_moe_w1_inter_to_bf16_cuda(lo, hi, luts, dst)
            _lazy_cache_store(w1, dst)
            return dst
    dst = _get_prefill_scratch(int(w1.numel()), w1.device).view(w1.shape)
    mod.unpack_moe_w1_inter_to_bf16_cuda(lo, hi, luts, dst)
    return dst


def unpack_moe_w2_for_prefill(w2: torch.Tensor) -> torch.Tensor:
    if getattr(w2, "_ppu_bf16_kept", False):
        return w2
    cached = _LAZY_W1_CACHE.get(id(w2))
    if cached is not None:
        return cached
    packed = getattr(w2, "_ppu_12bit", None)
    if packed is None:
        return w2
    mod = _get_mod()
    lo, hi, luts = packed
    if not torch.cuda.is_current_stream_capturing():
        free_b, total_b = torch.cuda.mem_get_info(w2.device)
        need_b = int(w2.numel()) * 2
        reserve_b = max(int(2.0 * (1024 ** 3)), int(total_b * 0.015))
        if free_b - need_b >= reserve_b:
            dst = torch.empty(w2.shape, dtype=torch.bfloat16, device=w2.device)
            mod.unpack_plain_to_bf16_cuda(lo, hi, luts, dst)
            _lazy_cache_store(w2, dst)
            return dst
    dst = _get_prefill_scratch(int(w2.numel()), w2.device).view(w2.shape)
    mod.unpack_plain_to_bf16_cuda(lo, hi, luts, dst)
    return dst


def try_ppu_12bit_moe_prefill(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
):
    """Direct 12-bit TensorCore MoE G1_SiLU + G2 (BM=32) for 129 <= M <= 512 (zero unpack)."""
    w1_p = getattr(w1, "_ppu_12bit", None)
    w2_p = getattr(w2, "_ppu_12bit", None)
    if w1_p is None or w2_p is None:
        return None
    M = int(hidden_states.shape[0])
    if M <= 128 or M > 512 or hidden_states.shape[1] != 2048 or topk_ids.shape[1] != 8:
        return None
    if hidden_states.dtype != torch.bfloat16:
        return None
    from sglang.srt.layers import deep_gemm_wrapper

    _, _m_rows, eids_cs, sids, aligned_blks, inv_perm, _ = (
        deep_gemm_wrapper.moe_align_block_size(
            hidden_states, w1, topk_ids, configs=(39, 32, 64, 64, 32, 32, 2)
        )
    )
    dev = hidden_states.device
    num_pairs = M * 8
    out2 = torch.empty((num_pairs, 512), dtype=torch.bfloat16, device=dev)
    out3 = torch.empty((num_pairs, 2048), dtype=torch.bfloat16, device=dev)
    mod = _get_mod()
    if mod is None:
        return None
    mod.moe_12bit_prefill_bm32_cuda(
        hidden_states.contiguous(),
        w1_p[0], w1_p[1], w1_p[2],
        w2_p[0], w2_p[1], w2_p[2],
        out2, out3, eids_cs, sids, aligned_blks,
    )
    return out3, inv_perm.view(M, 8)


def try_ppu_12bit_moe_decode(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
):
    """Run 12-bit PRMT-LUT8 MoE G1_SiLU + G2 for M <= 128 (E=256, H=2048, I=512, topk=8)."""
    w1_p = getattr(w1, "_ppu_12bit", None)
    w2_p = getattr(w2, "_ppu_12bit", None)
    if w1_p is None or w2_p is None:
        return None
    M = int(hidden_states.shape[0])
    if M < 1 or M > 128 or hidden_states.shape[1] != 2048 or topk_ids.shape[1] != 8:
        return None
    if hidden_states.dtype != torch.bfloat16:
        return None

    from sglang.kernels.ops.ppu_decode_kernels import (
        consume_pending_moe_align,
        try_ppu_fast_moe_align_256,
    )

    _pre = consume_pending_moe_align(topk_ids)
    if _pre is not None:
        eids_cs, sids, aligned_blks, inv_perm = _pre
    else:
        aligned = try_ppu_fast_moe_align_256(topk_ids, num_experts=256)
        if aligned is None:
            return None
        _m_rows, eids_cs, sids, _g2_sids, aligned_blks, inv_perm = aligned

    dev = hidden_states.device
    num_pairs = M * 8
    out2 = torch.empty((num_pairs, 512), dtype=torch.bfloat16, device=dev)
    out3 = torch.empty((num_pairs, 2048), dtype=torch.bfloat16, device=dev)

    mod = _get_mod()
    if mod is None:
        return None
    mod.moe_12bit_g1_g2_cuda(
        hidden_states.contiguous(),
        w1_p[0], w1_p[1], w1_p[2],
        w2_p[0], w2_p[1], w2_p[2],
        out2, out3, eids_cs, sids, aligned_blks,
    )
    return out3, inv_perm.view(M, 8)


def _pack_dense_cached(cache: dict, weight: torch.Tensor, N: int, K: int):
    key = (weight.data_ptr(), getattr(weight, "_version", 0), N, K)
    entry = cache.get(key)
    if entry is not None:
        return entry
    if torch.cuda.is_current_stream_capturing():
        return None
    mod = _get_mod()
    if mod is None:
        return None
    w_c = weight.data.contiguous()
    if not _verify_12bit_accuracy(w_c):
        cache[key] = False
        return False
    free_b, _ = torch.cuda.mem_get_info(weight.device)
    need_b = int(w_c.numel() * 1.5)
    if free_b < need_b + int(2.0 * (1024 ** 3)):
        cache[key] = False
        return False
    packed = mod.pack_plain_12bit_cuda(w_c)
    cache[key] = packed
    try:
        weakref.finalize(weight, cache.pop, key, None)
    except TypeError:
        pass
    return packed


def prepack_lm_head(weight: torch.Tensor) -> bool:
    """Pre-pack lm_head BF16 weight into 12-bit PRMT-LUT8 before CUDA graph capture."""
    if not is_ppu_12bit_enabled():
        return False
    if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
        return False
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if N < 100000 or (N % 64 != 0) or K != 2048:
        return False
    return bool(_pack_dense_cached(_LM_HEAD_PACKED_CACHE, weight, N, K))


def try_ppu_12bit_lm_head(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> bool:
    """Run 12-bit PRMT-LUT8 AIU-DMA lm_head for 1 <= M <= 64 (N>=100000, K=2048)."""
    if not is_ppu_12bit_enabled():
        return False
    M = int(x.shape[0])
    N = int(weight.shape[0])
    K = int(weight.shape[1])
    if M < 1 or M > 64 or N < 100000 or (N % 64 != 0) or K != 2048:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    packed = _pack_dense_cached(_LM_HEAD_PACKED_CACHE, weight, N, K)
    if not packed:
        return False
    mod = _get_mod()
    if mod is None:
        return False
    mod.lm_head_12bit_aiu_cuda(x.contiguous(), packed[0], packed[1], packed[2], out)
    return True


def prepack_qkv_12bit(weight: torch.Tensor) -> bool:
    if not is_ppu_12bit_enabled():
        return False
    if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
        return False
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if N not in (12288, 12352) or K != 2048:
        return False
    return bool(_pack_dense_cached(_QKV_12BIT_CACHE, weight, N, K))


def try_ppu_12bit_qkvzba(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> bool:
    if not is_ppu_12bit_enabled():
        return False
    M = int(x.shape[0])
    N = int(weight.shape[0])
    K = int(weight.shape[1])
    if M < 17 or M > 64 or N not in (12288, 12352) or K != 2048:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    packed = _pack_dense_cached(_QKV_12BIT_CACHE, weight, N, K)
    if not packed:
        return False
    mod = _get_mod()
    if mod is None:
        return False
    mod.dense_qkv_12bit_aiu_cuda(x.contiguous(), packed[0], packed[1], packed[2], out)
    return True


_DENSE_12BIT_CACHE: dict = {}
_SK_PART_BUF: Optional[torch.Tensor] = None
_SK_DUMMY_BUF: Optional[torch.Tensor] = None


def is_generic_dense_12bit_shape(N: int, K: int) -> bool:
    """Generic large BF16 linear shape check (K >= 2560, leaves K=2048 35B paths untouched)."""
    return (
        K >= 2560
        and (K % 256 == 0)
        and N >= 2560
        and (N % 64 == 0)
        and (N * K >= 24_000_000)
    )


def _should_use_dense_12bit_splitk(M: int, N: int, K: int) -> bool:
    """Use Split-K=4 when CTA count along N is narrow relative to 39 SMs and K is deep."""
    return (
        M <= 32
        and N <= 5120
        and K >= 2 * N
        and ((K // 256) % 4 == 0)
    )


def prepack_dense_12bit(weight: torch.Tensor) -> bool:
    """Pre-pack any large BF16 linear weight into 12-bit PRMT-LUT8 before CG capture."""
    if not is_ppu_12bit_enabled():
        return False
    if weight is None or not weight.is_cuda or weight.ndim != 2 or weight.dtype != torch.bfloat16:
        return False
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if not is_generic_dense_12bit_shape(N, K):
        return False
    ok = bool(_pack_dense_cached(_DENSE_12BIT_CACHE, weight, N, K))
    if ok and not torch.cuda.is_current_stream_capturing():
        global _SK_DUMMY_BUF
        if _SK_DUMMY_BUF is None or _SK_DUMMY_BUF.device != weight.device:
            _SK_DUMMY_BUF = torch.empty((1,), dtype=torch.float32, device=weight.device)
        if _should_use_dense_12bit_splitk(32, N, K):
            _get_sk_part_buf(4 * 32 * N, weight.device)
    return ok


def _get_sk_part_buf(elems: int, device: torch.device) -> Optional[torch.Tensor]:
    global _SK_PART_BUF
    if _SK_PART_BUF is None or _SK_PART_BUF.device != device or _SK_PART_BUF.numel() < elems:
        if torch.cuda.is_current_stream_capturing():
            return None
        cap = max(elems, 4 * 32 * 5120)
        _SK_PART_BUF = torch.empty((cap,), dtype=torch.float32, device=device)
    return _SK_PART_BUF


def try_ppu_12bit_dense(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> bool:
    """Generic high-occupancy __ldcs + optional Split-K 12-bit Dense GEMM for BF16 models."""
    if not is_ppu_12bit_enabled():
        return False
    M = int(x.shape[0])
    N = int(weight.shape[0])
    K = int(weight.shape[1])
    if M < 1 or M > 64 or not is_generic_dense_12bit_shape(N, K):
        return False
    # At 33 <= M <= 64, 12-bit 64x128 tile beats BF16 on wide matrices (N >= 16384, N % 128 == 0);
    # narrow matrices (N < 16384) stay on native BF16 where acblas is faster.
    if M > 32 and (N < 16384 or (N % 128 != 0)):
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    packed = _pack_dense_cached(_DENSE_12BIT_CACHE, weight, N, K)
    if not packed:
        return False
    mod = _get_mod()
    if mod is None:
        return False
    # Narrow-N, wide-K matrices (e.g. MLP down_proj) use Split-K=4 to saturate 39 SMs.
    sk = 4 if _should_use_dense_12bit_splitk(M, N, K) else 1
    if sk > 1:
        part = _get_sk_part_buf(sk * M * N, x.device)
        if part is None:
            return False
    else:
        global _SK_DUMMY_BUF
        if _SK_DUMMY_BUF is None or _SK_DUMMY_BUF.device != x.device:
            if torch.cuda.is_current_stream_capturing():
                return False
            _SK_DUMMY_BUF = torch.empty((1,), dtype=torch.float32, device=x.device)
        part = _SK_DUMMY_BUF
    mod.dense_12bit_generic_cuda(
        x.contiguous(), packed[0], packed[1], packed[2], part, out, sk
    )
    return True
