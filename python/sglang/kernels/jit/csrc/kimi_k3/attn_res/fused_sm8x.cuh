// Vectorized SM80/SM89 fused attention-residual aggregation kernel for Kimi-K3.
// Replaces the Triton _aggregate_sm8x_kernel (which pads H=7168 to BLOCK_H=8192)
// with exact 16-byte vectorized loads/stores and streaming cache hints on
// bank/prefix rows so cw/out_weight stay L2-resident.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace sglang {

struct AttnResSm8xParams {
  const bf16_t* __restrict__ prefix;
  const bf16_t* __restrict__ delta;
  bf16_t* __restrict__ prefix_out;
  bf16_t* __restrict__ bank;
  const bf16_t* __restrict__ cw;
  const bf16_t* __restrict__ out_weight;
  bf16_t* __restrict__ out;
  int64_t stride_pm;
  int64_t stride_dm;
  int64_t stride_bm;
  int64_t stride_bb;
  int64_t stride_om;
  int32_t num_tokens;
  int32_t nvb;
  int32_t num_vecs;
  float inv_h;
  float eps;
};

__device__ __forceinline__ void unpack_u4_to_f32x8(uint4 v, float dst[8]) {
  const bf16x2_t* p = reinterpret_cast<const bf16x2_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(p[i]);
    dst[2 * i + 0] = f.x;
    dst[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 pack_f32x8_to_u4(const float src[8]) {
  uint4 v;
  bf16x2_t* p = reinterpret_cast<bf16x2_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = __float22bfloat162_rn(make_float2(src[2 * i + 0], src[2 * i + 1]));
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, offset);
  }
  return val;
}

template <int kWarps>
__device__ __forceinline__ void block_reduce_sum2(
    float sq, float dot, float* smem_sq, float* smem_dot, float& out_sq, float& out_dot) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  sq = warp_reduce_sum(sq);
  dot = warp_reduce_sum(dot);
  if (lane == 0) {
    smem_sq[warp] = sq;
    smem_dot[warp] = dot;
  }
  __syncthreads();
  if (warp == 0) {
    float s = (lane < kWarps) ? smem_sq[lane] : 0.0f;
    float d = (lane < kWarps) ? smem_dot[lane] : 0.0f;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
      s += __shfl_xor_sync(0xffffffff, s, offset);
      d += __shfl_xor_sync(0xffffffff, d, offset);
    }
    if (lane == 0) {
      smem_sq[0] = s;
      smem_dot[0] = d;
    }
  }
  __syncthreads();
  out_sq = smem_sq[0];
  out_dot = smem_dot[0];
  __syncthreads();
}

template <int kWarps>
__device__ __forceinline__ float block_reduce_sum1(float sq, float* smem_sq) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  sq = warp_reduce_sum(sq);
  if (lane == 0) {
    smem_sq[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float s = (lane < kWarps) ? smem_sq[lane] : 0.0f;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
      s += __shfl_xor_sync(0xffffffff, s, offset);
    }
    if (lane == 0) {
      smem_sq[0] = s;
    }
  }
  __syncthreads();
  const float res = smem_sq[0];
  __syncthreads();
  return res;
}

// Fast register-resident specialization for H = 7168 (896 uint4 vectors = 448 threads x 2 uint4).
template <bool kHasDelta, bool kWriteBank>
__global__ __launch_bounds__(448, 2) void attn_res_sm8x_h7168_kernel(
    const AttnResSm8xParams __grid_constant__ params) {
  constexpr int kThreads = 448;
  constexpr int kWarps = kThreads / 32;  // 14
  constexpr float kInvH = 1.0f / 7168.0f;

  if (static_cast<int64_t>(blockIdx.x) >= params.num_tokens) return;

  const int tid = threadIdx.x;
  const int v0 = tid;
  const int v1 = tid + kThreads;

  __shared__ float smem_sq[16];
  __shared__ float smem_dot[16];

  const int nvb = params.nvb;
  float cw0[8], cw1[8];
  if (nvb > 0) {
    unpack_u4_to_f32x8(__ldg(reinterpret_cast<const uint4*>(params.cw) + v0), cw0);
    unpack_u4_to_f32x8(__ldg(reinterpret_cast<const uint4*>(params.cw) + v1), cw1);
  }
  float ow0[8], ow1[8];
  unpack_u4_to_f32x8(__ldg(reinterpret_cast<const uint4*>(params.out_weight) + v0), ow0);
  unpack_u4_to_f32x8(__ldg(reinterpret_cast<const uint4*>(params.out_weight) + v1), ow1);

  for (int64_t t = static_cast<int64_t>(blockIdx.x);
       t < params.num_tokens;
       t += static_cast<int64_t>(gridDim.x)) {
    float mixed0[8];
    float mixed1[8];

    if (nvb == 0) {
    const bf16_t* p_row = params.prefix + t * params.stride_pm;
    uint4 p_u0 = __ldcs(reinterpret_cast<const uint4*>(p_row) + v0);
    uint4 p_u1 = __ldcs(reinterpret_cast<const uint4*>(p_row) + v1);
    unpack_u4_to_f32x8(p_u0, mixed0);
    unpack_u4_to_f32x8(p_u1, mixed1);

    if constexpr (kHasDelta) {
      const bf16_t* d_row = params.delta + t * params.stride_dm;
      float d0[8], d1[8];
      unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(d_row) + v0), d0);
      unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(d_row) + v1), d1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        mixed0[i] += d0[i];
        mixed1[i] += d1[i];
      }
      p_u0 = pack_f32x8_to_u4(mixed0);
      p_u1 = pack_f32x8_to_u4(mixed1);
      bf16_t* po_row = params.prefix_out + t * params.stride_pm;
      __stcs(reinterpret_cast<uint4*>(po_row) + v0, p_u0);
      __stcs(reinterpret_cast<uint4*>(po_row) + v1, p_u1);
      unpack_u4_to_f32x8(p_u0, mixed0);
      unpack_u4_to_f32x8(p_u1, mixed1);
    }
    if constexpr (kWriteBank) {
      bf16_t* b_row = params.bank + t * params.stride_bm;
      __stcs(reinterpret_cast<uint4*>(b_row) + v0, p_u0);
      __stcs(reinterpret_cast<uint4*>(b_row) + v1, p_u1);
    }
  } else {
    float max_score = -FLT_MAX;
    float denom = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      mixed0[i] = 0.0f;
      mixed1[i] = 0.0f;
    }

    const bf16_t* bank_tok = params.bank + t * params.stride_bm;
    for (int row = 0; row < nvb; ++row) {
      const bf16_t* b_row = bank_tok + static_cast<int64_t>(row) * params.stride_bb;
      float val0[8], val1[8];
      unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(b_row) + v0), val0);
      unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(b_row) + v1), val1);

      float sq = 0.0f;
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sq = fmaf(val0[i], val0[i], sq);
        dot = fmaf(val0[i], cw0[i], dot);
        sq = fmaf(val1[i], val1[i], sq);
        dot = fmaf(val1[i], cw1[i], dot);
      }
      float total_sq, total_dot;
      block_reduce_sum2<kWarps>(sq, dot, smem_sq, smem_dot, total_sq, total_dot);

      const float inv_rms = rsqrtf(total_sq * kInvH + params.eps);
      const float score = total_dot * inv_rms;
      const float new_max = fmaxf(max_score, score);
      const float old_scale = (row == 0) ? 0.0f : __expf(max_score - new_max);
      const float scale = __expf(score - new_max);
      denom = denom * old_scale + scale;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        mixed0[i] = fmaf(mixed0[i], old_scale, scale * val0[i]);
        mixed1[i] = fmaf(mixed1[i], old_scale, scale * val1[i]);
      }
      max_score = new_max;
    }

    const bf16_t* p_row = params.prefix + t * params.stride_pm;
    uint4 p_u0 = __ldcs(reinterpret_cast<const uint4*>(p_row) + v0);
    uint4 p_u1 = __ldcs(reinterpret_cast<const uint4*>(p_row) + v1);
    float val0[8], val1[8];
    unpack_u4_to_f32x8(p_u0, val0);
    unpack_u4_to_f32x8(p_u1, val1);

    if constexpr (kHasDelta) {
      const bf16_t* d_row = params.delta + t * params.stride_dm;
      float d0[8], d1[8];
      unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(d_row) + v0), d0);
      unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(d_row) + v1), d1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        val0[i] += d0[i];
        val1[i] += d1[i];
      }
      p_u0 = pack_f32x8_to_u4(val0);
      p_u1 = pack_f32x8_to_u4(val1);
      bf16_t* po_row = params.prefix_out + t * params.stride_pm;
      __stcs(reinterpret_cast<uint4*>(po_row) + v0, p_u0);
      __stcs(reinterpret_cast<uint4*>(po_row) + v1, p_u1);
      unpack_u4_to_f32x8(p_u0, val0);
      unpack_u4_to_f32x8(p_u1, val1);
    }
    if constexpr (kWriteBank) {
      bf16_t* b_dst = params.bank + t * params.stride_bm + static_cast<int64_t>(nvb) * params.stride_bb;
      __stcs(reinterpret_cast<uint4*>(b_dst) + v0, p_u0);
      __stcs(reinterpret_cast<uint4*>(b_dst) + v1, p_u1);
    }

    float sq = 0.0f;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sq = fmaf(val0[i], val0[i], sq);
      dot = fmaf(val0[i], cw0[i], dot);
      sq = fmaf(val1[i], val1[i], sq);
      dot = fmaf(val1[i], cw1[i], dot);
    }
    float total_sq, total_dot;
    block_reduce_sum2<kWarps>(sq, dot, smem_sq, smem_dot, total_sq, total_dot);

    const float inv_rms = rsqrtf(total_sq * kInvH + params.eps);
    const float score = total_dot * inv_rms;
    const float new_max = fmaxf(max_score, score);
    const float old_scale = __expf(max_score - new_max);
    const float scale = __expf(score - new_max);
    denom = denom * old_scale + scale;
    const float inv_denom = __fdividef(1.0f, denom);
    const float s_old = old_scale * inv_denom;
    const float s_cur = scale * inv_denom;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      mixed0[i] = fmaf(mixed0[i], s_old, s_cur * val0[i]);
      mixed1[i] = fmaf(mixed1[i], s_old, s_cur * val1[i]);
    }
  }

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sq = fmaf(mixed0[i], mixed0[i], sq);
    sq = fmaf(mixed1[i], mixed1[i], sq);
  }
    const float total_sq = block_reduce_sum1<kWarps>(sq, smem_sq);
    const float out_inv_rms = rsqrtf(total_sq * kInvH + params.eps);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      mixed0[i] = mixed0[i] * out_inv_rms * ow0[i];
      mixed1[i] = mixed1[i] * out_inv_rms * ow1[i];
    }
    bf16_t* o_row = params.out + t * params.stride_om;
    __stcs(reinterpret_cast<uint4*>(o_row) + v0, pack_f32x8_to_u4(mixed0));
    __stcs(reinterpret_cast<uint4*>(o_row) + v1, pack_f32x8_to_u4(mixed1));
  }
}

// General vectorized kernel for any 16-aligned BF16 hidden size H >= 256 (H % 16 == 0).
template <bool kHasDelta, bool kWriteBank>
__global__ __launch_bounds__(256, 2) void attn_res_sm8x_general_kernel(
    const AttnResSm8xParams __grid_constant__ params) {
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;  // 8

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  if (t >= params.num_tokens) return;

  const int tid = threadIdx.x;
  const int num_vecs = params.num_vecs;
  const int nvb = params.nvb;
  const float inv_h = params.inv_h;

  __shared__ float smem_sq[16];
  __shared__ float smem_dot[16];
  __shared__ float smem_weights[64];

  const bf16_t* p_row = params.prefix + t * params.stride_pm;
  bf16_t* po_row = params.prefix_out + t * params.stride_pm;
  const bf16_t* d_row = params.delta + t * params.stride_dm;
  bf16_t* bank_tok = params.bank + t * params.stride_bm;
  bf16_t* o_row = params.out + t * params.stride_om;

  if (nvb == 0) {
    float sq = 0.0f;
    for (int v = tid; v < num_vecs; v += kThreads) {
      uint4 p_u = __ldcs(reinterpret_cast<const uint4*>(p_row) + v);
      float val[8];
      unpack_u4_to_f32x8(p_u, val);
      if constexpr (kHasDelta) {
        float d[8];
        unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(d_row) + v), d);
#pragma unroll
        for (int i = 0; i < 8; ++i) val[i] += d[i];
        p_u = pack_f32x8_to_u4(val);
        __stcs(reinterpret_cast<uint4*>(po_row) + v, p_u);
        unpack_u4_to_f32x8(p_u, val);
      }
      if constexpr (kWriteBank) {
        __stcs(reinterpret_cast<uint4*>(bank_tok) + v, p_u);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) sq = fmaf(val[i], val[i], sq);
    }
    const float total_sq = block_reduce_sum1<kWarps>(sq, smem_sq);
    const float out_inv_rms = rsqrtf(total_sq * inv_h + params.eps);
    const bf16_t* src_row = kHasDelta ? po_row : p_row;
    for (int v = tid; v < num_vecs; v += kThreads) {
      float val[8], ow[8];
      unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(src_row) + v), val);
      unpack_u4_to_f32x8(__ldg(reinterpret_cast<const uint4*>(params.out_weight) + v), ow);
#pragma unroll
      for (int i = 0; i < 8; ++i) val[i] = val[i] * out_inv_rms * ow[i];
      __stcs(reinterpret_cast<uint4*>(o_row) + v, pack_f32x8_to_u4(val));
    }
    return;
  }

  float max_score = -FLT_MAX;
  float denom = 0.0f;
  for (int row = 0; row < nvb; ++row) {
    const bf16_t* b_row = bank_tok + static_cast<int64_t>(row) * params.stride_bb;
    float sq = 0.0f, dot = 0.0f;
    for (int v = tid; v < num_vecs; v += kThreads) {
      float val[8], cw[8];
      unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(b_row) + v), val);
      unpack_u4_to_f32x8(__ldg(reinterpret_cast<const uint4*>(params.cw) + v), cw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sq = fmaf(val[i], val[i], sq);
        dot = fmaf(val[i], cw[i], dot);
      }
    }
    float total_sq, total_dot;
    block_reduce_sum2<kWarps>(sq, dot, smem_sq, smem_dot, total_sq, total_dot);
    const float score = total_dot * rsqrtf(total_sq * inv_h + params.eps);
    if (tid == 0 && row < 63) smem_weights[row] = score;
    max_score = fmaxf(max_score, score);
  }

  float p_sq = 0.0f, p_dot = 0.0f;
  for (int v = tid; v < num_vecs; v += kThreads) {
    uint4 p_u = __ldcs(reinterpret_cast<const uint4*>(p_row) + v);
    float val[8], cw[8];
    unpack_u4_to_f32x8(p_u, val);
    if constexpr (kHasDelta) {
      float d[8];
      unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(d_row) + v), d);
#pragma unroll
      for (int i = 0; i < 8; ++i) val[i] += d[i];
      p_u = pack_f32x8_to_u4(val);
      __stcs(reinterpret_cast<uint4*>(po_row) + v, p_u);
      unpack_u4_to_f32x8(p_u, val);
    }
    if constexpr (kWriteBank) {
      bf16_t* b_dst = bank_tok + static_cast<int64_t>(nvb) * params.stride_bb;
      __stcs(reinterpret_cast<uint4*>(b_dst) + v, p_u);
    }
    unpack_u4_to_f32x8(__ldg(reinterpret_cast<const uint4*>(params.cw) + v), cw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      p_sq = fmaf(val[i], val[i], p_sq);
      p_dot = fmaf(val[i], cw[i], p_dot);
    }
  }
  float total_psq, total_pdot;
  block_reduce_sum2<kWarps>(p_sq, p_dot, smem_sq, smem_dot, total_psq, total_pdot);
  const float p_score = total_pdot * rsqrtf(total_psq * inv_h + params.eps);
  max_score = fmaxf(max_score, p_score);

  if (tid == 0) {
    float sum_w = 0.0f;
    const int capped = (nvb < 63) ? nvb : 63;
    for (int r = 0; r < capped; ++r) {
      float w = __expf(smem_weights[r] - max_score);
      smem_weights[r] = w;
      sum_w += w;
    }
    float pw = __expf(p_score - max_score);
    sum_w += pw;
    const float inv_d = __fdividef(1.0f, sum_w);
    for (int r = 0; r < capped; ++r) smem_weights[r] *= inv_d;
    smem_weights[capped] = pw * inv_d;
  }
  __syncthreads();

  const bf16_t* src_p = kHasDelta ? po_row : p_row;
  const int capped = (nvb < 63) ? nvb : 63;
  float out_sq = 0.0f;
  for (int v = tid; v < num_vecs; v += kThreads) {
    float mixed[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < capped; ++r) {
      float val[8];
      const float w = smem_weights[r];
      unpack_u4_to_f32x8(
          __ldcs(reinterpret_cast<const uint4*>(bank_tok + static_cast<int64_t>(r) * params.stride_bb) + v),
          val);
#pragma unroll
      for (int i = 0; i < 8; ++i) mixed[i] = fmaf(w, val[i], mixed[i]);
    }
    float pval[8];
    const float pw = smem_weights[capped];
    unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(src_p) + v), pval);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      mixed[i] = fmaf(pw, pval[i], mixed[i]);
      out_sq = fmaf(mixed[i], mixed[i], out_sq);
    }
  }
  const float total_out_sq = block_reduce_sum1<kWarps>(out_sq, smem_sq);
  const float out_inv_rms = rsqrtf(total_out_sq * inv_h + params.eps);

  for (int v = tid; v < num_vecs; v += kThreads) {
    float mixed[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int r = 0; r < capped; ++r) {
      float val[8];
      const float w = smem_weights[r];
      unpack_u4_to_f32x8(
          __ldcs(reinterpret_cast<const uint4*>(bank_tok + static_cast<int64_t>(r) * params.stride_bb) + v),
          val);
#pragma unroll
      for (int i = 0; i < 8; ++i) mixed[i] = fmaf(w, val[i], mixed[i]);
    }
    float pval[8], ow[8];
    const float pw = smem_weights[capped];
    unpack_u4_to_f32x8(__ldcs(reinterpret_cast<const uint4*>(src_p) + v), pval);
    unpack_u4_to_f32x8(__ldg(reinterpret_cast<const uint4*>(params.out_weight) + v), ow);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      mixed[i] = fmaf(pw, pval[i], mixed[i]) * out_inv_rms * ow[i];
    }
    __stcs(reinterpret_cast<uint4*>(o_row) + v, pack_f32x8_to_u4(mixed));
  }
}

struct AttnResSm8xKernel {
  static void run(
      const tvm::ffi::TensorView prefix,
      const tvm::ffi::TensorView delta,
      const tvm::ffi::TensorView prefix_out,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView out_weight,
      const tvm::ffi::TensorView out,
      int64_t stride_pm,
      int64_t stride_dm,
      int64_t stride_bm,
      int64_t stride_bb,
      int64_t stride_om,
      int64_t nvb,
      double eps,
      bool has_delta,
      bool write_bank) {
    using namespace host;

    auto T_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"hidden_size"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(prefix);
    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(prefix_out);
    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(cw);
    TensorMatcher({H_}).with_dtype<bf16_t>().with_device(device).verify(out_weight);

    const int32_t T = static_cast<int32_t>(T_.unwrap());
    const int64_t H = H_.unwrap();
    RuntimeCheck(H >= 256 && H % 16 == 0, "attn_res_sm8x requires H >= 256 and H % 16 == 0");
    RuntimeCheck(
        stride_pm % 8 == 0 && stride_dm % 8 == 0 && stride_bm % 8 == 0 && stride_bb % 8 == 0 && stride_om % 8 == 0,
        "attn_res_sm8x requires 16-byte aligned strides");
    if (T == 0) return;

    auto tv_ptr = []<typename U>(const tvm::ffi::TensorView& tv) -> U* {
      return reinterpret_cast<U*>(static_cast<char*>(tv.data_ptr()) + tv.byte_offset());
    };
    const AttnResSm8xParams params{
        .prefix = tv_ptr.template operator()<const bf16_t>(prefix),
        .delta = tv_ptr.template operator()<const bf16_t>(delta),
        .prefix_out = tv_ptr.template operator()<bf16_t>(prefix_out),
        .bank = tv_ptr.template operator()<bf16_t>(bank),
        .cw = tv_ptr.template operator()<const bf16_t>(cw),
        .out_weight = tv_ptr.template operator()<const bf16_t>(out_weight),
        .out = tv_ptr.template operator()<bf16_t>(out),
        .stride_pm = stride_pm,
        .stride_dm = stride_dm,
        .stride_bm = stride_bm,
        .stride_bb = stride_bb,
        .stride_om = stride_om,
        .num_tokens = T,
        .nvb = static_cast<int32_t>(nvb),
        .num_vecs = static_cast<int32_t>(H / 8),
        .inv_h = 1.0f / static_cast<float>(H),
        .eps = static_cast<float>(eps),
    };
    if (H == 7168) {
      const uint32_t grid = static_cast<uint32_t>(T < 156 ? T : 156);
      auto launch = LaunchKernel(grid, 448, device.unwrap());
      if (has_delta) {
        if (write_bank) {
          launch(attn_res_sm8x_h7168_kernel<true, true>, params);
        } else {
          launch(attn_res_sm8x_h7168_kernel<true, false>, params);
        }
      } else {
        if (write_bank) {
          launch(attn_res_sm8x_h7168_kernel<false, true>, params);
        } else {
          launch(attn_res_sm8x_h7168_kernel<false, false>, params);
        }
      }
      return;
    }
    auto launch = LaunchKernel(static_cast<uint32_t>(T), 256, device.unwrap());
    if (has_delta) {
      if (write_bank) {
        launch(attn_res_sm8x_general_kernel<true, true>, params);
      } else {
        launch(attn_res_sm8x_general_kernel<true, false>, params);
      }
    } else {
      if (write_bank) {
        launch(attn_res_sm8x_general_kernel<false, true>, params);
      } else {
        launch(attn_res_sm8x_general_kernel<false, false>, params);
      }
    }
  }
};

}  // namespace sglang
