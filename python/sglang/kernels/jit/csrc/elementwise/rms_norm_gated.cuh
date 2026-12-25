#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang {

struct RmsNormGatedD128Params {
  const bf16_t* __restrict__ x;        // [num_tokens, num_heads, 128] contiguous
  const bf16_t* __restrict__ g;        // [num_tokens, num_heads, 128] (possibly strided)
  const float* __restrict__ w_f32;     // [128] when weight is fp32
  const bf16_t* __restrict__ w_bf16;   // [128] when weight is bf16
  bf16_t* __restrict__ y;              // [out_tokens, num_heads, 128] contiguous
  int64_t stride_g_tok;
  int64_t stride_g_head;
  int32_t num_tokens;
  int32_t out_tokens;
  int32_t num_heads;
  int32_t cp_size;
  int32_t rank_rows;
  float eps;
};

__device__ __forceinline__ void load_cs_f32x8(const bf16_t* ptr, float dst[8]) {
  const uint4 v = __ldcs(reinterpret_cast<const uint4*>(ptr));
  const bf16x2_t* p = reinterpret_cast<const bf16x2_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(p[i]);
    dst[2 * i + 0] = f.x;
    dst[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void load_ldg_f32x8(const bf16_t* ptr, float dst[8]) {
  const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr));
  const bf16x2_t* p = reinterpret_cast<const bf16x2_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(p[i]);
    dst[2 * i + 0] = f.x;
    dst[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void store_cs_f32x8(bf16_t* ptr, const float src[8]) {
  uint4 v;
  bf16x2_t* p = reinterpret_cast<bf16x2_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = __float22bfloat162_rn(make_float2(src[2 * i + 0], src[2 * i + 1]));
  }
  __stcs(reinterpret_cast<uint4*>(ptr), v);
}

__device__ __forceinline__ float fast_sigmoidf(float x) {
#if defined(__HGGC_ARCH__)
  return __ppu_sgmdf(x);
#else
  return __fdividef(1.0f, 1.0f + __expf(-x));
#endif
}

// Persistent token-per-block kernel when num_heads <= 32:
// Each CTA processes kTokensPerBlock tokens x all heads (16 threads/head, uint4 = 16B).
// Uses ldcs/stcs streaming memory ops to avoid L2 write-allocate thrashing on 8-rank
// CP interleave scatter and eliminates integer div/mod per row.
template <int kRowsPerBlock, int kActKind, bool kWeightF32, bool kScatterInterleave, bool kGateRankMajor>
__global__ __launch_bounds__(kRowsPerBlock * 16) void rms_norm_gated_d128_bf16_kernel(
    const __grid_constant__ RmsNormGatedD128Params p) {
  const int lane16 = threadIdx.x & 15;
  const int row_in_blk = threadIdx.x >> 4;
  const int col = lane16 * 8;

  // Load 128-element weight ONCE per thread (reused across grid-stride rows)
  float wv[8];
  if constexpr (kWeightF32) {
    const float4 wf0 = __ldg(reinterpret_cast<const float4*>(p.w_f32 + col));
    const float4 wf1 = __ldg(reinterpret_cast<const float4*>(p.w_f32 + col + 4));
    wv[0] = wf0.x; wv[1] = wf0.y; wv[2] = wf0.z; wv[3] = wf0.w;
    wv[4] = wf1.x; wv[5] = wf1.y; wv[6] = wf1.z; wv[7] = wf1.w;
  } else {
    load_ldg_f32x8(p.w_bf16 + col, wv);
  }

  const int64_t total_rows = static_cast<int64_t>(p.out_tokens) * p.num_heads;
  const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * kRowsPerBlock;

  for (int64_t row_id = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_blk;
       row_id < total_rows;
       row_id += grid_stride) {
    // When scattering in dst_tok order, writes to y are 100% contiguous per block
    // while each read of x/g is a full 3KB (24-cache-line) coalesced burst.
    const int64_t dst_tok = row_id / p.num_heads;
    const int64_t head = row_id - dst_tok * p.num_heads;

    int64_t src_tok = dst_tok;
    if constexpr (kScatterInterleave) {
      const int64_t rank = dst_tok / p.rank_rows;
      const int64_t local_idx = dst_tok - rank * p.rank_rows;
      src_tok = local_idx * p.cp_size + rank;
      if (src_tok >= p.num_tokens) {
        const float zeros[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        store_cs_f32x8(p.y + row_id * 128 + col, zeros);
        continue;
      }
    }

    const int64_t g_tok = (kScatterInterleave && kGateRankMajor) ? dst_tok : src_tok;
    float xv[8], gv[8];
    load_cs_f32x8(p.x + (src_tok * p.num_heads + head) * 128 + col, xv);
    load_cs_f32x8(p.g + g_tok * p.stride_g_tok + head * p.stride_g_head + col, gv);

    float sumsq = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sumsq = fmaf(xv[k], xv[k], sumsq);

#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
      sumsq += __shfl_xor_sync(0xffffffff, sumsq, offset, 16);
    }
    const float rstd = rsqrtf(sumsq * (1.0f / 128.0f) + p.eps);

    float out[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float norm_x = xv[k] * rstd * wv[k];
      float sig = fast_sigmoidf(gv[k]);
      if constexpr (kActKind == 1) {
        out[k] = norm_x * gv[k] * sig;
      } else {
        out[k] = norm_x * sig;
      }
    }
    store_cs_f32x8(p.y + row_id * 128 + col, out);
  }
}

template <typename T>
inline T* tensor_ptr(const tvm::ffi::TensorView& tv) {
  return reinterpret_cast<T*>(static_cast<char*>(tv.data_ptr()) + tv.byte_offset());
}

struct RmsNormGatedD128Kernel {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView g,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView y,
      int64_t num_tokens,
      int64_t out_tokens,
      int64_t num_heads,
      int64_t stride_g_tok,
      int64_t stride_g_head,
      int64_t cp_size,
      double eps,
      bool is_silu,
      bool gate_rank_major) {
    using namespace host;
    if (out_tokens == 0 || num_heads == 0) return;
    const bool w_f32 = (weight.dtype().code == kDLFloat && weight.dtype().bits == 32);
    const bool scatter = (cp_size > 1);
    const int32_t rank_rows = scatter ? static_cast<int32_t>(out_tokens / cp_size) : static_cast<int32_t>(out_tokens);

    const auto params = RmsNormGatedD128Params{
        .x = tensor_ptr<const bf16_t>(x),
        .g = tensor_ptr<const bf16_t>(g),
        .w_f32 = w_f32 ? tensor_ptr<const float>(weight) : nullptr,
        .w_bf16 = w_f32 ? nullptr : tensor_ptr<const bf16_t>(weight),
        .y = tensor_ptr<bf16_t>(y),
        .stride_g_tok = stride_g_tok,
        .stride_g_head = stride_g_head,
        .num_tokens = static_cast<int32_t>(num_tokens),
        .out_tokens = static_cast<int32_t>(out_tokens),
        .num_heads = static_cast<int32_t>(num_heads),
        .cp_size = static_cast<int32_t>(cp_size),
        .rank_rows = rank_rows,
        .eps = static_cast<float>(eps),
    };

    constexpr int kRowsPerBlock = 16;  // 256 threads/CTA
    const int64_t total_rows = out_tokens * num_heads;
    const int64_t full_blocks = (total_rows + kRowsPerBlock - 1) / kRowsPerBlock;
    // Cap grid at 4096 blocks so grid-stride loop reuses register-cached weight
    const unsigned grid = static_cast<unsigned>(full_blocks < 4096 ? full_blocks : 4096);

    auto launch = [&]<int Act, bool WF, bool SC, bool GRM>() {
      LaunchKernel(grid, kRowsPerBlock * 16, x.device())(
          rms_norm_gated_d128_bf16_kernel<kRowsPerBlock, Act, WF, SC, GRM>, params);
    };
    auto d_sc = [&]<int Act, bool WF>() {
      if (scatter && gate_rank_major) launch.template operator()<Act, WF, true, true>();
      else if (scatter) launch.template operator()<Act, WF, true, false>();
      else launch.template operator()<Act, WF, false, false>();
    };
    auto d_wf = [&]<int Act>() {
      if (w_f32) d_sc.template operator()<Act, true>();
      else d_sc.template operator()<Act, false>();
    };
    if (is_silu) d_wf.template operator()<1>();
    else d_wf.template operator()<0>();
  }
};

}  // namespace sglang
