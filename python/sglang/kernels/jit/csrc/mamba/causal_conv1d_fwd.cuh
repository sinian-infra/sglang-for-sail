#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang {

struct CausalConv1dFwdParams {
  const bf16_t* __restrict__ x;        // channel-last: element (c, t) at x[t * stride_x_tok + c]
  const float* __restrict__ w;         // [dim, 4] contiguous (fp32)
  const bf16_t* __restrict__ w_bf16;   // [dim, 4] contiguous (bf16) when w is null
  const float* __restrict__ bias_f32;  // [dim] optional
  const bf16_t* __restrict__ bias_bf16;
  bf16_t* __restrict__ conv_states;    // [num_lines, dim, state_len]
  const int32_t* __restrict__ cache_indices;      // [batch]
  const uint8_t* __restrict__ has_initial_states; // [batch]
  const int32_t* __restrict__ query_start_loc;    // [batch + 1]
  bf16_t* __restrict__ out;
  int32_t dim;
  int32_t total_tokens;
  int32_t pad_slot_id;
  int32_t output_split_size;
  int32_t cp_size;
  int32_t rank_rows;
  int64_t stride_x_tok;
  int64_t stride_s_seq;
  int64_t stride_s_dim;
  int64_t stride_s_tok;
  int64_t stride_o_tok;
};

__device__ __forceinline__ void unpack_u2_to_f32x4(uint2 v, float out[4]) {
  const bf16x2_t* p = reinterpret_cast<const bf16x2_t*>(&v);
  float2 f0 = __bfloat1622float2(p[0]);
  float2 f1 = __bfloat1622float2(p[1]);
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
}

__device__ __forceinline__ uint2 pack_f32x4_to_u2(const float in[4]) {
  uint2 v;
  bf16x2_t* p = reinterpret_cast<bf16x2_t*>(&v);
  p[0] = __float22bfloat162_rn(make_float2(in[0], in[1]));
  p[1] = __float22bfloat162_rn(make_float2(in[2], in[3]));
  return v;
}

template <int kThreads, int kBlockM, bool kSilu, bool kHasBias, bool kHasCache, bool kOutputSplit, bool kWeightF32, bool kRankMajorInput>
__global__ __launch_bounds__(kThreads) void causal_conv1d_fwd_w4_bf16_kernel(
    const __grid_constant__ CausalConv1dFwdParams p) {
  auto map_src_tok = [&](int64_t seq_tok) -> int64_t {
    if constexpr (kRankMajorInput) {
      const int64_t rank = seq_tok % p.cp_size;
      const int64_t local_idx = seq_tok / p.cp_size;
      return rank * p.rank_rows + local_idx;
    } else {
      return seq_tok;
    }
  };
  constexpr int kVec = 4;
  const int seq_idx = static_cast<int>(blockIdx.x);
  const int chunk_idx = static_cast<int>(blockIdx.y);
  const int c0 = (static_cast<int>(blockIdx.z) * kThreads + static_cast<int>(threadIdx.x)) * kVec;
  if (c0 >= p.dim) return;

  const int seq_start = p.query_start_loc[seq_idx];
  const int seq_end = p.query_start_loc[seq_idx + 1];
  const int seqlen = seq_end - seq_start;
  const int tok_off = chunk_idx * kBlockM;
  const int seg_len = min(kBlockM, seqlen - tok_off);
  if (seg_len <= 0) return;

  int64_t cache_idx = seq_idx;
  if constexpr (kHasCache) {
    cache_idx = static_cast<int64_t>(p.cache_indices[seq_idx]);
    if (cache_idx == p.pad_slot_id) return;
  }

  float w0[kVec], w1[kVec], w2[kVec], w3[kVec];
  if constexpr (kWeightF32) {
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      const float4 wv = reinterpret_cast<const float4*>(p.w + static_cast<int64_t>(c0 + k) * 4)[0];
      w0[k] = wv.x;
      w1[k] = wv.y;
      w2[k] = wv.z;
      w3[k] = wv.w;
    }
  } else {
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      const bf16_t* wp = p.w_bf16 + static_cast<int64_t>(c0 + k) * 4;
      w0[k] = __bfloat162float(wp[0]);
      w1[k] = __bfloat162float(wp[1]);
      w2[k] = __bfloat162float(wp[2]);
      w3[k] = __bfloat162float(wp[3]);
    }
  }

  float bval[kVec];
  if constexpr (kHasBias) {
    if (p.bias_f32 != nullptr) {
#pragma unroll
      for (int k = 0; k < kVec; ++k) bval[k] = p.bias_f32[c0 + k];
    } else {
      unpack_u2_to_f32x4(*reinterpret_cast<const uint2*>(p.bias_bf16 + c0), bval);
    }
  } else {
#pragma unroll
    for (int k = 0; k < kVec; ++k) bval[k] = 0.0f;
  }

  float col0[kVec], col1[kVec], col2[kVec];
  if (chunk_idx == 0) {
    const bool load_init = kHasCache && (p.has_initial_states != nullptr) && (p.has_initial_states[seq_idx] != 0);
    if (load_init) {
      const int64_t s_base = cache_idx * p.stride_s_seq + static_cast<int64_t>(c0) * p.stride_s_dim;
      if (p.stride_s_dim == 1) {
        unpack_u2_to_f32x4(*reinterpret_cast<const uint2*>(p.conv_states + s_base + 0 * p.stride_s_tok), col0);
        unpack_u2_to_f32x4(*reinterpret_cast<const uint2*>(p.conv_states + s_base + 1 * p.stride_s_tok), col1);
        unpack_u2_to_f32x4(*reinterpret_cast<const uint2*>(p.conv_states + s_base + 2 * p.stride_s_tok), col2);
      } else {
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          const int64_t sc = cache_idx * p.stride_s_seq + static_cast<int64_t>(c0 + k) * p.stride_s_dim;
          col0[k] = __bfloat162float(p.conv_states[sc + 0 * p.stride_s_tok]);
          col1[k] = __bfloat162float(p.conv_states[sc + 1 * p.stride_s_tok]);
          col2[k] = __bfloat162float(p.conv_states[sc + 2 * p.stride_s_tok]);
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < kVec; ++k) {
        col0[k] = 0.0f;
        col1[k] = 0.0f;
        col2[k] = 0.0f;
      }
    }

    if constexpr (kHasCache) {
      float tail0[kVec], tail1[kVec], tail2[kVec];
      auto load_tail = [&](int rel_pos, float dst[kVec]) {
        if (rel_pos >= 0) {
          const int64_t idx = map_src_tok(static_cast<int64_t>(seq_start + rel_pos)) * p.stride_x_tok + c0;
          unpack_u2_to_f32x4(*reinterpret_cast<const uint2*>(p.x + idx), dst);
        } else {
          const int s_pos = rel_pos + 3;
          if (s_pos == 0) {
#pragma unroll
            for (int k = 0; k < kVec; ++k) dst[k] = col0[k];
          } else if (s_pos == 1) {
#pragma unroll
            for (int k = 0; k < kVec; ++k) dst[k] = col1[k];
          } else {
#pragma unroll
            for (int k = 0; k < kVec; ++k) dst[k] = col2[k];
          }
        }
      };
      load_tail(seqlen - 3, tail0);
      load_tail(seqlen - 2, tail1);
      load_tail(seqlen - 1, tail2);

      const int64_t s_base = cache_idx * p.stride_s_seq + static_cast<int64_t>(c0) * p.stride_s_dim;
      if (p.stride_s_dim == 1) {
        *reinterpret_cast<uint2*>(p.conv_states + s_base + 0 * p.stride_s_tok) = pack_f32x4_to_u2(tail0);
        *reinterpret_cast<uint2*>(p.conv_states + s_base + 1 * p.stride_s_tok) = pack_f32x4_to_u2(tail1);
        *reinterpret_cast<uint2*>(p.conv_states + s_base + 2 * p.stride_s_tok) = pack_f32x4_to_u2(tail2);
      } else {
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
          const int64_t sc = cache_idx * p.stride_s_seq + static_cast<int64_t>(c0 + k) * p.stride_s_dim;
          p.conv_states[sc + 0 * p.stride_s_tok] = __float2bfloat16_rn(tail0[k]);
          p.conv_states[sc + 1 * p.stride_s_tok] = __float2bfloat16_rn(tail1[k]);
          p.conv_states[sc + 2 * p.stride_s_tok] = __float2bfloat16_rn(tail2[k]);
        }
      }
    }
  } else {
    const int64_t t_prev = static_cast<int64_t>(seq_start + tok_off - 1);
    unpack_u2_to_f32x4(*reinterpret_cast<const uint2*>(p.x + map_src_tok(t_prev - 2) * p.stride_x_tok + c0), col0);
    unpack_u2_to_f32x4(*reinterpret_cast<const uint2*>(p.x + map_src_tok(t_prev - 1) * p.stride_x_tok + c0), col1);
    unpack_u2_to_f32x4(*reinterpret_cast<const uint2*>(p.x + map_src_tok(t_prev - 0) * p.stride_x_tok + c0), col2);
  }

  const int64_t plane = kOutputSplit ? static_cast<int64_t>(c0 / p.output_split_size) : 0;
  const int64_t c_in_plane = kOutputSplit ? static_cast<int64_t>(c0 % p.output_split_size) : static_cast<int64_t>(c0);
  const int64_t o_tok_stride = kOutputSplit ? static_cast<int64_t>(p.output_split_size) : p.stride_o_tok;
  bf16_t* o_base = kOutputSplit
                       ? (p.out + plane * static_cast<int64_t>(p.total_tokens) * p.output_split_size + c_in_plane)
                       : (p.out + c_in_plane);

  const int64_t t_base = static_cast<int64_t>(seq_start + tok_off);
  for (int dt = 0; dt < seg_len; ++dt) {
    const int64_t t = t_base + dt;
    float cur[kVec];
    unpack_u2_to_f32x4(*reinterpret_cast<const uint2*>(p.x + map_src_tok(t) * p.stride_x_tok + c0), cur);

    float acc[kVec];
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      float a = bval[k];
      a = fmaf(col0[k], w0[k], a);
      a = fmaf(col1[k], w1[k], a);
      a = fmaf(col2[k], w2[k], a);
      a = fmaf(cur[k], w3[k], a);
      col0[k] = col1[k];
      col1[k] = col2[k];
      col2[k] = cur[k];
      if constexpr (kSilu) {
#if defined(__HGGC_ARCH__)
        a = a * __ppu_sgmdf(a);
#else
        a = __fdividef(a, 1.0f + __expf(-a));
#endif
      }
      acc[k] = a;
    }
    *reinterpret_cast<uint2*>(o_base + t * o_tok_stride) = pack_f32x4_to_u2(acc);
  }
}

struct CausalConv1dFwdKernel {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView bias,
      const tvm::ffi::TensorView conv_states,
      const tvm::ffi::TensorView cache_indices,
      const tvm::ffi::TensorView has_initial_states,
      const tvm::ffi::TensorView query_start_loc,
      const tvm::ffi::TensorView out,
      int64_t max_seq_len,
      int64_t pad_slot_id,
      int64_t output_split_size,
      bool silu_activation,
      bool has_bias,
      bool has_cache,
      bool has_init_states_flag,
      int64_t cp_size) {
    using namespace host;

    const int32_t dim = static_cast<int32_t>(x.size(0));
    const int32_t in_tokens = static_cast<int32_t>(x.size(1));
    const int32_t total_tokens = static_cast<int32_t>(out.size(1));
    const int32_t batch = static_cast<int32_t>(query_start_loc.size(0) - 1);
    if (batch <= 0 || max_seq_len <= 0 || dim <= 0) return;

    const bool rank_major_in = (cp_size > 1);
    if (rank_major_in) {
      RuntimeCheck(in_tokens % cp_size == 0 && total_tokens <= in_tokens,
                   "causal_conv1d_fwd rank-major input requires x tokens divisible by cp_size");
    }

    RuntimeCheck(dim % 4 == 0, "causal_conv1d_fwd CUDA kernel requires dim % 4 == 0");
    RuntimeCheck(weight.size(1) == 4, "causal_conv1d_fwd CUDA kernel requires width == 4");
    RuntimeCheck(x.stride(0) == 1, "causal_conv1d_fwd CUDA kernel requires channel-last x (stride(0) == 1)");
    const bool w_is_f32 = (weight.dtype().code == kDLFloat && weight.dtype().bits == 32);
    const bool b_is_f32 = has_bias && (bias.dtype().code == kDLFloat && bias.dtype().bits == 32);

    const bool has_split = (output_split_size > 0);
    if (has_split) {
      RuntimeCheck(output_split_size % 4 == 0 && dim % output_split_size == 0,
                   "output_split_size must be a multiple of 4 and divide dim");
    }

    auto tv_ptr = []<typename T>(const tvm::ffi::TensorView& tv) -> T* {
      return reinterpret_cast<T*>(static_cast<char*>(tv.data_ptr()) + tv.byte_offset());
    };
    const auto params = CausalConv1dFwdParams{
        .x = tv_ptr.template operator()<const bf16_t>(x),
        .w = w_is_f32 ? tv_ptr.template operator()<const float>(weight) : nullptr,
        .w_bf16 = w_is_f32 ? nullptr : tv_ptr.template operator()<const bf16_t>(weight),
        .bias_f32 = (has_bias && b_is_f32) ? tv_ptr.template operator()<const float>(bias) : nullptr,
        .bias_bf16 = (has_bias && !b_is_f32) ? tv_ptr.template operator()<const bf16_t>(bias) : nullptr,
        .conv_states = has_cache ? tv_ptr.template operator()<bf16_t>(conv_states) : nullptr,
        .cache_indices = has_cache ? tv_ptr.template operator()<const int32_t>(cache_indices) : nullptr,
        .has_initial_states =
            (has_cache && has_init_states_flag) ? tv_ptr.template operator()<const uint8_t>(has_initial_states) : nullptr,
        .query_start_loc = tv_ptr.template operator()<const int32_t>(query_start_loc),
        .out = tv_ptr.template operator()<bf16_t>(out),
        .dim = dim,
        .total_tokens = total_tokens,
        .pad_slot_id = static_cast<int32_t>(pad_slot_id),
        .output_split_size = static_cast<int32_t>(output_split_size),
        .cp_size = static_cast<int32_t>(cp_size),
        .rank_rows = rank_major_in ? static_cast<int32_t>(in_tokens / cp_size) : in_tokens,
        .stride_x_tok = x.stride(1),
        .stride_s_seq = has_cache ? conv_states.stride(0) : 0,
        .stride_s_dim = has_cache ? conv_states.stride(1) : 0,
        .stride_s_tok = has_cache ? conv_states.stride(2) : 0,
        .stride_o_tok = has_split ? output_split_size : out.stride(1),
    };

    constexpr int kThreads = 128;
    constexpr int kBlockM = 64;
    const dim3 grid(
        static_cast<unsigned>(batch),
        static_cast<unsigned>((max_seq_len + kBlockM - 1) / kBlockM),
        static_cast<unsigned>((dim / 4 + kThreads - 1) / kThreads));

    auto dispatch = [&]<bool S, bool B, bool C, bool P, bool WF, bool RM>() {
      LaunchKernel(grid, kThreads, x.device())(
          causal_conv1d_fwd_w4_bf16_kernel<kThreads, kBlockM, S, B, C, P, WF, RM>, params);
    };

    auto d_rm = [&]<bool S, bool B, bool C, bool P, bool WF>() {
      if (rank_major_in) dispatch.template operator()<S, B, C, P, WF, true>();
      else dispatch.template operator()<S, B, C, P, WF, false>();
    };
    auto d_wf = [&]<bool S, bool B, bool C, bool P>() {
      if (w_is_f32) d_rm.template operator()<S, B, C, P, true>();
      else d_rm.template operator()<S, B, C, P, false>();
    };
    auto d_p = [&]<bool S, bool B, bool C>() {
      if (has_split) d_wf.template operator()<S, B, C, true>();
      else d_wf.template operator()<S, B, C, false>();
    };
    auto d_c = [&]<bool S, bool B>() {
      if (has_cache) d_p.template operator()<S, B, true>();
      else d_p.template operator()<S, B, false>();
    };
    auto d_b = [&]<bool S>() {
      if (has_bias) d_c.template operator()<S, true>();
      else d_c.template operator()<S, false>();
    };
    if (silu_activation) d_b.template operator()<true>();
    else d_b.template operator()<false>();
  }
};

}  // namespace sglang
