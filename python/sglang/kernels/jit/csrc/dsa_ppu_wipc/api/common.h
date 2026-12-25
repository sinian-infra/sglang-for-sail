/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/
#pragma once

#include <cutlass/fast_math.h>
#include <cutlass/numeric_types.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>

#include <hggc_bf16.h>
#include <hggc_fp8.hpp>
#include "kerutils/host/host.h"
#include "kerutils/host/hardware_info.h"
#include "fmha_profiling_interface.hpp"

#ifndef C10_CUDA_CHECK
#define C10_CUDA_CHECK(call) CHECK_CUDA(call)
#endif

using __nv_bfloat162 = __ppu_bfloat162;
using __nv_fp8x4_e4m3 = __hg_fp8x4_e4m3;

#ifndef TORCH_CHECK
#define TORCH_CHECK(cond, ...)                                                \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "Assertion failed (%s:%d): %s\n",                 \
                    __FILE__, __LINE__, #cond);                               \
            exit(1);                                                          \
        }                                                                     \
    } while (0)
#endif

static bool use_cross_cut(int num_heads_per_head_k, int batch_size) {
    if (!is_sm89_or_newer()) {
        if (num_heads_per_head_k <= 16) {
            return false;
        } else if (num_heads_per_head_k <= 32) {
            return batch_size >= 8;
        } else if (num_heads_per_head_k <= 64) {
            return batch_size >= 2;
        } else {
            return true;
        }
    } else {
        return true;
    }
}

struct GraphCaptureModeSuspender {
    hggcStreamCaptureMode original_mode;

    explicit GraphCaptureModeSuspender(hggcStreamCaptureMode relaxed_mode = hggcStreamCaptureModeRelaxed) {
        original_mode = relaxed_mode;
        hggcThreadExchangeStreamCaptureMode(&original_mode);
    }

    ~GraphCaptureModeSuspender() {
        hggcThreadExchangeStreamCaptureMode(&original_mode);
    }

    GraphCaptureModeSuspender(const GraphCaptureModeSuspender&) = delete;
    GraphCaptureModeSuspender& operator=(const GraphCaptureModeSuspender&) = delete;
};

static constexpr float LOG_2_E = 1.44269504f;

inline int int64_stride_to_int(int64_t orig_stride) {
    if (orig_stride > std::numeric_limits<int>::max()) {
        fprintf(stderr, "[Sparse TopK Attention] Stride exceeds int32 limit: %lld\n",
                static_cast<long long>(orig_stride));
        exit(1);
    }
    return static_cast<int>(orig_stride);
}

static inline int gcd(int a, int b) {
    while (b != 0) {
        int temp = b;
        b = a % b;
        a = temp;
    }
    return a;
}

static inline int
get_num_sm_parts(
    const int num_heads_per_head_k,
    const int num_heads_k,
    const int batch,
    bool is_sparse_attn
) {
    int block_size_m;
    int dev = get_current_device();
    hggcDeviceProp dprops{};
    CHECK_CUDA(hggcGetDeviceProperties(&dprops, dev));
    int sm_count = dprops.multiProcessorCount;
    int occupancy;
    if (std::string(dprops.name).find("810E") != std::string::npos) {
        sm_count = 20;
    }
    if (is_sparse_attn) {
        block_size_m = 64;
        occupancy = 1;
    } else if (!is_sm89_or_newer()) {
        block_size_m = num_heads_per_head_k > 64 ? 128 : (num_heads_per_head_k <= 32 ? (num_heads_per_head_k + 16 - 1) / 16 * 16: 64);
        occupancy = block_size_m == 8 ? 7 : block_size_m == 16 ? 7 : block_size_m == 32 ? 4 : 1;
    } else {
        block_size_m = num_heads_per_head_k <= 16 ? 16 : num_heads_per_head_k <= 32 ? 32 : ((num_heads_per_head_k % 128 == 0) || (num_heads_per_head_k > 256)) ? 128 : 64;
        occupancy = 1;
    }

    int num_sm_parts = num_heads_per_head_k > 128 && batch < 4 ?
        std::max(1, (occupancy * sm_count) / num_heads_k / cutlass::ceil_div(num_heads_per_head_k, block_size_m)) :
        (occupancy * sm_count) / gcd(cutlass::ceil_div(num_heads_per_head_k, block_size_m) * num_heads_k, occupancy * sm_count);

    num_sm_parts = num_sm_parts <= 320 ? num_sm_parts : ((320 / sm_count) * sm_count);
    return num_sm_parts;
}
