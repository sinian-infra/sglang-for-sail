// SPDX-License-Identifier: Apache-2.0
#include "prefill/sparse/sparse_prefill_wipc.cuh"

namespace flashmla::sparse_prefill::wipc {

template <int Heads>
void launch_d512_wipc(
    int grid, int device, hggcStream_t stream, const WipcParams& wp, bool kv_i64) {
    using Plan = WipcSmemPlan<512, true, false, true, Heads>;
    static_assert(sizeof(Plan) >= sizeof(WipcSmemPlan<512, false, false, false, Heads>));
    static_assert(sizeof(Plan) >= sizeof(WipcSmemPlan<512, true, false, false, Heads>));
    constexpr uint64_t kMaxRowStart = (uint64_t{1} << 32) - 512 * sizeof(InputT);
    const bool short_bf16 = wp.token_positions == nullptr && wp.topk <= 128;
    if (kv_i64 && !short_bf16 && wp.s_kv > 1 && wp.stride_kv_bytes > 0 &&
        uint64_t(wp.stride_kv_bytes) <= kMaxRowStart / uint64_t(wp.s_kv - 1)) {
        kv_i64 = false;
    }
    if (kv_i64) {
        launch_wipc_kernel<&flash_sparse_prefill_fwd_kernel<512, Heads, true>>(
            grid, 512, sizeof(Plan), device, stream, wp);
    } else {
        launch_wipc_kernel<&flash_sparse_prefill_fwd_kernel<512, Heads, false>>(
            grid, 512, sizeof(Plan), device, stream, wp);
    }
}

template void launch_d512_wipc<64>(int, int, hggcStream_t, const WipcParams&, bool);
template void launch_d512_wipc<96>(int, int, hggcStream_t, const WipcParams&, bool);
template void launch_d512_wipc<128>(int, int, hggcStream_t, const WipcParams&, bool);

template <int HEAD_DIM, int H_Q_STATIC, bool KV_I64 = false>
void launch_wipc_sparse(const SparsePrefillParams& params) {
    const int device = get_current_device();
    using Plan = WipcSmemPlan<HEAD_DIM, false, false, false, H_Q_STATIC>;
    const int num_h_tiles =
        (H_Q_STATIC > 0) ? ((H_Q_STATIC + 63) / 64) : ((params.h_q + 63) / 64);
    const int grid_q = int(
        std::min<int64_t>(int64_t(params.s_q) * num_h_tiles, get_num_sm(device)));
    if constexpr (HEAD_DIM == 512 &&
                  (H_Q_STATIC == 64 || H_Q_STATIC == 96 || H_Q_STATIC == 128)) {
        launch_d512_wipc<H_Q_STATIC>(
            grid_q, device, params.stream, make_wipc_sparse_params(params), KV_I64);
    } else {
        launch_wipc_kernel<
            &flash_sparse_prefill_fwd_kernel<HEAD_DIM, H_Q_STATIC, KV_I64>>(
            grid_q, 512, sizeof(Plan), device, params.stream,
            make_wipc_sparse_params(params));
    }
}

template <int HEAD_DIM>
bool try_run_flash_sparse_prefill_fwd_wipc(SparsePrefillParams& params) {
    if (params.s_q == 0) return true;
    if (!can_launch_wipc_sparse<HEAD_DIM>(params)) return false;
    const bool kv_i64 = wipc_kv_needs_i64<HEAD_DIM>(params.s_kv, params.stride_kv_s_kv);
    if (kv_i64) {
        if (params.h_q == 64)       launch_wipc_sparse<HEAD_DIM, 64, true>(params);
        else if (params.h_q == 96)  launch_wipc_sparse<HEAD_DIM, 96, true>(params);
        else if (params.h_q == 128) launch_wipc_sparse<HEAD_DIM, 128, true>(params);
        else                        launch_wipc_sparse<HEAD_DIM, 0, true>(params);
    } else {
        if (params.h_q == 64)       launch_wipc_sparse<HEAD_DIM, 64, false>(params);
        else if (params.h_q == 96)  launch_wipc_sparse<HEAD_DIM, 96, false>(params);
        else if (params.h_q == 128) launch_wipc_sparse<HEAD_DIM, 128, false>(params);
        else                        launch_wipc_sparse<HEAD_DIM, 0, false>(params);
    }
    return true;
}

}  // namespace flashmla::sparse_prefill::wipc

extern "C" int sglang_sail_wipc_sparse_prefill_bf16(
    int s_q,
    int s_kv,
    int h_q,
    int h_kv,
    int d_qk,
    int d_v,
    int topk,
    float sm_scale,
    void* q_ptr,
    void* kv_ptr,
    int* indices_ptr,
    float* attn_sink_ptr,
    int* topk_length_ptr,
    int stride_q_s_q,
    int stride_q_h_q,
    int stride_kv_s_kv,
    int stride_kv_h_kv,
    int stride_indices_s_q,
    int stride_indices_h_kv,
    void* out_ptr,
    void* max_logits_ptr,
    void* lse_ptr,
    void* stream_ptr,
    void* q_pe_ptr,
    int stride_q_pe_s_q,
    int stride_q_pe_h_q) {
    SparsePrefillParams params = {
        s_q,
        s_kv,
        h_q,
        h_kv,
        d_qk,
        d_v,
        topk,
        sm_scale,
        sm_scale * 1.44269504f,
        q_ptr,
        kv_ptr,
        indices_ptr,
        attn_sink_ptr,
        topk_length_ptr,
        stride_q_s_q,
        stride_q_h_q,
        stride_kv_s_kv,
        stride_kv_h_kv,
        stride_indices_s_q,
        stride_indices_h_kv,
        out_ptr,
        max_logits_ptr,
        lse_ptr,
        reinterpret_cast<hggcStream_t>(stream_ptr),
        q_pe_ptr,
        stride_q_pe_s_q,
        stride_q_pe_h_q};
    if (d_qk == 576) {
        return flashmla::sparse_prefill::wipc::try_run_flash_sparse_prefill_fwd_wipc<576>(
                   params)
                   ? 1
                   : 0;
    }
    if (d_qk == 512) {
        return flashmla::sparse_prefill::wipc::try_run_flash_sparse_prefill_fwd_wipc<512>(
                   params)
                   ? 1
                   : 0;
    }
    return 0;
}
