# SPDX-License-Identifier: Apache-2.0
"""Bundled SM89 (ZW-M890P / ppu_15) DeepGEMM JIT kernels for stock containers.

Provides in-tree native ``hgcc`` JIT implementations of:
1. SM-budget-aware ``BufferedBf16Kernel`` (``bf16_buffered_output.cuh``), honoring
   ``deep_gemm.get_num_sms()`` for both full-device prefill BF16 GEMMs and
   side-stream overlapped projections (such as Kimi-K3 MLA ``g_proj``).
2. ``W4A8`` (per-token E4M3 FP8 x group-32 MXFP4) MegaMoE workspace allocation,
   pre-dispatch quantization/staging, and fused dispatch + GEMM1 + local-pool
   FP8 quantization + dynamic-stealing scatter/combine GEMM2.

When an upgraded ``deep_gemm`` wheel already shipping these SM89 capabilities is
installed (or ``SGLANG_SAIL_USE_BUNDLED_JIT=0``), SGLang yields automatically to
the installed ``deep_gemm`` package.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import math
import os
import types
import weakref
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from sglang.kernels.ops.sail_native_hgcc_jit import compile_and_load_hgcc_so
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_sail

logger = logging.getLogger(__name__)

_DG_CSRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "jit",
    "csrc",
    "deepgemm_ppu",
)
_DG_INC_DIR = os.path.join(_DG_CSRC_DIR, "include")

_DG_COMMON_HGCC_FLAGS = (
    "-std=c++17",
    "-DNDEBUG",
    "-DUSE_HGGC",
    "-DUSE_CLANG",
    "-DUSE_ACWRAPPER",
    "-arch=ppu_15",
    "-dopt",
    "3",
    "-O3",
    "-ftemplate-depth=8192",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-x",
    "hg",
    "-Xllvm",
    "-ppu-patch-fence-ppu=false",
    "-Xllvm",
    "-wno-loop-miss-transform",
    "-Xllvm",
    "-ppu-cg-to-kp1=true",
    "-Xllvm",
    "-ppu-fix-uninit=true",
    "-Xllvm",
    "-ppu-simt-branch=false",
)

_DG_BF16_HGCC_FLAGS = _DG_COMMON_HGCC_FLAGS + (
    "-Xllvm",
    "-ppu-pref-mma-reuse=true",
)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align(a: int, b: int) -> int:
    return _ceil_div(a, b) * b


@functools.cache
def is_sail_sm89_m890p() -> bool:
    if not is_sail() or not torch.cuda.is_available():
        return False
    try:
        props = torch.cuda.get_device_properties("cuda")
        return (
            props.major == 8
            and props.minor == 9
            and props.multi_processor_count == 39
            and "ZW-M890P" in str(props.name)
        )
    except Exception:
        return False


@functools.cache
def _stock_deepgemm_has_upgraded_bf16_buffered() -> bool:
    try:
        import deep_gemm

        if getattr(deep_gemm, "supports_sm_budget_bf16_buffered", False):
            return True
        dg_dir = os.path.dirname(os.path.abspath(deep_gemm.__file__))
        hdr = os.path.join(
            dg_dir, "include", "deep_gemm", "impls", "bf16_buffered_output.cuh"
        )
        return os.path.isfile(hdr) and _stock_deepgemm_has_upgraded_w4a8_megamoe()
    except Exception:
        return False


@functools.cache
def _stock_deepgemm_has_upgraded_w4a8_megamoe() -> bool:
    try:
        import deep_gemm

        dg_dir = os.path.dirname(os.path.abspath(deep_gemm.__file__))
        hdr = os.path.join(
            dg_dir, "include", "deep_gemm", "layout", "ppu0015_routed_moe.cuh"
        )
        if not os.path.isfile(hdr):
            return False
        with open(hdr, "r", encoding="utf-8", errors="ignore") as fp:
            text = fp.read()
        return "l2_work_counter" in text and "groups >= 64" in text
    except Exception:
        return False


def is_sail_bundled_bf16_buffered_enabled() -> bool:
    return (
        envs.SGLANG_SAIL_USE_BUNDLED_JIT.get()
        and is_sail_sm89_m890p()
        and not _stock_deepgemm_has_upgraded_bf16_buffered()
    )


def is_sail_bundled_w4a8_megamoe_enabled() -> bool:
    return (
        envs.SGLANG_SAIL_USE_BUNDLED_JIT.get()
        and is_sail_sm89_m890p()
        and not _stock_deepgemm_has_upgraded_w4a8_megamoe()
    )


# ---------------------------------------------------------------------------
# 1. SM-budget-aware BufferedBf16Kernel (dense NT BF16 -> BF16 GEMM)
# ---------------------------------------------------------------------------


@functools.cache
def _load_bf16_buffered_fn(n: int, k: int, stages: int):
    cu_src = f"""
#include <cstdint>
#include <hggc_runtime.h>
#include <deep_gemm/impls/bf16_buffered_output.cuh>

namespace {{
struct RelaxedCaptureGuard {{
  hggcStreamCaptureMode prev{{hggcStreamCaptureModeRelaxed}};
  RelaxedCaptureGuard() {{ hggcThreadExchangeStreamCaptureMode(&prev); }}
  ~RelaxedCaptureGuard() {{ hggcThreadExchangeStreamCaptureMode(&prev); }}
}};
}}  // namespace

using Kernel = deep_gemm::BufferedBf16Kernel<{n}, {k}, {stages}>;

__launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
__global__ void sail_bf16_buffered_kernel(typename Kernel::Params params) {{
  extern __shared__ char smem[];
  params.N = {n};
  params.K = {k};
  params.lda = {k};
  params.ldb = {k};
  params.ldd = {n};
  params.scheduler = {{uint32_t(params.M), {n}, {k}, nullptr}};
  Kernel kernel;
  kernel(params, smem);
}}

extern "C" int sglang_launch_bf16_buffered(
    const void* a_ptr,
    const void* b_ptr,
    void* d_ptr,
    int m,
    int scheduled_cus,
    void* stream_ptr) {{
  constexpr int kSmem = {stages} * 512 * 64 * sizeof(cutlass::bfloat16_t);
  static uint64_t initialized_devs = 0;
  int dev = 0;
  hggcGetDevice(&dev);
  const uint64_t bit = (dev >= 0 && dev < 64) ? (uint64_t(1) << dev) : 0;
  if ((initialized_devs & bit) == 0) {{
    RelaxedCaptureGuard guard;
    if (hggcFuncSetAttribute(
            reinterpret_cast<const void*>(&sail_bf16_buffered_kernel),
            hggcFuncAttributeMaxDynamicSharedMemorySize,
            kSmem) != hggcSuccess) {{
      return -1;
    }}
    initialized_devs |= bit;
  }}
  typename Kernel::Params params{{
      reinterpret_cast<const cutlass::bfloat16_t*>(a_ptr),
      reinterpret_cast<const cutlass::bfloat16_t*>(b_ptr),
      reinterpret_cast<cutlass::bfloat16_t*>(d_ptr),
      m, {n}, {k}, {k}, {k}, {n},
      {{uint32_t(m), {n}, {k}, nullptr}}
  }};
  sail_bf16_buffered_kernel<<<
      scheduled_cus, 512, kSmem, reinterpret_cast<hggcStream_t>(stream_ptr)>>>(params);
  return hggcGetLastError() == hggcSuccess ? 0 : -2;
}}
"""
    mod = compile_and_load_hgcc_so(
        f"sail_bf16_buf_n{n}_k{k}_s{stages}",
        cu_source=cu_src,
        include_dirs=(_DG_INC_DIR,),
        hash_paths=(
            os.path.join(_DG_INC_DIR, "deep_gemm", "impls", "bf16_buffered_output.cuh"),
            os.path.join(
                _DG_INC_DIR, "deep_gemm", "impls", "ppu0015_bf16_gemm_cute_free.cuh"
            ),
            os.path.join(_DG_INC_DIR, "deep_gemm", "cute_free"),
        ),
        extra_flags=_DG_BF16_HGCC_FLAGS,
        with_torch=False,
        use_external_actlize=True,
        use_nvcc_wrapper=False,
    )
    fn = mod.sglang_launch_bf16_buffered
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    return fn


def try_sail_bf16_gemm_buffered(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    if not is_sail_bundled_bf16_buffered_enabled():
        return False
    if (
        lhs.dtype != torch.bfloat16
        or rhs.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or lhs.ndim != 2
        or rhs.ndim != 2
        or out.ndim != 2
        or not lhs.is_contiguous()
        or not rhs.is_contiguous()
        or not out.is_contiguous()
    ):
        return False
    m, k = lhs.shape
    n, k_rhs = rhs.shape
    if k != k_rhs or out.shape != (m, n):
        return False
    if ((lhs.data_ptr() | rhs.data_ptr() | out.data_ptr()) & 15) != 0:
        return False

    import deep_gemm

    scheduled_cus = int(deep_gemm.get_num_sms())
    if scheduled_cus <= 0 or scheduled_cus > 39:
        return False
    if m < 1024 or (n // 256) < 3 or (n % 8) != 0 or k < 192 or (k % 64) != 0:
        return False
    if not (k <= m or (scheduled_cus < 39 and (m % 256) == 0 and k <= 8192)):
        return False
    if (m // 256) * (n // 256) < 2 * scheduled_cus:
        return False

    k_tiles = k // 64
    stages = 3 if (k_tiles % 3 == 0) else (4 if (k_tiles % 4 == 0) else 3)
    fn = _load_bf16_buffered_fn(int(n), int(k), int(stages))
    stream_ptr = torch.cuda.current_stream(lhs.device).cuda_stream
    rc = fn(
        ctypes.c_void_p(lhs.data_ptr()),
        ctypes.c_void_p(rhs.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(m),
        int(scheduled_cus),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(
            f"sglang_launch_bf16_buffered failed with rc={rc} for shape=({m},{n},{k}), cus={scheduled_cus}"
        )
    return True


# ---------------------------------------------------------------------------
# 2. Bundled W4A8 RoutedMoEBuffer & SymmBuffer
# ---------------------------------------------------------------------------


@functools.cache
def _load_w4a8_layout_fn():
    cu_src = """
#include <cstdint>
#include <deep_gemm/layout/ppu0015_routed_moe.cuh>

extern "C" void sglang_query_w4a8_routed_layout(
    uint32_t ranks,
    uint32_t experts,
    uint32_t capacity,
    uint32_t topk,
    uint32_t hidden,
    uint32_t intermediate,
    uint64_t* out_info) {
  deep_gemm::layout::RoutedMoEBuffer b(
      ranks, experts, capacity, topk, hidden, intermediate, true, false);
  out_info[0] = b.get_num_bytes();
  out_info[1] = b.dispatch.routing_bytes;
  out_info[2] = b.dispatch.num_max_pool_tokens;
  out_info[3] = b.input_tokens;
  out_info[4] = b.input_scales;
  out_info[5] = b.topk_idx;
  out_info[6] = b.topk_weights;
  out_info[7] = b.dispatched_tokens;
  out_info[8] = b.dispatched_scales;
  out_info[9] = b.gemm2_metadata;
  out_info[10] = b.packed_routes;
  out_info[11] = b.l2_acts;
  out_info[12] = b.l2_scales;
  out_info[13] = b.bf16_scratch;
  out_info[14] = b.block_info;
  out_info[15] = b.combine;
  out_info[16] = b.peer_offsets;
}
"""
    mod = compile_and_load_hgcc_so(
        "sail_w4a8_routed_layout_helper",
        cu_source=cu_src,
        include_dirs=(_DG_INC_DIR,),
        hash_paths=(os.path.join(_DG_INC_DIR, "deep_gemm", "layout"),),
        extra_flags=_DG_COMMON_HGCC_FLAGS,
        with_torch=False,
        use_external_actlize=True,
        use_nvcc_wrapper=False,
    )
    fn = mod.sglang_query_w4a8_routed_layout
    fn.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    fn.restype = None
    return fn


@functools.cache
def _query_w4a8_layout(
    ranks: int,
    experts: int,
    capacity: int,
    topk: int,
    hidden: int,
    intermediate: int,
) -> Dict[str, int]:
    arr = (ctypes.c_uint64 * 17)()
    fn = _load_w4a8_layout_fn()
    fn(ranks, experts, capacity, topk, hidden, intermediate, arr)
    keys = (
        "num_bytes",
        "routing_bytes",
        "num_max_pool_tokens",
        "input_tokens",
        "input_scales",
        "topk_idx",
        "topk_weights",
        "dispatched_tokens",
        "dispatched_scales",
        "gemm2_metadata",
        "packed_routes",
        "l2_acts",
        "l2_scales",
        "bf16_scratch",
        "block_info",
        "combine",
        "peer_offsets",
    )
    return {k: int(arr[i]) for i, k in enumerate(keys)}


class BundledW4A8SymmBuffer:
    """Drop-in ``SymmBuffer`` compatible workspace for bundled SM89 W4A8 MegaMoE."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        num_shared_experts: int = 0,
        activation: str = "swiglu",
    ) -> None:
        if num_shared_experts != 0:
            raise ValueError("Bundled PPU W4A8 MegaMoE does not fuse shared experts")
        if activation not in ("swiglu", "swiglu_step", "situ", "swiglu_oai"):
            raise ValueError(f"Unsupported MegaMoE activation: {activation}")
        num_ranks = int(group.size())
        rank_idx = int(group.rank())
        capacity = _align(int(num_max_tokens_per_rank), 16)
        if (
            num_ranks <= 0
            or num_ranks > 64
            or num_experts <= 0
            or num_experts % num_ranks != 0
            or (num_experts // num_ranks) > 128
            or num_topk <= 0
            or num_topk > 16
            or hidden <= 0
            or hidden % 256 != 0
            or intermediate_hidden <= 0
            or intermediate_hidden % 128 != 0
        ):
            raise ValueError(
                f"Invalid W4A8 MegaMoE shape: ranks={num_ranks}, experts={num_experts}, "
                f"topk={num_topk}, hidden={hidden}, intermediate={intermediate_hidden}"
            )

        layout = _query_w4a8_layout(
            num_ranks,
            num_experts,
            capacity,
            num_topk,
            hidden,
            intermediate_hidden,
        )
        num_bytes = layout["num_bytes"]

        self.group = group
        self.num_ranks = num_ranks
        self.rank_idx = rank_idx
        self.num_experts = int(num_experts)
        self.num_max_tokens_per_rank = capacity
        self.num_topk = int(num_topk)
        self.hidden = int(hidden)
        self.intermediate_hidden = int(intermediate_hidden)
        self.num_shared_experts = 0
        self.mma_type = "fp8xfp4"
        self.quantization = None
        self.activation = activation
        self.staging_config = (self.num_experts, capacity, self.hidden)
        self._layout = layout

        if num_ranks > 1:
            import torch.distributed._symmetric_memory as symm_mem

            self.buffer = symm_mem.empty(num_bytes, dtype=torch.uint8, device="cuda")
            self.handle = symm_mem.rendezvous(self.buffer, group=group)
        else:
            self.buffer = torch.empty(num_bytes, dtype=torch.uint8, device="cuda")
            self.handle = types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])

        self.buffer.zero_()
        if num_ranks > 1:
            group.barrier()
        torch.cuda.synchronize()

        ptrs = [int(p) for p in self.handle.buffer_ptrs]
        if ptrs[rank_idx] != int(self.buffer.data_ptr()):
            raise RuntimeError("Symmetric memory local pointer mismatch")
        self._ptrs_arr = (ctypes.c_int64 * num_ranks)(*ptrs)

        it_off = layout["input_tokens"]
        isf_off = layout["input_scales"]
        idx_off = layout["topk_idx"]
        w_off = layout["topk_weights"]
        po_off = layout["peer_offsets"]

        self.x = (
            self.buffer[it_off : it_off + capacity * hidden]
            .view(torch.float8_e4m3fn)
            .reshape(capacity, hidden)
        )
        self.x_sf = (
            self.buffer[isf_off : isf_off + capacity * 4]
            .view(torch.float32)
            .reshape(capacity, 1)
        )
        self.topk_idx = (
            self.buffer[idx_off : idx_off + capacity * num_topk * 8]
            .view(torch.int64)
            .reshape(capacity, num_topk)
        )
        self.topk_weights = (
            self.buffer[w_off : w_off + capacity * num_topk * 4]
            .view(torch.float32)
            .reshape(capacity, num_topk)
        )
        peer_offsets_view = self.buffer[po_off : po_off + num_ranks * 8].view(
            torch.int64
        )
        peer_offsets_host = torch.tensor(
            [ptrs[r] - ptrs[rank_idx] for r in range(num_ranks)],
            dtype=torch.int64,
            device=self.buffer.device,
        )
        peer_offsets_view.copy_(peer_offsets_host)
        torch.cuda.synchronize()
        if num_ranks > 1:
            group.barrier()
        self.x._mega_moe_buffer = weakref.ref(self)

    def _check_live(self) -> None:
        if self.buffer is None or self.handle is None or self.group is None:
            raise ValueError("BundledW4A8SymmBuffer has been destroyed")

    def destroy(self) -> None:
        if self.buffer is None:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SymmBuffer cannot be destroyed during graph capture")
        self.handle = self.buffer = self.group = None
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None


def is_bundled_w4a8_symm_buffer(buf: object) -> bool:
    return isinstance(buf, BundledW4A8SymmBuffer)


def get_bundled_w4a8_symm_buffer(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int = 0,
    activation: str = "swiglu",
) -> BundledW4A8SymmBuffer:
    return BundledW4A8SymmBuffer(
        group=group,
        num_experts=num_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
        num_shared_experts=num_shared_experts,
        activation=activation,
    )


# ---------------------------------------------------------------------------
# 3. Bundled W4A8 MegaMoE Pre-Dispatch
# ---------------------------------------------------------------------------


@functools.cache
def _load_w4a8_pre_dispatch_fn(hidden: int, num_topk: int, int32_indices: bool):
    idx_cpp = "int32_t" if int32_indices else "int64_t"
    cu_src = f"""
#include <cstdint>
#include <hggc_runtime.h>
#include <deep_gemm/impls/ppu0015_fp8_channelwise_mega_moe_pre_dispatch.cuh>

extern "C" int sglang_launch_w4a8_pre_dispatch(
    void* hidden_states,
    const void* topk_ids,
    void* topk_weights,
    void* input_token,
    void* input_scale,
    void* input_topk_idx,
    void* input_topk_weights,
    int num_tokens,
    int capacity,
    int num_sms,
    void* stream_ptr) {{
  using TopkIndex = {idx_cpp};
  const int rem = (capacity - num_tokens) * {num_topk};
  int tail_blocks = rem > 0 ? (rem + 255) / 256 : 0;
  if (tail_blocks > num_sms) tail_blocks = num_sms;
  const int grid = num_tokens + tail_blocks;
  if (grid <= 0) return 0;
  deep_gemm::mega_moe::fp8_channelwise::ppu0015_fp8_channelwise_mega_moe_pre_dispatch<
      {hidden}, {num_topk}, TopkIndex>
      <<<grid, 256, 0, reinterpret_cast<hggcStream_t>(stream_ptr)>>>(
          reinterpret_cast<__ppu_bfloat16*>(hidden_states),
          reinterpret_cast<const TopkIndex*>(topk_ids),
          reinterpret_cast<float*>(topk_weights),
          reinterpret_cast<uint8_t*>(input_token),
          reinterpret_cast<float*>(input_scale),
          reinterpret_cast<int64_t*>(input_topk_idx),
          reinterpret_cast<float*>(input_topk_weights),
          num_tokens,
          capacity);
  return hggcGetLastError() == hggcSuccess ? 0 : -1;
}}
"""
    mod = compile_and_load_hgcc_so(
        f"sail_w4a8_predisp_h{hidden}_k{num_topk}_{'i32' if int32_indices else 'i64'}",
        cu_source=cu_src,
        include_dirs=(_DG_INC_DIR,),
        hash_paths=(
            os.path.join(
                _DG_INC_DIR,
                "deep_gemm",
                "impls",
                "ppu0015_fp8_channelwise_mega_moe_pre_dispatch.cuh",
            ),
            os.path.join(
                _DG_INC_DIR, "deep_gemm", "impls", "ppu0010_mega_moe_io.cuh"
            ),
        ),
        extra_flags=_DG_COMMON_HGCC_FLAGS,
        with_torch=False,
        use_external_actlize=True,
        use_nvcc_wrapper=False,
    )
    fn = mod.sglang_launch_w4a8_pre_dispatch
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    return fn


def sail_w4a8_mega_moe_pre_dispatch(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    buf_x: torch.Tensor,
    buf_x_sf: torch.Tensor,
    buf_topk_idx: torch.Tensor,
    buf_topk_weights: torch.Tensor,
    num_tokens: int,
) -> None:
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        x = x.to(torch.bfloat16).contiguous()
    if topk_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"topk_idx must be int32 or int64, got {topk_idx.dtype}")
    if not topk_idx.is_contiguous():
        topk_idx = topk_idx.contiguous()
    if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
        topk_weights = topk_weights.to(torch.float32).contiguous()

    capacity, hidden = buf_x.shape
    num_topk = buf_topk_idx.shape[1]
    if num_tokens < 0 or num_tokens > capacity:
        raise ValueError(
            f"num_tokens={num_tokens} out of bounds for capacity={capacity}"
        )

    import deep_gemm

    num_sms = int(deep_gemm.get_num_sms())
    fn = _load_w4a8_pre_dispatch_fn(
        int(hidden), int(num_topk), topk_idx.dtype == torch.int32
    )
    stream_ptr = torch.cuda.current_stream(buf_x.device).cuda_stream
    rc = fn(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(topk_idx.data_ptr()),
        ctypes.c_void_p(topk_weights.data_ptr()),
        ctypes.c_void_p(buf_x.data_ptr()),
        ctypes.c_void_p(buf_x_sf.data_ptr()),
        ctypes.c_void_p(buf_topk_idx.data_ptr()),
        ctypes.c_void_p(buf_topk_weights.data_ptr()),
        int(num_tokens),
        int(capacity),
        int(num_sms),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"sglang_launch_w4a8_pre_dispatch failed with rc={rc}")


# ---------------------------------------------------------------------------
# 4. Bundled W4A8 MegaMoE Heuristics & Fused Compute Pipeline
# ---------------------------------------------------------------------------

_ACT_NAME_TO_ENUM = {
    "swiglu": 0,
    "situ": 1,
    "swiglu_step": 2,
    "swiglu_oai": 3,
}

# Exact mirror of deep_gemm::mega::select_tuning for Precision::W4A8
# (csrc/jit_kernels/heuristics/ppu0015/mega_moe_tuning.hpp:101-124).
_W4A8_TUNING_ENTRIES = (
    (
        8,
        896,
        16,
        3584,
        3072,
        "situ",
        True,
        (
            (4, (16, 256, 128, 16, 64, 2), None, (16, 256, 128, 16, 64, 2)),
            (8, (16, 256, 128, 16, 64, 2), None, (16, 256, 128, 16, 64, 3)),
            (64, (16, 256, 128, 16, 64, 2), None, (16, 256, 128, 16, 64, 2)),
            (128, (32, 512, 128, 32, 64, 3), None, (32, 256, 128, 32, 64, 3)),
            (256, None, None, None),
            (512, (96, 256, 128, 96, 32, 3), None, (96, 256, 128, 96, 32, 3)),
            (768, (128, 256, 128, 128, 32, 3), None, (128, 256, 128, 128, 32, 3)),
            (1024, (128, 256, 128, 128, 32, 3), None, (144, 256, 128, 144, 32, 3)),
            (2048, (160, 256, 128, 160, 32, 3), None, (160, 256, 128, 160, 32, 3)),
        ),
    ),
    (
        16,
        896,
        16,
        3584,
        3072,
        "situ",
        False,
        ((32, (16, 256, 128, 16, 64, 2), None, (16, 256, 128, 16, 64, 2)),),
    ),
    (
        16,
        896,
        16,
        3584,
        3072,
        "situ",
        True,
        (
            (16, (16, 1024, 128, 16, 64, 3), None, (16, 512, 128, 16, 64, 3)),
            (64, (32, 1024, 128, 32, 64, 3), None, (32, 512, 128, 32, 64, 3)),
            (4096, (64, 1024, 128, 64, 64, 3), None, (64, 512, 128, 64, 64, 3)),
        ),
    ),
    (
        32,
        896,
        16,
        3584,
        3072,
        "situ",
        True,
        (
            (8, (16, 512, 128, 16, 64, 2), 12, (16, 256, 128, 16, 64, 2)),
            (16, (16, 512, 128, 16, 64, 3), None, (16, 256, 128, 16, 64, 2)),
            (32, (32, 512, 128, 32, 64, 3), 12, (32, 256, 128, 32, 64, 3)),
            (64, (64, 1024, 128, 64, 64, 3), 12, (64, 256, 128, 64, 64, 2)),
            (128, (64, 512, 128, 64, 64, 2), 12, (64, 512, 128, 64, 64, 3)),
            (4096, (64, 1024, 128, 64, 64, 3), None, (64, 512, 128, 64, 64, 3)),
        ),
    ),
)


def _select_w4a8_tuning(
    ranks: int,
    experts: int,
    topk: int,
    hidden: int,
    intermediate: int,
    tokens: int,
    activation: str,
):
    for (
        e_ranks,
        e_experts,
        e_topk,
        e_hidden,
        e_inter,
        e_act,
        buckets,
        cases,
    ) in _W4A8_TUNING_ENTRIES:
        if (
            ranks == e_ranks
            and experts == e_experts
            and topk == e_topk
            and hidden == e_hidden
            and intermediate == e_inter
            and activation == e_act
        ):
            for c_tok, g1_tile, g1_pulls, g2_tile in cases:
                if tokens == c_tok or (buckets and tokens <= c_tok):
                    return g1_tile, g1_pulls, g2_tile
    return None, None, None


def _uses_ring_a(warp_m: int) -> bool:
    return 80 <= warp_m <= 192 and (warp_m % 16) == 0


def _w4a8_num_threads(tile: Tuple[int, ...]) -> int:
    _, bm, bn, _, wm, wn, _, _, _ = tile
    return (bm // wm) * (bn // wn) * 32


def _w4a8_smem_size(tile: Tuple[int, ...], k: int) -> int:
    _, bm, bn, bk, wm, wn, _, stages, n_expand = tile
    threads = _w4a8_num_threads(tile)
    copy_rows = threads // min(threads, min(bk, 128) // 16)
    a_rows = _align(bm, copy_rows) if _uses_ring_a(wm) else bm
    resident_a = n_expand > 1 and wm == 64 and k <= 384
    a_slots = max(stages, k // bk) if resident_a else stages
    mainloop = a_rows * bk * a_slots + bn * (bk // 2 + bk // 32) * stages
    bytes_ = mainloop
    if _uses_ring_a(wm):
        bytes_ = _align(bytes_, 128) + _align(2 * bm * 4, 128)
    return int(bytes_)


def _w4a8_scatter_smem_size(tile: Tuple[int, ...], k: int) -> int:
    bm = tile[1]
    bn = tile[2]
    scratch = bm * (bn // 2 + 4) * 4
    return max(_w4a8_smem_size(tile, k), scratch)


def _w4a8_fits_strategy(
    tile: Tuple[int, ...], k: int, max_threads_per_block: int, max_smem_optin: int
) -> bool:
    return (
        _w4a8_num_threads(tile) <= max_threads_per_block
        and _w4a8_smem_size(tile, k) <= max_smem_optin
    )


def _w4a8_default_tile(
    expected_m: int,
    n: int,
    k: int,
    groups: int,
    num_sms: int,
    max_threads_per_block: int,
    max_smem_optin: int,
    min_block_n: int = 256,
    allow_n_expansion: bool = False,
) -> Tuple[int, ...]:
    bm = 16
    while bm < expected_m and bm < 64:
        bm *= 2
    bn = 256 if n >= 256 else (128 if n >= 128 else 64)
    stages = 2
    n_expand = 1
    if allow_n_expansion and k <= 512 and k % 128 == 0:
        for cand in (4, 3, 2):
            if n % (bn * cand) == 0:
                n_expand = cand
                break
    c = (num_sms, bm, bn, 128, bm, 64, 128, stages, n_expand)
    if expected_m <= 256 and groups <= 1024 and n >= 128 and k >= 512 and k % 128 == 0:
        underfilled = groups * _ceil_div(n, bn) < num_sms
        cand_bn = max(128, min_block_n) if bm == 32 else bn
        cand_wn = 32 if (bm == 32 or (bm == 16 and underfilled)) else 64
        cand = (num_sms, bm, cand_bn, 128, bm, cand_wn, 128, 2, 1)
        if _w4a8_fits_strategy(cand, k, max_threads_per_block, max_smem_optin):
            c = cand
    return c


def _w4a8_default_wide_config(expected_m: int, num_sms: int) -> Tuple[int, ...]:
    max_m = 192
    if expected_m * 10 <= max_m * 9:
        required = _ceil_div(expected_m * 10, 9)
        bm = max(80, _align(required, 16))
    elif expected_m + 16 <= max_m:
        bm = max_m
    else:
        blocks = max(2, _ceil_div(expected_m * 10, 160 * 9))
        required = _ceil_div(expected_m * 10, blocks * 9)
        bm = min(160, max(80, _align(required, 16)))
    return (num_sms, bm, 256, 128, bm, 32, 128, 2, 1)


def _w4a8_wide_tile_eligible(
    groups: int,
    m: int,
    n: int,
    k: int,
    num_sms: int,
    max_threads_per_block: int,
    max_smem_optin: int,
) -> bool:
    if groups < 1 or groups > 1024 or n < 256 or n % 256 != 0 or k < 512 or k % 128 != 0:
        return False
    expected_m = _ceil_div(m, groups)
    if expected_m < 65:
        return False
    tile = _w4a8_default_wide_config(expected_m, num_sms)
    tasks = _ceil_div(m, tile[1]) * (n // 256)
    if tasks < num_sms:
        return False
    return _w4a8_fits_strategy(tile, k, max_threads_per_block, max_smem_optin)


def _w4a8_resolve_fragment(tile: Tuple[int, ...], n: int, k: int) -> str:
    _, bm, bn, bk, wm, wn, wk, stages, n_expand = tile
    if _uses_ring_a(wm):
        return "RollingK32"
    rolling = (
        bm in (16, 32)
        and bm == wm
        and wn == 32
        and bn in (128, 256)
        and bk == 128
        and wk == 128
        and stages == 2
        and n_expand == 1
        and n >= 128
        and k >= 512
        and k % 128 == 0
    )
    return "RollingK32" if rolling else "FullK"


def _w4a8_gemm_config(
    expected: int,
    n: int,
    k: int,
    groups: int,
    tile_override: Optional[Tuple[int, ...]],
    scatter: bool,
    num_sms: int,
    max_threads_per_block: int,
    max_threads_per_sm: int,
    smem_per_sm: int,
    max_smem_optin: int,
) -> Tuple[Tuple[int, ...], str]:
    c = _w4a8_default_tile(
        expected,
        n,
        k,
        groups,
        num_sms,
        max_threads_per_block,
        max_smem_optin,
        256,
        False,
    )
    if (
        tile_override is None
        and expected <= (2147483647 // groups)
        and _w4a8_wide_tile_eligible(
            groups,
            expected * groups,
            n,
            k,
            num_sms,
            max_threads_per_block,
            max_smem_optin,
        )
    ):
        c = _w4a8_default_wide_config(expected, num_sms)
    if tile_override is None and scatter and c[1] == 32 and c[5] == 32:
        cand = (c[0], c[1], c[2], c[3], c[4], 64, c[6], 3, c[8])
        if (
            _w4a8_fits_strategy(cand, k, max_threads_per_block, max_smem_optin)
            and _w4a8_num_threads(cand) <= max_threads_per_sm // 4
            and _w4a8_scatter_smem_size(cand, k) <= smem_per_sm // 4
        ):
            c = cand
    multi_expert_long_k = (
        groups >= 16 and k >= 2048 and expected * 4 >= c[1] * 3
    )
    if (
        tile_override is None
        and c[7] == 2
        and c[1] >= 128
        and _uses_ring_a(c[4])
        and (multi_expert_long_k or expected * 4 >= c[1] * 7)
        and expected <= 2 * c[1]
    ):
        cand = (c[0], c[1], c[2], c[3], c[4], c[5], c[6], 3, c[8])
        smem = (
            _w4a8_scatter_smem_size(cand, k) if scatter else _w4a8_smem_size(cand, k)
        )
        if (
            _w4a8_fits_strategy(cand, k, max_threads_per_block, max_smem_optin)
            and smem <= smem_per_sm // 2
            and _w4a8_num_threads(cand) <= max_threads_per_sm // 2
        ):
            c = cand
    if tile_override is not None:
        bm, bn, bk, wm, wn, stages = tile_override
        c = (num_sms, bm, bn, bk, wm, wn, bk, stages, 1)
    if tile_override is None and not scatter and c[1] == 192:
        c = (c[0], 176, c[2], c[3], 176, c[5], c[6], c[7], 1)
    c = (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], 1)
    frag = _w4a8_resolve_fragment(c, n, k)
    return c, frag


def _select_w4a8_reduce_config(
    tokens: int, hidden: int, cta_threads: int, num_sms: int
) -> Tuple[int, int]:
    col_splits = 1
    group_threads = 0
    parts = (hidden - 1) // (8 * cta_threads) + 1
    if tokens <= 128 and hidden % parts == 0 and (hidden // parts) % 256 == 0:
        col_splits = parts
    if (
        cta_threads > 128
        and cta_threads % 128 == 0
        and tokens * col_splits >= num_sms * (cta_threads // 128)
    ):
        group_threads = 128
    if tokens <= 128 and col_splits == 1:
        first = _ceil_div(hidden, 8 * cta_threads)
        for cand in range(first, hidden // 256 + 1):
            if hidden % cand == 0 and (hidden // cand) % 256 == 0:
                col_splits = cand
                break
        if (
            cta_threads > 128
            and cta_threads % 128 == 0
            and tokens * col_splits >= num_sms * (cta_threads // 128)
        ):
            group_threads = 128
    return col_splits, group_threads


@functools.cache
def _plan_w4a8_megamoe(
    ranks: int,
    experts: int,
    topk: int,
    hidden: int,
    intermediate: int,
    capacity: int,
    tokens: int,
    activation: str,
    fast_math: bool,
    num_sms: int,
    mp_count: int,
    max_threads_per_block: int,
    max_threads_per_sm: int,
    smem_per_sm: int,
    max_smem_optin: int,
) -> dict:
    groups = experts // ranks
    owner_capacity = ranks * capacity
    expected = max(1, min(owner_capacity, (tokens * topk) // groups + 1))
    g1_tile_ov, g1_pulls_ov, g2_tile_ov = _select_w4a8_tuning(
        ranks, experts, topk, hidden, intermediate, tokens, activation
    )

    n1 = 2 * intermediate
    spec1_tile, spec1_frag = _w4a8_gemm_config(
        expected,
        n1,
        hidden,
        groups,
        g1_tile_ov,
        False,
        num_sms,
        max_threads_per_block,
        max_threads_per_sm,
        smem_per_sm,
        max_smem_optin,
    )

    def l1_storage(t: Tuple[int, ...]) -> int:
        pull = (_w4a8_num_threads(t) // 32) * hidden + _align(experts * 4, 16)
        return max(_w4a8_smem_size(t, hidden), pull)

    def l1_residency(t: Tuple[int, ...]) -> int:
        return min(
            8,
            max_threads_per_sm // _w4a8_num_threads(t),
            smem_per_sm // l1_storage(t),
        )

    narrow_pull_teams = 3
    narrow_pull_group = 0
    if (
        g1_tile_ov is None
        and g1_pulls_ov is None
        and spec1_tile[1] == 32
        and spec1_tile[5] == 32
        and groups >= narrow_pull_teams
    ):
        cand = (
            spec1_tile[0],
            spec1_tile[1],
            128,
            spec1_tile[3],
            spec1_tile[4],
            spec1_tile[5],
            spec1_tile[6],
            spec1_tile[7],
            spec1_tile[8],
        )
        warps = _w4a8_num_threads(cand) // 32
        grp = _ceil_div((3 * cand[1]) // 4, warps)
        pulls = narrow_pull_teams * grp
        if (
            num_sms > pulls
            and num_sms * l1_residency(cand) >= 4 * pulls
            and l1_storage(cand) <= max_smem_optin
        ):
            spec1_tile = cand
            narrow_pull_group = grp

    if (
        g1_tile_ov is None
        and spec1_tile[1] == 16
        and spec1_tile[5] == 64
        and hidden >= 512
        and n1 % 384 == 0
        and groups * (n1 // 384) >= num_sms * 4
    ):
        cand = (
            spec1_tile[0],
            spec1_tile[1],
            384,
            spec1_tile[3],
            spec1_tile[4],
            spec1_tile[5],
            spec1_tile[6],
            spec1_tile[7],
            spec1_tile[8],
        )
        if l1_storage(cand) <= max_smem_optin and (
            l1_residency(cand) * _w4a8_num_threads(cand)
            >= l1_residency(spec1_tile) * _w4a8_num_threads(spec1_tile)
        ):
            spec1_tile = cand

    _, l1_bm, l1_bn, l1_bk, l1_wm, l1_wn, _, l1_stages, _ = spec1_tile
    l1_threads = _w4a8_num_threads(spec1_tile)
    l1_smem = l1_storage(spec1_tile)
    l1_resident = l1_residency(spec1_tile)
    num_ctas = num_sms * l1_resident

    work_batch = 1
    batch_decode = False
    small_full = (
        l1_bm == 16
        and l1_wn == 64
        and l1_stages == 2
        and spec1_frag == "FullK"
        and hidden >= 512
    )
    if small_full:
        warps = l1_threads // 32
        max_pulls = min(num_ctas, mp_count) - 1
        grp = min(max_pulls, _ceil_div(min(expected, l1_bm), warps))
        m_blocks = groups * _ceil_div(expected, l1_bm)
        budget = max(grp, min(max_pulls, num_sms, num_ctas // 4))
        teams = max(1, min(m_blocks, budget // grp))
        pull_group_size = grp
        pull_ctas = g1_pulls_ov if g1_pulls_ov is not None else (teams * grp)
        batch_decode = True
        n_tiles = n1 // l1_bn
        jobs = m_blocks * n_tiles
        waves = _ceil_div(jobs, num_ctas)
        if (
            n_tiles % 2 == 0
            and waves % 2 == 0
            and jobs >= (num_ctas - pull_ctas) * 2
        ):
            work_batch = 2
    elif narrow_pull_group > 0:
        pull_group_size = narrow_pull_group
        pull_ctas = narrow_pull_teams * narrow_pull_group
    else:
        max_teams = 3
        pull_ctas = (
            g1_pulls_ov if g1_pulls_ov is not None else min(6, num_ctas - 1)
        )
        one_batch = min(expected, l1_bm) <= (l1_threads // 32)
        needs_more_blocks = (max_teams * _ceil_div(n1, l1_bn)) < (num_ctas - pull_ctas)
        if pull_ctas >= max_teams and pull_ctas % max_teams == 0:
            pull_group_size = (
                1 if (one_batch and needs_more_blocks) else (pull_ctas // max_teams)
            )
        else:
            pull_group_size = 1

        if g1_pulls_ov is None:
            full_k_m64 = (
                l1_bm == 64
                and l1_wm == 64
                and l1_wn == 64
                and l1_stages == 2
                and spec1_frag == "FullK"
                and hidden >= 512
            )
            rolling_k = (
                _uses_ring_a(l1_wm)
                and spec1_frag == "RollingK32"
                and expected * 4 >= l1_bm * 3
            )
            if full_k_m64 or rolling_k:
                m_blocks = groups * _ceil_div(expected, l1_bm)
                jobs = m_blocks * (n1 // l1_bn)
                teams = min(max_teams, num_ctas - 1, m_blocks)
                long_queue = rolling_k and jobs > num_ctas * 6
                divisor = 4 if full_k_m64 else (6 if long_queue else 3)
                budget = min(num_sms - 1, num_ctas // divisor)
                if not (
                    rolling_k
                    and (
                        teams < max_teams
                        or budget < 2 * teams
                        or (g1_tile_ov is not None and not long_queue)
                    )
                ):
                    warps = l1_threads // 32
                    if long_queue:
                        batches = 4
                    elif rolling_k and (
                        l1_bm >= 128 or expected > l1_bm or jobs > num_ctas * 4
                    ):
                        batches = 2
                    else:
                        batches = 1
                    pull_group_size = min(
                        _ceil_div(min(expected, l1_bm), warps * batches),
                        max(1, budget // teams),
                    )
                    pull_ctas = teams * pull_group_size

    spec2_tile, spec2_frag = _w4a8_gemm_config(
        expected,
        hidden,
        intermediate,
        groups,
        g2_tile_ov,
        True,
        num_sms,
        max_threads_per_block,
        max_threads_per_sm,
        smem_per_sm,
        max_smem_optin,
    )
    _, l2_bm, l2_bn, _, l2_wm, l2_wn, _, l2_stages, _ = spec2_tile
    l2_threads = _w4a8_num_threads(spec2_tile)
    l2_smem = _w4a8_scatter_smem_size(spec2_tile, intermediate)
    l2_a_load = "Ring2" if _uses_ring_a(l2_wm) else "Bulk"
    if (l2_bm >= 128 and spec2_frag == "RollingK32") or (
        g2_tile_ov is None and l2_bm == 112 and l2_stages == 2 and expected > l2_bm
    ):
        l2_a_load = "Ring3"

    meta_block_m = l2_bm if groups >= 64 else 0
    meta_valid_rows = "true" if groups >= 64 else "true"
    col_splits, group_threads = _select_w4a8_reduce_config(
        tokens, hidden, l2_threads, num_sms
    )
    l1_a_load = "Ring2" if _uses_ring_a(l1_wm) else "Bulk"
    min_blocks = max(1, num_ctas // num_sms) if batch_decode else 1

    return {
        "ranks": ranks,
        "experts": experts,
        "groups": groups,
        "topk": topk,
        "hidden": hidden,
        "intermediate": intermediate,
        "capacity": capacity,
        "fast_math": int(bool(fast_math)),
        "act_enum": _ACT_NAME_TO_ENUM[activation],
        "num_sms": num_sms,
        "l1_bm": l1_bm,
        "l1_bn": l1_bn,
        "l1_wm": l1_wm,
        "l1_wn": l1_wn,
        "l1_stages": l1_stages,
        "l1_frag": spec1_frag,
        "l1_a_load": l1_a_load,
        "l1_threads": l1_threads,
        "l1_smem": l1_smem,
        "l1_num_ctas": num_ctas,
        "pull_ctas": pull_ctas,
        "pull_group_size": pull_group_size,
        "meta_block_m": meta_block_m,
        "meta_valid_rows": meta_valid_rows,
        "work_batch": work_batch,
        "batch_decode": int(batch_decode),
        "min_blocks": min_blocks,
        "l2_bm": l2_bm,
        "l2_bn": l2_bn,
        "l2_wm": l2_wm,
        "l2_wn": l2_wn,
        "l2_stages": l2_stages,
        "l2_frag": spec2_frag,
        "l2_a_load": l2_a_load,
        "l2_threads": l2_threads,
        "l2_smem": l2_smem,
        "col_splits": col_splits,
        "group_threads": group_threads,
    }


@functools.cache
def _load_w4a8_megamoe_compute_fn(plan_items: Tuple[Tuple[str, object], ...]):
    p = dict(plan_items)
    layout = _query_w4a8_layout(
        int(p["ranks"]),
        int(p["experts"]),
        int(p["capacity"]),
        int(p["topk"]),
        int(p["hidden"]),
        int(p["intermediate"]),
    )
    n1 = 2 * int(p["intermediate"])
    cu_src = f"""
#define DG_MOE_FAST_MATH {p['fast_math']}
#include <algorithm>
#include <cstdint>
#include <vector>
#include <hggc_runtime.h>
#include <deep_gemm/impls/ppu0015_fp8_fp4_mega_moe.cuh>

namespace {{
struct RelaxedCaptureGuard {{
  hggcStreamCaptureMode prev{{hggcStreamCaptureModeRelaxed}};
  RelaxedCaptureGuard() {{ hggcThreadExchangeStreamCaptureMode(&prev); }}
  ~RelaxedCaptureGuard() {{ hggcThreadExchangeStreamCaptureMode(&prev); }}
}};
}}  // namespace

using Builder1 = deep_gemm::MegaMoEFp8Fp4Gemm1Kernel<
    {p['l1_bm']}, {p['l1_bn']}, {p['hidden']}, {p['l1_wm']}, {p['l1_wn']},
    {p['l1_stages']}, deep_gemm::GatedActivation({p['act_enum']}),
    deep_gemm::w4fa8::FragmentPolicy::{p['l1_frag']},
    deep_gemm::w4fa8::ALoadPolicy::{p['l1_a_load']},
    {p['experts']}, {p['l1_threads']}, {p['ranks']}, {p['groups']}, {p['topk']},
    {n1}, {p['pull_ctas']}, {p['pull_group_size']},
    {p['meta_block_m']}, {p['meta_valid_rows']},
    {layout['topk_idx']}ULL, {layout['input_tokens']}ULL,
    {layout['input_scales']}ULL, {layout['dispatched_tokens']}ULL,
    {layout['dispatched_scales']}ULL, {layout['gemm2_metadata']}ULL,
    {p['capacity']}, {layout['routing_bytes']}ULL,
    {p['work_batch']}, {p['batch_decode']}, {p['min_blocks']}>;

static_assert(Builder1::shared_memory_bytes() == {p['l1_smem']},
              "W4A8 L1 shared storage mismatch");

using Builder2 = deep_gemm::MegaMoEFp8Fp4Gemm2Kernel<
    {p['hidden']}, {p['intermediate']}, {p['l2_bm']}, {p['l2_bn']},
    {p['l2_wm']}, {p['l2_wn']}, {p['groups']}, {p['l2_stages']},
    deep_gemm::w4fa8::FragmentPolicy::{p['l2_frag']},
    deep_gemm::w4fa8::ALoadPolicy::{p['l2_a_load']},
    {p['l2_threads']}, {p['ranks']}>;

static_assert(Builder2::shared_memory_bytes() == {p['l2_smem']},
              "W4A8 L2 shared storage mismatch");

extern "C" int sglang_run_w4a8_mega_moe(
    uint8_t* base,
    const int64_t* sym_ptrs,
    int rank_idx,
    int num_tokens,
    void* y_ptr,
    const uint8_t* w1,
    const uint8_t* s1,
    float inv1,
    const uint8_t* rw1,
    const uint8_t* rs1,
    float rinv1,
    const uint8_t* w2,
    const uint8_t* s2,
    float inv2,
    const uint8_t* rw2,
    const uint8_t* rs2,
    float rinv2,
    int masters,
    float activation_clamp,
    float activation_alpha,
    float situ_beta,
    float situ_linear_beta,
    int32_t* recv_stats,
    int mp_count,
    void* stream_ptr) {{
  constexpr int kL1Threads = {p['l1_threads']};
  constexpr int kL1Smem = {p['l1_smem']};
  constexpr int kL1RequestedCtas = {p['l1_num_ctas']};
  constexpr int kPullCtas = {p['pull_ctas']};
  constexpr int kL2Threads = {p['l2_threads']};
  constexpr int kL2Smem = {p['l2_smem']};
  constexpr int kNumSms = {p['num_sms']};
  constexpr int kGroups = {p['groups']};
  constexpr int kIntermediate = {p['intermediate']};
  constexpr int kNumExperts = {p['experts']};
  constexpr int kTopK = {p['topk']};
  constexpr int kCapacity = {p['capacity']};
  constexpr int kColSplits = {p['col_splits']};
  constexpr int kGroupThreads = {p['group_threads']};

  const auto k1_fn = reinterpret_cast<const void*>(
      &deep_gemm::ppu0015_fp8_fp4_mega_moe_l1<Builder1>);
  const auto k2_fn = reinterpret_cast<const void*>(
      &deep_gemm::ppu0015_fp8_fp4_mega_moe_l2<Builder2, kTopK, kColSplits, kGroupThreads>);

  static uint64_t init_devs = 0;
  static int cached_occ1[64] = {{}};
  static int cached_occ2[64] = {{}};
  int dev = 0;
  hggcGetDevice(&dev);
  if (dev < 0 || dev >= 64) return -1;
  const uint64_t bit = uint64_t(1) << dev;
  if ((init_devs & bit) == 0) {{
    RelaxedCaptureGuard guard;
    if (kL1Smem > 0 &&
        hggcFuncSetAttribute(k1_fn, hggcFuncAttributeMaxDynamicSharedMemorySize, kL1Smem) != hggcSuccess)
      return -2;
    if (kL2Smem > 0 &&
        hggcFuncSetAttribute(k2_fn, hggcFuncAttributeMaxDynamicSharedMemorySize, kL2Smem) != hggcSuccess)
      return -3;
    int occ1 = 0, occ2 = 0;
    if (hggcOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, k1_fn, kL1Threads, kL1Smem) != hggcSuccess || occ1 <= 0)
      return -4;
    if (hggcOccupancyMaxActiveBlocksPerMultiprocessor(&occ2, k2_fn, kL2Threads, kL2Smem) != hggcSuccess || occ2 <= 0)
      return -5;
    cached_occ1[dev] = occ1;
    cached_occ2[dev] = occ2;
    init_devs |= bit;
  }}

  const int grid1 = std::min(kL1RequestedCtas, mp_count * cached_occ1[dev]);
  if (grid1 <= kPullCtas) return -6;
  const int grid2 = kNumSms * std::min(8, cached_occ2[dev]);

  std::vector<int64_t> ptr_vec(sym_ptrs, sym_ptrs + {p['ranks']});
  deep_gemm::layout::SymBuffer<> sb(ptr_vec, static_cast<uint32_t>(rank_idx));
  hggcStream_t stream = reinterpret_cast<hggcStream_t>(stream_ptr);

  // 1. Fused Dispatch + GEMM1 + Activation
  deep_gemm::ppu0015_fp8_fp4_mega_moe_l1<Builder1>
      <<<grid1, kL1Threads, kL1Smem, stream>>>(
          sb,
          num_tokens,
          w1, s1, inv1,
          rw1, rs1, rinv1,
          masters,
          reinterpret_cast<__ppu_bfloat16*>(base + {layout['bf16_scratch']}ULL),
          activation_clamp,
          activation_alpha,
          situ_beta,
          situ_linear_beta,
          reinterpret_cast<uint4*>(base + {layout['block_info']}ULL));

  // 2. Local-pool BF16 -> per-row E4M3 FP8 quantization
  deep_gemm::mega_moe::fp8_channelwise::ppu0015_fp8_mega_moe_quantize_local_pool<
      kGroups, kIntermediate, 128, {layout['gemm2_metadata']}ULL>
      <<<kNumSms * 4, 128, 0, stream>>>(
          sb.base,
          reinterpret_cast<const __ppu_bfloat16*>(base + {layout['bf16_scratch']}ULL),
          reinterpret_cast<cutlass::float_e4m3_t*>(base + {layout['l2_acts']}ULL),
          reinterpret_cast<float*>(base + {layout['l2_scales']}ULL));

  // 3. Optional EPLB receive stats update
  deep_gemm::layout::Gemm2Metadata meta(base + {layout['gemm2_metadata']}ULL, kGroups);
  if (recv_stats != nullptr) {{
    deep_gemm::mega_moe::detail::ppu0015_mega_moe_update_recv_stats<int32_t>
        <<<(kGroups + 255) / 256, 256, 0, stream>>>(
            meta.valid_rows, recv_stats, kGroups);
  }}

  // 4. Reset combine_done, combine_cta_count, and l2_work_counter
  auto* signals = reinterpret_cast<deep_gemm::layout::RoutedMoESignals*>(base);
  if (hggcMemsetAsync(&signals->combine_done, 0, 3 * sizeof(int32_t), stream) != hggcSuccess)
    return -7;

  // 5. Fused GEMM2 + Remote Scatter + Dynamic-Stealing Weighted Reduce
  int32_t* scatter_rows = kGroups < 64
      ? meta.rows
      : reinterpret_cast<int32_t*>(base + {layout['block_info']}ULL);
  deep_gemm::mega_moe::FusedReduceParams reduce_p{{
      sb,
      reinterpret_cast<const float*>(base + {layout['topk_weights']}ULL),
      reinterpret_cast<const int64_t*>(base + {layout['topk_idx']}ULL),
      y_ptr,
      signals,
      num_tokens,
      kNumExperts
  }};
  deep_gemm::ppu0015_fp8_fp4_mega_moe_l2<Builder2, kTopK, kColSplits, kGroupThreads>
      <<<grid2, kL2Threads, kL2Smem, stream>>>(
          reinterpret_cast<const cutlass::float_e4m3_t*>(base + {layout['l2_acts']}ULL),
          reinterpret_cast<const float*>(base + {layout['l2_scales']}ULL),
          w2, s2, inv2,
          rw2, rs2, rinv2,
          masters,
          scatter_rows,
          meta.valid_rows,
          reinterpret_cast<const int64_t*>(base + {layout['packed_routes']}ULL),
          reinterpret_cast<__ppu_bfloat16*>(base + {layout['combine']}ULL),
          reinterpret_cast<const int64_t*>(base + {layout['peer_offsets']}ULL),
          kCapacity,
          {layout['num_max_pool_tokens']},
          rank_idx,
          reduce_p,
          &signals->l2_work_counter);

  return hggcGetLastError() == hggcSuccess ? 0 : -8;
}}
"""
    tag = (
        f"sail_w4a8_moe_r{p['ranks']}_e{p['experts']}_c{p['capacity']}_"
        f"l1_{p['l1_bm']}x{p['l1_bn']}s{p['l1_stages']}p{p['pull_ctas']}_"
        f"l2_{p['l2_bm']}x{p['l2_bn']}s{p['l2_stages']}sp{p['col_splits']}g{p['group_threads']}_a{p['act_enum']}"
    )
    mod = compile_and_load_hgcc_so(
        tag,
        cu_source=cu_src,
        include_dirs=(_DG_INC_DIR,),
        hash_paths=(_DG_INC_DIR,),
        extra_flags=_DG_COMMON_HGCC_FLAGS,
        with_torch=False,
        use_external_actlize=True,
        use_nvcc_wrapper=False,
    )
    fn = mod.sglang_run_w4a8_mega_moe
    fn.argtypes = [
        ctypes.c_void_p,  # base
        ctypes.POINTER(ctypes.c_int64),  # sym_ptrs
        ctypes.c_int,  # rank_idx
        ctypes.c_int,  # num_tokens
        ctypes.c_void_p,  # y_ptr
        ctypes.c_void_p,  # w1
        ctypes.c_void_p,  # s1
        ctypes.c_float,  # inv1
        ctypes.c_void_p,  # rw1
        ctypes.c_void_p,  # rs1
        ctypes.c_float,  # rinv1
        ctypes.c_void_p,  # w2
        ctypes.c_void_p,  # s2
        ctypes.c_float,  # inv2
        ctypes.c_void_p,  # rw2
        ctypes.c_void_p,  # rs2
        ctypes.c_float,  # rinv2
        ctypes.c_int,  # masters
        ctypes.c_float,  # activation_clamp
        ctypes.c_float,  # activation_alpha
        ctypes.c_float,  # situ_beta
        ctypes.c_float,  # situ_linear_beta
        ctypes.c_void_p,  # recv_stats
        ctypes.c_int,  # mp_count
        ctypes.c_void_p,  # stream_ptr
    ]
    fn.restype = ctypes.c_int
    return fn


@functools.cache
def _device_resource_tuple(device_index: int) -> Tuple[int, int, int, int, int]:
    props = torch.cuda.get_device_properties(device_index)
    mp_count = int(props.multi_processor_count)
    max_tpb = int(getattr(props, "max_threads_per_block", 1024) or 1024)
    max_tpsm = int(getattr(props, "max_threads_per_multi_processor", 2048) or 2048)
    smem_psm = int(
        getattr(props, "shared_memory_per_multiprocessor", 256 * 1024) or (256 * 1024)
    )
    smem_optin = int(
        getattr(props, "shared_memory_per_block_optin", smem_psm) or smem_psm
    )
    return mp_count, max_tpb, max_tpsm, smem_psm, smem_optin


def sail_w4a8_mega_moe(
    y: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor, float],
    l2_weights: Tuple[torch.Tensor, torch.Tensor, float],
    sym_buffer: BundledW4A8SymmBuffer,
    cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
    activation: str = "swiglu",
    activation_clamp: Optional[float] = None,
    fast_math: bool = True,
    *,
    l1_weights_replicas: Optional[Tuple[torch.Tensor, torch.Tensor, float]] = None,
    l2_weights_replicas: Optional[Tuple[torch.Tensor, torch.Tensor, float]] = None,
    situ_beta: Optional[float] = 4.0,
    situ_linear_beta: Optional[float] = 25.0,
    activation_alpha: Optional[float] = None,
) -> None:
    sym_buffer._check_live()
    if activation not in _ACT_NAME_TO_ENUM:
        raise ValueError(f"Unsupported MegaMoE activation: {activation}")
    if y.ndim != 2 or y.shape[1] != sym_buffer.hidden or y.dtype != torch.bfloat16:
        raise ValueError(
            f"y must be contiguous BF16 [tokens, {sym_buffer.hidden}], got {y.shape} {y.dtype}"
        )
    if not y.is_contiguous():
        raise ValueError("y must be contiguous")

    num_tokens = int(y.shape[0])
    if num_tokens > sym_buffer.num_max_tokens_per_rank:
        raise ValueError(
            f"num_tokens={num_tokens} exceeds capacity={sym_buffer.num_max_tokens_per_rank}"
        )

    if activation != "situ":
        situ_beta = None if situ_beta == 4.0 else situ_beta
        situ_linear_beta = None if situ_linear_beta == 25.0 else situ_linear_beta
    if activation == "situ":
        if activation_clamp is not None:
            raise ValueError("SiTU does not support activation_clamp")
        if situ_beta is None or not math.isfinite(situ_beta) or situ_beta <= 0:
            raise ValueError("situ_beta must be positive and finite")
        if situ_linear_beta is not None and (
            not math.isfinite(situ_linear_beta) or situ_linear_beta <= 0
        ):
            raise ValueError("situ_linear_beta must be positive and finite or None")
    else:
        if situ_beta is not None or situ_linear_beta is not None:
            raise ValueError("SiTU parameters apply only to situ")

    alpha_val = 1.702 if activation_alpha is None else float(activation_alpha)
    if activation != "swiglu_oai" and activation_alpha is not None:
        raise ValueError("activation_alpha applies only to swiglu_oai")
    clamp_val = (
        float(activation_clamp)
        if (activation_clamp is not None and math.isfinite(activation_clamp))
        else -1.0
    )
    beta_val = float(situ_beta) if situ_beta is not None else 0.0
    lin_beta_val = float(situ_linear_beta) if situ_linear_beta is not None else 0.0

    w1, s1, inv1 = l1_weights
    w2, s2, inv2 = l2_weights
    rw1, rs1, rinv1 = (
        l1_weights_replicas if l1_weights_replicas is not None else l1_weights
    )
    rw2, rs2, rinv2 = (
        l2_weights_replicas if l2_weights_replicas is not None else l2_weights
    )
    masters = int(w1.shape[0])

    import deep_gemm

    num_sms = int(deep_gemm.get_num_sms())
    dev_idx = y.device.index if y.device.index is not None else torch.cuda.current_device()
    mp_count, max_tpb, max_tpsm, smem_psm, smem_optin = _device_resource_tuple(dev_idx)

    plan = _plan_w4a8_megamoe(
        sym_buffer.num_ranks,
        sym_buffer.num_experts,
        sym_buffer.num_topk,
        sym_buffer.hidden,
        sym_buffer.intermediate_hidden,
        sym_buffer.num_max_tokens_per_rank,
        num_tokens,
        activation,
        bool(fast_math),
        num_sms,
        mp_count,
        max_tpb,
        max_tpsm,
        smem_psm,
        smem_optin,
    )
    fn = _load_w4a8_megamoe_compute_fn(tuple(sorted(plan.items())))
    stream_ptr = torch.cuda.current_stream(y.device).cuda_stream
    stats_ptr = (
        ctypes.c_void_p(cumulative_local_expert_recv_stats.data_ptr())
        if cumulative_local_expert_recv_stats is not None
        else None
    )
    y_ptr = ctypes.c_void_p(y.data_ptr()) if num_tokens > 0 else ctypes.c_void_p(sym_buffer.buffer.data_ptr())

    rc = fn(
        ctypes.c_void_p(sym_buffer.buffer.data_ptr()),
        sym_buffer._ptrs_arr,
        int(sym_buffer.rank_idx),
        int(num_tokens),
        y_ptr,
        ctypes.c_void_p(w1.data_ptr()),
        ctypes.c_void_p(s1.data_ptr()),
        float(inv1),
        ctypes.c_void_p(rw1.data_ptr()),
        ctypes.c_void_p(rs1.data_ptr()),
        float(rinv1),
        ctypes.c_void_p(w2.data_ptr()),
        ctypes.c_void_p(s2.data_ptr()),
        float(inv2),
        ctypes.c_void_p(rw2.data_ptr()),
        ctypes.c_void_p(rs2.data_ptr()),
        float(rinv2),
        int(masters),
        float(clamp_val),
        float(alpha_val),
        float(beta_val),
        float(lin_beta_val),
        stats_ptr,
        int(mp_count),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(
            f"sglang_run_w4a8_mega_moe failed with rc={rc} for tokens={num_tokens}"
        )


def warmup_sail_bundled_w4a8_megamoe(
    sym_buffer: BundledW4A8SymmBuffer,
    token_buckets: Sequence[int] = (1, 8, 128, 1024),
) -> None:
    """Pre-compile common Decode & Prefill W4A8 MegaMoE kernels at server startup."""
    import deep_gemm

    dev_idx = (
        sym_buffer.buffer.device.index
        if sym_buffer.buffer.device.index is not None
        else torch.cuda.current_device()
    )
    mp_count, max_tpb, max_tpsm, smem_psm, smem_optin = _device_resource_tuple(dev_idx)
    num_sms = int(deep_gemm.get_num_sms())
    _load_w4a8_pre_dispatch_fn(sym_buffer.hidden, sym_buffer.num_topk, True)
    _load_w4a8_pre_dispatch_fn(sym_buffer.hidden, sym_buffer.num_topk, False)
    seen_plans = set()
    for tok in token_buckets:
        if tok > sym_buffer.num_max_tokens_per_rank:
            continue
        plan = _plan_w4a8_megamoe(
            sym_buffer.num_ranks,
            sym_buffer.num_experts,
            sym_buffer.num_topk,
            sym_buffer.hidden,
            sym_buffer.intermediate_hidden,
            sym_buffer.num_max_tokens_per_rank,
            int(tok),
            sym_buffer.activation,
            True,
            num_sms,
            mp_count,
            max_tpb,
            max_tpsm,
            smem_psm,
            smem_optin,
        )
        key = tuple(sorted(plan.items()))
        if key not in seen_plans:
            seen_plans.add(key)
            _load_w4a8_megamoe_compute_fn(key)
