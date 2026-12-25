# SPDX-License-Identifier: Apache-2.0
"""Bundled SM89 (ZW-M890P / ppu_15) BF16 WIPC sparse MLA prefill JIT operator.

Provides native 96-head (and general >=64 multiple-of-32 head) BF16 WIPC sparse
prefill and zero-copy split ``q_pe`` directly inside SGLang when the container's
installed ``flash_mla`` predates those capabilities.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.sail_native_hgcc_jit import compile_and_load_hgcc_so

logger = logging.getLogger(__name__)

_CSRC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "jit",
    "csrc",
    "dsa_ppu_wipc",
)

_WIPC_HGCC_FLAGS = (
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "-std=c++17",
    "-DNDEBUG",
    "-D_USE_MATH_DEFINES",
    "-DUSE_HGGC",
    "-DUSE_CLANG",
    "-DUSE_ACWRAPPER",
    "-arch=ppu_15",
    "-O3",
    "-x",
    "hg",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--use_fast_math",
    "-Xllvm",
    "-ppu-max-vreg-count=256",
    "-Xllvm",
    "-ppu-sink-matrix-addr=true",
    "-Xllvm",
    "-ppu-max-alloca-byte-size=320",
    "-Xllvm",
    "-ppu-sink-async-addr=true",
    "-Xllvm",
    "-ppu-sink-load-addr=true",
    "-Xllvm",
    "-ppu-sink-store-addr=true",
    "-Xllvm",
    "-ppu-alloca-half-ldst-simplify=true",
    "-Xllvm",
    "-ppu-force-warpage=true",
    "-Xllvm",
    "-ppu-force-vregrr=true",
    "-DUSE_PPU",
    "-DUSE_AIU=1",
    "-DACOMPUTE_VERSION=10000",
    "-DFLASHMLA_C_ENABLE_DECODE_SPARSE",
    "-DFLASH_MLA_STANDALONE_BUILD",
    "-DUSE_TS",
)


@functools.cache
def _load_wipc_fn():
    mod = compile_and_load_hgcc_so(
        "sail_wipc_sparse_prefill_bf16",
        cu_file=os.path.join(_CSRC_DIR, "wipc_sparse_prefill_entry.cu"),
        include_dirs=(
            _CSRC_DIR,
            os.path.join(_CSRC_DIR, "actlize_shim"),
            os.path.join(_CSRC_DIR, "api"),
            os.path.join(_CSRC_DIR, "kerutils", "include"),
            os.path.join(_CSRC_DIR, "ppu"),
        ),
        hash_paths=(_CSRC_DIR,),
        extra_flags=_WIPC_HGCC_FLAGS,
        with_torch=False,
        use_external_actlize=False,
        use_nvcc_wrapper=False,
    )
    fn = mod.sglang_sail_wipc_sparse_prefill_bf16
    fn.argtypes = [
        ctypes.c_int,  # s_q
        ctypes.c_int,  # s_kv
        ctypes.c_int,  # h_q
        ctypes.c_int,  # h_kv
        ctypes.c_int,  # d_qk
        ctypes.c_int,  # d_v
        ctypes.c_int,  # topk
        ctypes.c_float,  # sm_scale
        ctypes.c_void_p,  # q_ptr
        ctypes.c_void_p,  # kv_ptr
        ctypes.c_void_p,  # indices_ptr
        ctypes.c_void_p,  # attn_sink_ptr
        ctypes.c_void_p,  # topk_length_ptr
        ctypes.c_int,  # stride_q_s_q
        ctypes.c_int,  # stride_q_h_q
        ctypes.c_int,  # stride_kv_s_kv
        ctypes.c_int,  # stride_kv_h_kv
        ctypes.c_int,  # stride_indices_s_q
        ctypes.c_int,  # stride_indices_h_kv
        ctypes.c_void_p,  # out_ptr
        ctypes.c_void_p,  # max_logits_ptr
        ctypes.c_void_p,  # lse_ptr
        ctypes.c_void_p,  # stream_ptr
        ctypes.c_void_p,  # q_pe_ptr
        ctypes.c_int,  # stride_q_pe_s_q
        ctypes.c_int,  # stride_q_pe_h_q
    ]
    fn.restype = ctypes.c_int
    return fn


@functools.cache
def warmup_sail_wipc_sparse_prefill() -> bool:
    try:
        _load_wipc_fn()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Bundled SAIL WIPC sparse prefill JIT unavailable, falling back to stock flash_mla: %s",
            exc,
        )
        return False


def _i32_stride(val: int) -> int:
    if val < -2147483648 or val > 2147483647:
        raise ValueError(f"Tensor stride {val} overflows int32")
    return int(val)


def try_sail_wipc_sparse_prefill_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    q_pe: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    if (
        q.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or indices.dtype != torch.int32
        or q.dim() != 3
        or kv.dim() != 3
        or indices.dim() != 3
        or q.stride(-1) != 1
        or kv.stride(-1) != 1
        or indices.stride(-1) != 1
    ):
        return None
    s_q, h_q, d_q_main = q.shape
    s_kv, h_kv, d_kv = kv.shape
    if indices.shape[0] != s_q or indices.shape[1] != h_kv:
        return None
    d_q_pe = 0
    if q_pe is not None:
        if (
            q_pe.dtype != torch.bfloat16
            or q_pe.dim() != 3
            or q_pe.shape != (s_q, h_q, 64)
            or q_pe.stride(-1) != 1
            or d_q_main != d_v
        ):
            return None
        d_q_pe = 64
    d_qk = d_q_main + d_q_pe
    if d_qk != d_kv or d_qk not in (512, 576) or d_v != 512:
        return None
    if attn_sink is not None:
        if (
            attn_sink.dtype != torch.float32
            or attn_sink.shape != (h_q,)
            or not attn_sink.is_contiguous()
        ):
            return None
    if topk_length is not None:
        if (
            topk_length.dtype != torch.int32
            or topk_length.shape != (s_q,)
            or not topk_length.is_contiguous()
        ):
            return None

    fn = _load_wipc_fn()
    if out is not None:
        if (
            out.dtype != torch.bfloat16
            or out.shape != (s_q, h_q, d_v)
            or not out.is_contiguous()
        ):
            return None
        out_t = out
    else:
        out_t = torch.empty((s_q, h_q, d_v), dtype=torch.bfloat16, device=q.device)
    max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    lse = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)

    stream_ptr = torch.cuda.current_stream(q.device).cuda_stream
    launched = fn(
        int(s_q),
        int(s_kv),
        int(h_q),
        int(h_kv),
        int(d_qk),
        int(d_v),
        int(indices.shape[2]),
        float(sm_scale),
        ctypes.c_void_p(q.data_ptr()),
        ctypes.c_void_p(kv.data_ptr()),
        ctypes.c_void_p(indices.data_ptr()),
        ctypes.c_void_p(attn_sink.data_ptr()) if attn_sink is not None else None,
        ctypes.c_void_p(topk_length.data_ptr()) if topk_length is not None else None,
        _i32_stride(q.stride(0)),
        _i32_stride(q.stride(1)),
        _i32_stride(kv.stride(0)),
        _i32_stride(kv.stride(1)),
        _i32_stride(indices.stride(0)),
        _i32_stride(indices.stride(1)),
        ctypes.c_void_p(out_t.data_ptr()),
        ctypes.c_void_p(max_logits.data_ptr()),
        ctypes.c_void_p(lse.data_ptr()),
        ctypes.c_void_p(stream_ptr),
        ctypes.c_void_p(q_pe.data_ptr()) if q_pe is not None else None,
        _i32_stride(q_pe.stride(0)) if q_pe is not None else 0,
        _i32_stride(q_pe.stride(1)) if q_pe is not None else 0,
    )
    if launched:
        return out_t, max_logits, lse
    return None
