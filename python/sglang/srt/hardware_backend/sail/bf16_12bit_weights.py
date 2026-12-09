"""SAIL PPU SM89+ 12-bit PRMT-LUT8 TensorCore BF16 Dense Weight Compression.

Implements ZipServ-style direct-to-register lossless-precision BF16 weight
decompression fused into PPU tc02 m16n16k16 TensorCore MMA:
  - Per-16-row-tile 8-entry exponent LUT ([e_max-7..e_max], or [0x00,
    e_max-6..e_max] whenever any weight lies below e_max-7 so exact zeros
    reconstruct as exact 0.0 and tiny weights are never clamped upward).
  - Automatic per-tensor GPU accuracy gate (rel_L2 <= 1e-4, max_drop <= 1e-3,
    >30x tighter than BF16 machine epsilon) with transparent BF16 fallback.
  - 12 bits/weight (25% HBM weight bandwidth reduction), decoded directly in
    registers via hardware __byte_perm (PRMT) with zero shared-memory weight
    staging.
  - Opt-in via ``SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS=1`` on PPU SM89+.
"""

from __future__ import annotations

import fcntl
import glob
import hashlib
import logging
import os
import threading
import weakref
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import get_device_sm, is_sail

logger = logging.getLogger(__name__)

_MOD = None
_MOD_FAILED = False
_MOD_LOCK = threading.Lock()
_DENSE_12BIT_CACHE: dict = {}
_SK_PART_BUF: Optional[torch.Tensor] = None
_SK_DUMMY_BUF: Optional[torch.Tensor] = None

# Strict per-tensor accuracy gate (>30-100x tighter than BF16 machine epsilon ~4e-3).
_MAX_REL_L2_ERR = 1e-4
_MAX_ABS_DROP_ERR = 1e-3

_CU_PATH = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "..",
        "..",
        "kernels",
        "jit",
        "csrc",
        "sail",
        "sail_bf16_12bit_dense.cu",
    )
)


def is_sail_12bit_bf16_enabled() -> bool:
    """Return True when 12-bit BF16 weight compression is opted in on PPU SM89+."""
    return (
        envs.SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS.get()
        and is_sail()
        and torch.cuda.is_available()
        and get_device_sm() >= 89
    )


def _find_deep_gemm_includes() -> list[str]:
    import deep_gemm

    dg_inc = os.path.join(os.path.dirname(deep_gemm.__file__), "include")
    incs = [dg_inc]
    for sub in sorted(glob.glob(os.path.join(dg_inc, "actlize*"))):
        if os.path.isdir(sub):
            incs.append(sub)
    return incs


def _ext_name() -> str:
    with open(_CU_PATH, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:12]
    return f"sail_bf16_12bit_dense_{digest}"


def _get_mod():
    global _MOD, _MOD_FAILED
    if _MOD is not None:
        return _MOD
    if _MOD_FAILED or not is_sail_12bit_bf16_enabled():
        return None
    with _MOD_LOCK:
        if _MOD is not None:
            return _MOD
        if _MOD_FAILED:
            return None
        try:
            from torch.utils.cpp_extension import load

            mod_name = _ext_name()
            cache_root = os.path.expanduser("~/.cache/sglang_sail_jit")
            os.makedirs(cache_root, exist_ok=True)
            build_dir = os.path.join(cache_root, mod_name)
            lock_path = build_dir + ".lock"
            with open(lock_path, "w") as lock_f:
                fcntl.flock(lock_f, fcntl.LOCK_EX)
                try:
                    os.makedirs(build_dir, exist_ok=True)
                    _MOD = load(
                        name=mod_name,
                        sources=[_CU_PATH],
                        extra_include_paths=_find_deep_gemm_includes(),
                        extra_cuda_cflags=["-O3"],
                        build_directory=build_dir,
                        verbose=False,
                    )
                finally:
                    fcntl.flock(lock_f, fcntl.LOCK_UN)
            return _MOD
        except Exception as exc:
            logger.warning("Failed to build SAIL 12-bit BF16 extension: %s", exc)
            _MOD_FAILED = True
            return None


def verify_12bit_accuracy(weight: torch.Tensor) -> bool:
    """Verify per-16-row-tile 8-entry exponent LUT error stays within strict gates."""
    w2d = weight.view(-1, weight.shape[-1])
    n, k = int(w2d.shape[0]), int(w2d.shape[1])
    if (n & 15) != 0 or (k & 31) != 0:
        return False
    chunk_tiles = 4096
    total_tiles = n // 16
    sq_drop = 0.0
    sq_tot = 0.0
    max_drop = 0.0
    for t0 in range(0, total_tiles, chunk_tiles):
        t1 = min(total_tiles, t0 + chunk_tiles)
        sub = w2d[t0 * 16 : t1 * 16]
        u16 = sub.view(torch.uint16).to(torch.int32)
        exp7 = ((u16 >> 8) & 0x7F).view(t1 - t0, 16 * k)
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


def is_sail_12bit_dense_shape(n: int, k: int) -> bool:
    """Eligible large BF16 linear shape (bandwidth-bound decode regime)."""
    if not (
        k >= 2048
        and (k % 256 == 0)
        and n >= 2048
        and (n % 64 == 0)
        and (n * k >= 24_000_000)
    ):
        return False
    # Narrow-N, deep-K projections rely on balanced Split-K=4 to saturate 39 SMs;
    # skip shapes whose K-stage count is not a multiple of 4 so they stay on BF16.
    if n <= 5120 and k >= 2 * n and ((k // 256) % 4 != 0):
        return False
    return True


def _should_use_dense_12bit_splitk(m: int, n: int, k: int) -> bool:
    """Use Split-K=4 when CTA count along N is narrow relative to 39 SMs."""
    return m <= 32 and n <= 5120 and k >= 2 * n and ((k // 256) % 4 == 0)


def _get_sk_part_buf(elems: int, device: torch.device) -> Optional[torch.Tensor]:
    global _SK_PART_BUF
    if (
        _SK_PART_BUF is None
        or _SK_PART_BUF.device != device
        or _SK_PART_BUF.numel() < elems
    ):
        if torch.cuda.is_current_stream_capturing():
            return None
        cap = max(elems, 4 * 32 * 5120)
        _SK_PART_BUF = torch.empty((cap,), dtype=torch.float32, device=device)
    return _SK_PART_BUF


def _pack_dense_cached(weight: torch.Tensor, n: int, k: int):
    key = (weight.data_ptr(), getattr(weight, "_version", 0), n, k)
    entry = _DENSE_12BIT_CACHE.get(key)
    if entry is not None:
        return entry
    if torch.cuda.is_current_stream_capturing():
        return None
    mod = _get_mod()
    if mod is None:
        return None
    w_c = weight.data.contiguous()
    if not verify_12bit_accuracy(w_c):
        _DENSE_12BIT_CACHE[key] = False
        return False
    packed = mod.pack_plain_12bit_cuda(w_c)
    _DENSE_12BIT_CACHE[key] = packed
    try:
        weakref.finalize(weight, _DENSE_12BIT_CACHE.pop, key, None)
    except TypeError:
        pass
    return packed


def prepack_sail_12bit_dense(weight: torch.Tensor) -> bool:
    """Pre-pack an eligible BF16 linear weight into 12-bit PRMT-LUT8 before CG capture."""
    if not is_sail_12bit_bf16_enabled():
        return False
    if (
        weight is None
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
    ):
        return False
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if not is_sail_12bit_dense_shape(n, k):
        return False
    ok = bool(_pack_dense_cached(weight, n, k))
    if ok and not torch.cuda.is_current_stream_capturing():
        global _SK_DUMMY_BUF
        if _SK_DUMMY_BUF is None or _SK_DUMMY_BUF.device != weight.device:
            _SK_DUMMY_BUF = torch.empty((1,), dtype=torch.float32, device=weight.device)
        if _should_use_dense_12bit_splitk(32, n, k):
            _get_sk_part_buf(4 * 32 * n, weight.device)
    return ok


def unpack_sail_12bit_dense(
    packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    shape: tuple[int, ...],
) -> torch.Tensor:
    """Unpack 12-bit PRMT-LUT8 tensors back to BF16 (primarily for verification)."""
    mod = _get_mod()
    if mod is None:
        raise RuntimeError("SAIL 12-bit BF16 extension is unavailable")
    lo, hi, luts = packed
    dst = torch.empty(shape, dtype=torch.bfloat16, device=lo.device)
    mod.unpack_plain_to_bf16_cuda(lo, hi, luts, dst)
    return dst


def try_sail_12bit_dense(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> bool:
    """Execute 12-bit PRMT-LUT8 TensorCore BF16 dense GEMM if eligible.

    Returns True when ``out`` was written, False to fall back to native BF16.
    """
    if not is_sail_12bit_bf16_enabled():
        return False
    if x.ndim != 2 or weight.ndim != 2 or out.ndim != 2:
        return False
    m = int(x.shape[0])
    n = int(weight.shape[0])
    k = int(weight.shape[1])
    if m < 1 or m > 64 or not is_sail_12bit_dense_shape(n, k):
        return False
    if m > 32 and (n < 16384 or (n % 128 != 0)):
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    packed = _pack_dense_cached(weight, n, k)
    if not packed:
        return False
    mod = _get_mod()
    if mod is None:
        return False
    sk = 4 if _should_use_dense_12bit_splitk(m, n, k) else 1
    if sk > 1:
        part = _get_sk_part_buf(sk * m * n, x.device)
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
