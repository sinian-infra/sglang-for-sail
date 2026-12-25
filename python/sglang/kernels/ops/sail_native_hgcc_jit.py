# SPDX-License-Identifier: Apache-2.0
"""Native hgcc shared-library JIT helper for SAIL PPU (ppu_15 / ZW-M890P).

Compiles native HGGC/PPU ``.cu`` sources directly with ``hgcc -shared -fPIC``
without passing them through ``sailify`` (which targets CUDA sources rather than
native ``<hggc.h>`` / ``actlize`` sources). Builds are content-addressed under
``SGLANG_JIT_CACHE_DIR`` and serialized across local TP/EP workers via ``flock``.
"""

from __future__ import annotations

import ctypes
import fcntl
import functools
import hashlib
import logging
import os
import pathlib
import shutil
import subprocess
import sysconfig
import uuid
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_LOADED_MODULES: Dict[str, ctypes.CDLL] = {}


@functools.cache
def find_ppu_nvcc() -> Optional[str]:
    for root in (
        os.environ.get("CUDA_HOME"),
        os.environ.get("PPU_SDK"),
        os.environ.get("PPU_HOME"),
        "/usr/local/PPU_SDK/CUDA_SDK",
        "/usr/local/PPU_SDK",
    ):
        if not root:
            continue
        for sub in ("bin/nvcc", "CUDA_SDK/bin/nvcc"):
            cand = os.path.join(root, sub)
            if os.path.isfile(cand):
                return os.path.realpath(cand)
    on_path = shutil.which("nvcc")
    return os.path.realpath(on_path) if on_path else None


@functools.cache
def find_hgcc() -> Optional[str]:
    for root in (
        os.environ.get("PPU_SDK"),
        os.environ.get("PPU_HOME"),
        "/usr/local/PPU_SDK",
    ):
        if not root:
            continue
        cand = os.path.join(root, "bin", "hgcc")
        if os.path.isfile(cand):
            return os.path.realpath(cand)
    on_path = shutil.which("hgcc")
    if on_path:
        return os.path.realpath(on_path)
    return None


def _is_native_actlize_include(path_str: str) -> bool:
    hdr = os.path.join(path_str, "cutlass", "detail", "helper_macros.hpp")
    if not os.path.isfile(hdr):
        return False
    try:
        with open(hdr, "r", encoding="utf-8", errors="ignore") as fp:
            return "__HGGCCC__" in fp.read()
    except Exception:
        return False


@functools.cache
def find_actlize_include_dirs(prefer_native: bool = True) -> Tuple[str, ...]:
    candidates: List[str] = []
    try:
        import deep_gemm

        dg_act = os.path.join(
            os.path.dirname(os.path.abspath(deep_gemm.__file__)),
            "include",
            "actlize_v1.0.0",
        )
        if os.path.isdir(os.path.join(dg_act, "cute")):
            candidates.append(dg_act)
    except Exception:
        pass

    site_dirs = [
        sysconfig.get_path("purelib"),
        sysconfig.get_path("platlib"),
        "/usr/local/lib/python3.12/site-packages",
        "/usr/local/lib/python3.12/dist-packages",
    ]
    for base in site_dirs:
        if not base:
            continue
        for rel in (
            "tilelang/3rdparty/actlize/include",
            "deep_gemm/include/actlize_v1.0.0",
            "include/cutlass3",
            "msa_for_sail/actlize/include",
        ):
            cand = os.path.join(base, rel)
            if os.path.isdir(os.path.join(cand, "cute")) and cand not in candidates:
                candidates.append(cand)

    chosen: Optional[str] = None
    if prefer_native:
        for cand in candidates:
            if _is_native_actlize_include(cand):
                chosen = cand
                break
    if chosen is None and candidates:
        chosen = candidates[0]
    if chosen is None:
        return ()

    dirs = [chosen]
    cute_sub = os.path.join(chosen, "cute")
    if os.path.isdir(cute_sub):
        dirs.append(cute_sub)
    tools_sub = os.path.join(chosen, "tools")
    parent_tools = os.path.join(os.path.dirname(chosen), "tools")
    if os.path.isdir(tools_sub):
        dirs.append(tools_sub)
    elif os.path.isdir(parent_tools):
        dirs.append(os.path.dirname(chosen))
        dirs.append(parent_tools)
    return tuple(dirs)


@functools.cache
def find_actlize_include() -> Optional[str]:
    dirs = find_actlize_include_dirs(prefer_native=True)
    return dirs[0] if dirs else None


def _sdk_root_from_hgcc(hgcc_bin: str) -> pathlib.Path:
    return pathlib.Path(hgcc_bin).resolve().parent.parent


def _cache_root() -> pathlib.Path:
    configured = envs.SGLANG_JIT_CACHE_DIR.get() or "~/.cache/sglang/jit"
    return pathlib.Path(configured).expanduser() / "sail_hgcc"


def _tree_digest(paths: Sequence[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        p_obj = pathlib.Path(p)
        if p_obj.is_file():
            h.update(str(p_obj.name).encode())
            h.update(b"\0")
            h.update(p_obj.read_bytes())
            h.update(b"\0")
        elif p_obj.is_dir():
            for sub in sorted(p_obj.rglob("*")):
                if sub.is_file() and not sub.name.startswith("._"):
                    h.update(str(sub.relative_to(p_obj)).encode())
                    h.update(b"\0")
                    h.update(sub.read_bytes())
                    h.update(b"\0")
    return h.hexdigest()[:20]


def compile_and_load_hgcc_so(
    name: str,
    *,
    cu_source: Optional[str] = None,
    cu_file: Optional[str] = None,
    include_dirs: Sequence[str] = (),
    hash_paths: Sequence[str] = (),
    extra_flags: Sequence[str] = (),
    with_torch: bool = False,
    use_external_actlize: bool = True,
    use_nvcc_wrapper: bool = False,
) -> ctypes.CDLL:
    if (cu_source is None) == (cu_file is None):
        raise ValueError("Provide exactly one of cu_source or cu_file")

    compiler_bin = find_ppu_nvcc() if use_nvcc_wrapper else find_hgcc()
    if compiler_bin is None:
        raise RuntimeError("PPU compiler (hgcc/nvcc) not found on PATH or under PPU_SDK")
    sdk_root = _sdk_root_from_hgcc(compiler_bin)

    inc_flags: List[str] = []
    seen_inc = set()

    def add_inc(path_str: Optional[str]) -> None:
        if path_str and os.path.isdir(path_str):
            real = os.path.realpath(path_str)
            if real not in seen_inc:
                seen_inc.add(real)
                inc_flags.append(f"-I{real}")

    for d in include_dirs:
        add_inc(d)
    if use_external_actlize:
        for act_dir in find_actlize_include_dirs(prefer_native=not use_nvcc_wrapper):
            add_inc(act_dir)
    if use_nvcc_wrapper:
        sdk_roots = [
            sdk_root,
            sdk_root.parent,
            pathlib.Path("/usr/local/PPU_SDK/CUDA_SDK"),
            pathlib.Path("/usr/local/PPU_SDK"),
        ]
    else:
        sdk_roots = [sdk_root]
        for fallback in (
            os.environ.get("PPU_SDK"),
            os.environ.get("PPU_HOME"),
            "/usr/local/PPU_SDK",
        ):
            if fallback:
                fb_path = pathlib.Path(fallback)
                if fb_path.is_dir() and fb_path not in sdk_roots:
                    sdk_roots.append(fb_path)

    for sroot in sdk_roots:
        for sub in (
            "targets/x86_64-linux/include",
            "targets/aarch64-linux/include",
            "include",
            "include/cccl",
        ):
            add_inc(str(sroot / sub))

    link_flags: List[str] = []
    seen_lib = set()
    for sroot in sdk_roots:
        for sub in (
            "lib",
            "lib64",
            "targets/x86_64-linux/lib",
            "targets/aarch64-linux/lib",
        ):
            ldir = sroot / sub
            if ldir.is_dir():
                real_ldir = os.path.realpath(str(ldir))
                if real_ldir not in seen_lib:
                    seen_lib.add(real_ldir)
                    link_flags.append(f"-L{real_ldir}")
    link_flags.extend(["-lhggcrt1", "-lhggc"])

    if with_torch:
        torch_root = os.path.dirname(os.path.abspath(torch.__file__))
        add_inc(os.path.join(torch_root, "include"))
        add_inc(os.path.join(torch_root, "include", "torch", "csrc", "api", "include"))
        add_inc(sysconfig.get_path("include"))
        tlib = os.path.join(torch_root, "lib")
        if os.path.isdir(tlib):
            link_flags.extend([f"-L{tlib}", "-lc10", "-ltorch_cpu"])

    h = hashlib.sha256()
    st = os.stat(compiler_bin)
    h.update(f"{compiler_bin}:{st.st_mtime_ns}:{st.st_size}".encode())
    h.update(repr(tuple(extra_flags)).encode())
    h.update(repr(tuple(inc_flags)).encode())
    if cu_source is not None:
        h.update(cu_source.encode())
    elif cu_file is not None:
        h.update(pathlib.Path(cu_file).read_bytes())
    if hash_paths:
        h.update(_tree_digest(hash_paths).encode())
    key = f"{name}_{h.hexdigest()[:16]}"

    cached = _LOADED_MODULES.get(key)
    if cached is not None:
        return cached

    out_dir = _cache_root() / key
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"{name}.so"
    if so_path.is_file():
        mod = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_LOCAL)
        _LOADED_MODULES[key] = mod
        return mod

    lock_path = out_dir / ".build.lock"
    with open(lock_path, "w") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        if so_path.is_file():
            mod = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_LOCAL)
            _LOADED_MODULES[key] = mod
            return mod

        tmp_tag = uuid.uuid4().hex[:12]
        tmp_so = out_dir / f".{name}.{tmp_tag}.so"
        if cu_source is not None:
            src_path = out_dir / f".{name}.{tmp_tag}.cu"
            src_path.write_text(cu_source)
            compile_input = str(src_path)
        else:
            src_path = None
            compile_input = os.path.abspath(cu_file)

        tmp_obj = out_dir / f".{name}.{tmp_tag}.o"
        try:
            if use_nvcc_wrapper:
                cmd = [
                    compiler_bin,
                    "-c",
                    "--compiler-options",
                    "-fPIC",
                    *extra_flags,
                    *inc_flags,
                    compile_input,
                    "-o",
                    str(tmp_obj),
                ]
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"PPU nvcc failed building {name} (rc={proc.returncode}):\n"
                        f"CMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr[:4000]}"
                    )
                cxx_bin = os.environ.get("CXX", "c++")
                link_cmd = [
                    cxx_bin,
                    "-shared",
                    str(tmp_obj),
                    "-o",
                    str(tmp_so),
                    *link_flags,
                ]
                proc = subprocess.run(
                    link_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Linker failed building {name} (rc={proc.returncode}):\n"
                        f"CMD: {' '.join(link_cmd)}\nSTDERR:\n{proc.stderr[:4000]}"
                    )
            else:
                cmd = [
                    compiler_bin,
                    "-shared",
                    "--compiler-options=-fPIC,-Wno-deprecated-declarations,-Wno-abi",
                    *extra_flags,
                    *inc_flags,
                    compile_input,
                    "-o",
                    str(tmp_so),
                    *link_flags,
                ]
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"hgcc failed building {name} (rc={proc.returncode}):\n"
                        f"CMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr[:4000]}"
                    )
            os.replace(tmp_so, so_path)
        finally:
            if tmp_obj.exists():
                tmp_obj.unlink(missing_ok=True)
            if tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
            if src_path is not None and src_path.exists():
                src_path.unlink(missing_ok=True)

    mod = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_LOCAL)
    _LOADED_MODULES[key] = mod
    return mod
