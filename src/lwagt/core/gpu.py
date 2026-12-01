"""Optional CuPy support: availability checks and a disk-cached CUDA kernel loader.

CUDA kernels ship as ``.cu`` source files inside the package and are compiled at run time with
NVRTC (no build step). CuPy re-runs NVRTC for every :class:`cupy.RawModule` that uses name
expressions (templates), which costs ~10-20 s per process for the dedispersion kernels, so the
compiled cubin and the template-name mapping are cached on disk, keyed by a hash of the source,
the compile options, the requested names, the device compute capability and the CuPy version.

Cache directory: ``$LWAGT_KERNEL_CACHE`` if set, else ``$XDG_CACHE_HOME/lwagt/kernels``, else
``~/.cache/lwagt/kernels``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

__all__ = ["CachedModule", "cupy_or_none", "gpu_available", "kernel_cache_dir", "load_module", "read_kernel_source"]


def cupy_or_none() -> Any:
    """Return the ``cupy`` module, or None if it cannot be imported."""
    try:
        import cupy

        return cupy
    except Exception:
        return None


def gpu_available() -> bool:
    """True if CuPy imports and at least one CUDA device is usable."""
    cp = cupy_or_none()
    if cp is None:
        return False
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def kernel_cache_dir() -> Path:
    """Directory of the on-disk cubin cache (created on demand)."""
    env = os.environ.get("LWAGT_KERNEL_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "lwagt" / "kernels"


def read_kernel_source(package: str, *names: str) -> str:
    """Concatenate ``.cu`` files shipped in ``package`` (e.g. ``"lwagt.core.dedisp.kernels"``)."""
    root = resources.files(package)
    return "\n".join(root.joinpath(n).read_text() for n in names)


def _cuda_include_dir() -> Optional[str]:
    cand = [os.environ.get("CUDA_PATH"), os.environ.get("CUDA_HOME")]
    cp = cupy_or_none()
    if cp is not None:
        with contextlib.suppress(Exception):
            cand.append(cp.cuda.get_cuda_path())
    for c in cand:
        if c and os.path.isdir(os.path.join(c, "include")):
            return os.path.join(c, "include")
    return None


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class CachedModule:
    """NVRTC-compiled module with a disk cache.

    Parameters
    ----------
    code
        CUDA C++ source.
    names
        Kernel names: ``extern "C"`` functions and template instantiations (name expressions).
    options
        NVRTC options.
    """

    def __init__(self, code: str, names: Sequence[str], options: Sequence[str] = ("-std=c++17",)) -> None:
        import cupy as cp

        self._fn: dict[str, Any] = {}
        names = list(names)
        opts = tuple(options)
        inc = _cuda_include_dir()
        if inc:
            opts = (*opts, "-I" + inc)
        cc = cp.cuda.Device().compute_capability
        key = hashlib.sha256(repr((code, opts, names, cc, cp.__version__)).encode()).hexdigest()[:40]
        self.mapping: dict[str, str] = {}
        try:
            self.module = self._load_cached(cp, code, opts, names, cc, key)
        except Exception as exc:  # internal CuPy API changed: fall back to RawModule (in-memory cache)
            log.debug("cubin disk cache unavailable (%s); using cupy.RawModule", exc)
            self.module = cp.RawModule(code=code, options=opts, name_expressions=names)
            self.mapping = {}

    def _load_cached(self, cp: Any, code: str, opts: tuple, names: list, cc: str, key: str) -> Any:
        from cupy.cuda import compiler

        d = kernel_cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        fb, fm = d / f"{key}.cubin", d / f"{key}.json"
        if not (fb.exists() and fm.exists()):
            log.info("compiling CUDA kernels (NVRTC, cached in %s)", d)
            binary, mapping = compiler.compile_using_nvrtc(
                code, options=opts, arch=cc, name_expressions=names, cache_in_memory=True
            )
            _atomic_write(fb, binary)
            _atomic_write(fm, json.dumps(mapping).encode())
        self.mapping = json.loads(fm.read_text())
        return cp.RawModule(path=str(fb))

    def get_function(self, name: str) -> Any:
        """Return the kernel ``name`` (a plain name or a template instantiation)."""
        f = self._fn.get(name)
        if f is None:
            f = self.module.get_function(self.mapping.get(name, name))
            self._fn[name] = f
        return f


_MODULES: dict[tuple, CachedModule] = {}


def load_module(code: str, names: Sequence[str], options: Sequence[str] = ("-std=c++17",)) -> CachedModule:
    """Return a (per-device, per-process memoised) :class:`CachedModule`."""
    import cupy as cp

    key = (cp.cuda.Device().id, hashlib.sha1(code.encode()).hexdigest(), tuple(names), tuple(options))
    m = _MODULES.get(key)
    if m is None:
        m = CachedModule(code, names, options)
        _MODULES[key] = m
    return m
