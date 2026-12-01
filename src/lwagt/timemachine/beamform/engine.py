"""GPU beamformers (CuPy): tensor-core int8 / int4 fused engines and a generic cuBLAS + cuFFT engine.

All engines implement :class:`Beamformer` (``set_weights``, ``form``) and reproduce
:func:`~lwagt.timemachine.beamform.reference.beamform_reference`:

* ``"int8"`` / ``"int4"``: the samples are beamformed per (coarse channel, polarisation) on tensor cores
  (``mma.sync`` s8 or s4 with int32 accumulation; weights quantised to 127 or 7 levels, see
  :mod:`~lwagt.timemachine.beamform.weights`) and, in the same kernel, each beam's run of ``nup``
  samples is Fourier transformed, detected, summed over polarisations, fftshifted and averaged. The beam
  voltages never leave the SM. ``nup`` = 32 or 128; requires ``nstand % 32 == 0``.
* ``"int4kt"``: the int4 engine with a k-tiled operand layout (~1.3x faster, bit-identical N = 32 fp32
  output, ``tavg = 1``), dual N = 32 / 128 output from one pass and an RFI / int8 epilogue feeding the core
  dedispersion engine (:mod:`~lwagt.timemachine.beamform.ktiled`).
* ``"generic"``: complex64 GEMM (cuBLAS) + cuFFT for any ``nup`` and unquantised weights (validation,
  odd array sizes).
* ``"numpy"``: the CPU reference (tests, tiny arrays).

New engines (e.g. faster kernels) are added with :func:`register_engine` and selected by name in
:func:`make_beamformer`; nothing else needs to change.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import ArrayLike

from ...core.gpu import load_module, read_kernel_source
from .weights import quantize_i8, quantize_s4

__all__ = [
    "ENGINES",
    "Beamformer",
    "GenericBeamformer",
    "NumpyBeamformer",
    "TensorCoreBeamformer",
    "make_beamformer",
    "register_engine",
]

_STAGES = 3


class Beamformer(ABC):
    """Interface of a beamformer engine.

    Parameters
    ----------
    nchan, nstand
        Coarse channels and stands of the input blocks (two polarisations per stand).
    nup
        Up-channelisation FFT length.
    tavg, favg
        Spectra and fine channels averaged in the output.
    device
        CUDA device.
    """

    name = "base"

    def __init__(self, nchan: int, nstand: int, nup: int = 32, tavg: int = 1, favg: int = 1, device: int = 0) -> None:
        if nup % favg:
            raise ValueError("nup must be a multiple of favg")
        if nchan <= 0 or nstand <= 0:
            raise ValueError("nchan and nstand must be positive")
        self.nchan, self.nstand, self.nup, self.tavg, self.favg, self.device = nchan, nstand, nup, tavg, favg, device
        self.nbeam = 0

    @property
    def nfreq_out(self) -> int:
        """Output frequency channels (``nchan * nup / favg``)."""
        return self.nchan * self.nup // self.favg

    @property
    def block_multiple(self) -> int:
        """Input blocks must contain a multiple of this many samples."""
        return self.nup * self.tavg

    def nout(self, nsamp: int) -> int:
        """Output spectra for a block of ``nsamp`` samples."""
        return nsamp // (self.nup * self.tavg)

    @abstractmethod
    def set_weights(self, W: ArrayLike) -> None:
        """Load complex weights (nchan, 2, nbeam, nstand) (NumPy or CuPy)."""

    @abstractmethod
    def form(self, raw: Any, out: Optional[Any] = None) -> Any:
        """Beamform a block of packed samples (T, nchan, nstand, 2) uint8 on the GPU.

        Returns a CuPy array (nbeam, T / (nup tavg), nfreq_out) float32 (``out`` if given).
        """


class NumpyBeamformer(Beamformer):
    """CPU engine wrapping :func:`~lwagt.timemachine.beamform.reference.beamform_reference` (returns NumPy)."""

    name = "numpy"

    def set_weights(self, W: ArrayLike) -> None:
        self.W = np.asarray(W, np.complex64)
        self.nbeam = int(self.W.shape[2])

    def form(self, raw: Any, out: Optional[Any] = None) -> Any:
        from .reference import beamform_reference

        P = beamform_reference(np.asarray(raw), self.W, self.nup, self.tavg, self.favg)
        if out is None:
            return P
        out[...] = P
        return out


class GenericBeamformer(Beamformer):
    """Complex64 GEMM + cuFFT, any ``nup``, unquantised weights."""

    name = "generic"

    def __init__(self, *args: Any, chan_block: int = 8, **kw: Any) -> None:
        super().__init__(*args, **kw)
        import cupy as cp

        self.cp = cp
        self.chan_block = chan_block
        self.W: Any = None

    def set_weights(self, W: ArrayLike) -> None:
        cp = self.cp
        with cp.cuda.Device(self.device):
            self.W = cp.asarray(W, cp.complex64)  # (C, 2, B, S)
        self.nbeam = int(self.W.shape[2])

    def form(self, raw: Any, out: Optional[Any] = None) -> Any:
        from ..tbf.reader import unpack_ci4

        cp = self.cp
        T = raw.shape[0]
        if T % self.block_multiple:
            raise ValueError(f"block length must be a multiple of {self.block_multiple}")
        N, B, nfr = self.nup, self.nbeam, T // self.nup
        with cp.cuda.Device(self.device):
            raw = cp.asarray(raw)
            if out is None:
                out = cp.empty((B, nfr // self.tavg, self.nfreq_out), cp.float32)
            NF = N // self.favg
            for c0 in range(0, self.nchan, self.chan_block):
                c1 = min(self.nchan, c0 + self.chan_block)
                x = unpack_ci4(raw[:, c0:c1], scale=1.0 / 8, xp=cp)  # (T, c, S, 2)
                P = cp.zeros((c1 - c0, nfr, N, B), cp.float32)
                for p in range(2):
                    xp_ = cp.ascontiguousarray(x[..., p].transpose(1, 0, 2))  # (c, T, S)
                    V = cp.matmul(xp_, self.W[c0:c1, p].transpose(0, 2, 1))  # (c, T, B)
                    F = cp.fft.fft(V.reshape(c1 - c0, nfr, N, B), axis=2)
                    P += (F.real**2 + F.imag**2).astype(cp.float32)
                P = cp.roll(P, N // 2, axis=2)
                P = P.reshape(c1 - c0, nfr // self.tavg, self.tavg, NF, self.favg, B).mean(axis=(2, 4))
                out[:, :, c0 * NF : c1 * NF] = P.transpose(3, 1, 0, 2).reshape(B, nfr // self.tavg, (c1 - c0) * NF)
        return out


def _twiddles() -> str:
    def table(name: str, n: int, m: int) -> str:
        v = ", ".join(
            f"{{{math.cos(-2 * math.pi * q / n):.9e}f, {math.sin(-2 * math.pi * q / n):.9e}f}}" for q in range(m)
        )
        return f"__constant__ float2 {name}[{m}] = {{{v}}};\n"

    return table("TW32", 32, 16) + table("TW128", 128, 128)


class TensorCoreBeamformer(Beamformer):
    """Fused tensor-core beamformer (int8 or int4 operands), ``nup`` = 32 or 128.

    Additional constraints: ``nstand % 32 == 0``; ``nup = 32``: ``tavg`` in {1, 2} or a multiple of 4,
    blocks a multiple of ``128 * max(1, tavg / 4)`` samples; ``nup = 128``: ``favg`` <= 8, blocks a
    multiple of ``128 * tavg`` samples. Beams are padded to a multiple of 64 internally.
    """

    def __init__(self, *args: Any, s4: bool = True, **kw: Any) -> None:
        super().__init__(*args, **kw)
        import cupy as cp

        self.cp, self.s4 = cp, bool(s4)
        self.name = "int4" if s4 else "int8"
        if self.nup not in (32, 128):
            raise ValueError("the tensor-core engines support nup = 32 or 128 (use engine='generic' otherwise)")
        if self.nstand % 32:
            raise ValueError("the tensor-core engines need nstand % 32 == 0")
        if self.nup == 32 and self.tavg > 2 and self.tavg % 4:
            raise ValueError("nup = 32: tavg must be 1, 2 or a multiple of 4")
        if self.nup == 128 and self.favg > 8:
            raise ValueError("nup = 128: favg must be <= 8")
        self.mrep = (self.tavg // 4 if self.tavg >= 4 else 1) if self.nup == 32 else self.tavg
        self.Kb = self.nstand if self.s4 else 2 * self.nstand
        kt, lds = (32, 48) if self.s4 else (64, 80)
        self.smem = max(_STAGES * 256 * lds, 8 * 32 * 36 * 8)
        if self.Kb % kt:
            raise ValueError("unsupported nstand for this engine")
        self.kname = f"fused_bf{self.nup}<{'true' if self.s4 else 'false'}, {self.favg}, {_STAGES}>"
        with cp.cuda.Device(self.device):
            src = _twiddles() + read_kernel_source("lwagt.timemachine.beamform.kernels", "bf.cu")
            mod = load_module(src, [self.kname, "unpack_i8", "repack_s4"], ("-std=c++17",))
            self._k = mod.get_function(self.kname)
            self._k.max_dynamic_shared_size_bytes = self.smem
            self._pack = mod.get_function("repack_s4" if self.s4 else "unpack_i8")
        self._A: Any = None
        self.Wd: Any = None
        self.scale = 1.0

    @property
    def block_multiple(self) -> int:
        return 128 * self.mrep

    def set_weights(self, W: ArrayLike) -> None:
        cp = self.cp
        Wn = cp.asnumpy(W) if isinstance(W, cp.ndarray) else np.asarray(W)
        nchan, npol, nbeam, nstand = Wn.shape
        if (nchan, npol, nstand) != (self.nchan, 2, self.nstand):
            raise ValueError("weights must be (nchan, 2, nbeam, nstand)")
        bpad = -(-nbeam // 64) * 64
        Wp = np.zeros((nchan, 2, bpad, nstand), np.complex64)
        Wp[:, :, :nbeam] = Wn
        Wq, Q = quantize_s4(Wp) if self.s4 else quantize_i8(Wp)
        with cp.cuda.Device(self.device):
            self.Wd = cp.asarray(Wq.view(np.int8))
        self.nbeam, self.bpad = nbeam, bpad
        self.scale = 1.0 / (64.0 * Q * Q)  # (8 Q)^-2: 4-bit samples / 8 and weights / Q, squared

    def form(self, raw: Any, out: Optional[Any] = None) -> Any:
        cp = self.cp
        if tuple(raw.shape[1:]) != (self.nchan, self.nstand, 2):
            raise ValueError(f"raw must have shape (T, {self.nchan}, {self.nstand}, 2), got {tuple(raw.shape)}")
        T = int(raw.shape[0])
        if T % self.block_multiple:
            raise ValueError(f"block length must be a multiple of {self.block_multiple}")
        if self.Wd is None:
            raise RuntimeError("call set_weights() first")
        with cp.cuda.Device(self.device):
            raw = cp.ascontiguousarray(cp.asarray(raw, cp.uint8))
            nA = self.nchan * 2 * T * self.Kb
            if self._A is None or self._A.size < nA:
                self._A = cp.empty(nA, cp.int8)
            nq = self.nstand // (8 if self.s4 else 4)
            tot = T * self.nchan * nq
            self._pack(((tot + 255) // 256,), (256,), (raw, self._A, np.int64(T), np.int32(self.nchan), np.int32(nq)))
            nout = T // (self.nup * self.tavg)
            Fo = self.nfreq_out
            full = cp.empty((self.bpad, nout, Fo), cp.float32)
            nblk = self.nchan * (T // (128 * self.mrep)) * (self.bpad // 64)
            args = (
                self._A, self.Wd, full, np.int32(T), np.int32(self.Kb), np.int32(self.bpad), np.int64(2 * self.bpad),
                np.int32(0), np.int32(self.tavg), np.int32(self.mrep), np.float32(self.scale), np.int32(0),
                np.int32(Fo), np.int64(nout * Fo), np.int32(0),
            )  # fmt: skip
            self._k((nblk,), (256,), args, shared_mem=self.smem)
            if out is None:
                return full[: self.nbeam]
            out[...] = full[: self.nbeam]
            return out


def _ktiled(*a: Any, **k: Any) -> Beamformer:
    from .ktiled import KTiledBeamformer

    return KTiledBeamformer(*a, **k)


#: Engine factories by name; see :func:`register_engine`.
ENGINES: dict[str, Callable[..., Beamformer]] = {
    "int4": lambda *a, **k: TensorCoreBeamformer(*a, s4=True, **k),
    "int8": lambda *a, **k: TensorCoreBeamformer(*a, s4=False, **k),
    "int4kt": _ktiled,
    "generic": GenericBeamformer,
    "numpy": NumpyBeamformer,
}


def register_engine(name: str, factory: Callable[..., Beamformer]) -> None:
    """Register (or replace) a beamformer engine: ``factory(nchan, nstand, nup=, tavg=, favg=, device=)``."""
    ENGINES[name] = factory


def make_beamformer(
    engine: str, nchan: int, nstand: int, nup: int = 32, tavg: int = 1, favg: int = 1, device: int = 0
) -> Beamformer:
    """Create a beamformer engine by name (``"int4"``, ``"int4kt"``, ``"int8"``, ``"generic"``, ``"numpy"`` or a registered one)."""
    if engine not in ENGINES:
        raise ValueError(f"unknown beamformer engine {engine!r}; available: {sorted(ENGINES)}")
    return ENGINES[engine](nchan, nstand, nup=nup, tavg=tavg, favg=favg, device=device)
