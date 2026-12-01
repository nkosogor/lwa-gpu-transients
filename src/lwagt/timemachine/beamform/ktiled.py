"""k-tiled int4 tensor-core beamformer (engine ``"int4kt"``): faster main loop, dual N = 32 / 128, int8 epilogue.

Same products as the ``"int4"`` engine (the N = 32 fp32 output is bit-identical), with

* a **k-tiled operand layout**: voltages (repacked on the GPU) and weights (converted once per
  :meth:`~KTiledBeamformer.set_weights`) are stored so that every 32-byte k-tile of a CTA's 128 rows is
  contiguous, and a persistent pipeline of 2 stages x 2 k-tiles (~2x faster than ``"int4"``);
* **dual N = 32 / 128** from one pass (:meth:`~KTiledBeamformer.form_dual`): the four 32-sample frames
  of a CTA form one 128-sample frame; output channel ``j`` of a coarse channel holds FFT bin
  ``(j + N / 2) % N`` (labels: :func:`~lwagt.timemachine.tbf.reader.fine_freqs` ``"shifted"``);
* an **RFI / int8 epilogue** (:meth:`~KTiledBeamformer.form_levels`): per-(beam, fine channel)
  normalisation, clipping and int8 quantisation in the output step, finalised into the core
  dedispersion engine's int8 levels by :class:`~lwagt.timemachine.beamform.levels.LevelQuantizer`
  (search them with :func:`lwagt.core.dedisp.search_levels`).

Constraints: ``tavg = 1``; ``nup = 32`` with ``favg`` in {1, 2, 4} or ``nup = 128`` with ``favg = 1``;
``nstand % 32 == 0``; blocks a multiple of 128 samples. Requires compute capability >= 8.0.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ...core.gpu import load_module, read_kernel_source
from .engine import Beamformer, _twiddles
from .weights import quantize_s4

__all__ = ["KTiledBeamformer", "to_ktiled"]

M_Q32, M_N128, M_Q128, M_NO32 = 1, 2, 4, 8
_SMEM = 2 * 2 * 256 * 32 + 8 * 32 * 32 * 8  # pipeline (2 stages x 2 k-tiles) + 8 per-warp C tiles


def to_ktiled(X: ArrayLike) -> NDArray:
    """GEMM operand (nchan, 2, rows, K) bytes -> k-tiled layout (nchan, 2, K / 32, rows, 32)."""
    X = np.asarray(X)
    nchan, npol, rows, K = X.shape
    if K % 32:
        raise ValueError("K must be a multiple of 32")
    return np.ascontiguousarray(X.reshape(nchan, npol, rows, K // 32, 32).transpose(0, 1, 3, 2, 4))


class KTiledBeamformer(Beamformer):
    """int4 tensor-core beamformer with a k-tiled operand layout (see the module docstring).

    Parameters
    ----------
    nchan, nstand, nup, tavg, favg, device
        As :class:`~lwagt.timemachine.beamform.engine.Beamformer`.
    power_scale
        Power of two multiplying the beam power before the epilogue's fp16 rounding (keeps real data,
        whose power reaches ~5e4 in the fp32 units, far from the fp16 limit of 65504). It cancels in the
        normalisation; the fp32 outputs of :meth:`form` and :meth:`form_dual` are not scaled.
    """

    name = "int4kt"

    def __init__(
        self,
        nchan: int,
        nstand: int,
        nup: int = 32,
        tavg: int = 1,
        favg: int = 1,
        device: int = 0,
        *,
        power_scale: float = 2.0**-6,
    ) -> None:
        super().__init__(nchan, nstand, nup=nup, tavg=tavg, favg=favg, device=device)
        import cupy as cp

        self.cp = cp
        if nup not in (32, 128):
            raise ValueError("engine 'int4kt' supports nup = 32 or 128")
        if tavg != 1:
            raise ValueError("engine 'int4kt' supports tavg = 1 only (use 'int4' for time averaging)")
        if nup == 32 and favg not in (1, 2, 4):
            raise ValueError("engine 'int4kt', nup = 32: favg must be 1, 2 or 4")
        if nup == 128 and favg != 1:
            raise ValueError("engine 'int4kt', nup = 128: favg must be 1")
        if nstand % 32:
            raise ValueError("engine 'int4kt' needs nstand % 32 == 0")
        if not (power_scale > 0 and math.frexp(power_scale)[0] == 0.5):
            raise ValueError("power_scale must be a positive power of two")
        self.power_scale = float(power_scale)
        self._src = _twiddles() + read_kernel_source("lwagt.timemachine.beamform.kernels", "bf.cu", "bf_kt.cu")
        with cp.cuda.Device(device) as dev:
            self.nsm = int(dev.attributes["MultiProcessorCount"])
            if int(dev.compute_capability) < 80:
                raise RuntimeError("engine 'int4kt' needs compute capability >= 8.0")
        self._kern: dict[str, Any] = {}
        self._pack: Any = None
        self._A: Any = None
        self.Wd: Any = None
        self.bpad = 0
        self.scale = 1.0

    @property
    def block_multiple(self) -> int:
        return 128

    def _kernel(self, mode: int, favg: int) -> Any:
        name = f"bf_kt<{mode}, {favg}>"
        k = self._kern.get(name)
        if k is None:
            with self.cp.cuda.Device(self.device):
                mod = load_module(self._src, [name, "repack_s4_kt"], ("-std=c++17",))
                k = mod.get_function(name)
                k.max_dynamic_shared_size_bytes = _SMEM
                self._pack = self._pack or mod.get_function("repack_s4_kt")
            self._kern[name] = k
        return k

    def set_weights(self, W: ArrayLike) -> None:
        cp = self.cp
        Wn = cp.asnumpy(W) if isinstance(W, cp.ndarray) else np.asarray(W)
        nchan, npol, nbeam, nstand = Wn.shape
        if (nchan, npol, nstand) != (self.nchan, 2, self.nstand):
            raise ValueError("weights must be (nchan, 2, nbeam, nstand)")
        bpad = -(-nbeam // 64) * 64
        Wp = np.zeros((nchan, 2, bpad, nstand), np.complex64)
        Wp[:, :, :nbeam] = Wn
        Wq, Q = quantize_s4(Wp)
        with cp.cuda.Device(self.device):
            self.Wd = cp.asarray(to_ktiled(Wq).view(np.int8))
        self.nbeam, self.bpad = nbeam, bpad
        self.scale = 1.0 / (64.0 * Q * Q)  # (8 Q)^-2: 4-bit samples / 8 and weights / Q, squared

    # ------------------------------------------------------------------------------------------ internals
    def _repack(self, raw: Any) -> int:
        cp = self.cp
        if tuple(raw.shape[1:]) != (self.nchan, self.nstand, 2):
            raise ValueError(f"raw must have shape (T, {self.nchan}, {self.nstand}, 2), got {tuple(raw.shape)}")
        T = int(raw.shape[0])
        if T % 128:
            raise ValueError("block length must be a multiple of 128")
        if self.Wd is None:
            raise RuntimeError("call set_weights() first")
        self._kernel(0, 1)  # module (and the repack kernel) loaded
        raw = cp.ascontiguousarray(cp.asarray(raw, cp.uint8))
        nA = self.nchan * 2 * T * self.nstand
        if self._A is None or self._A.size < nA:
            self._A = cp.empty(nA, cp.int8)
        nq = self.nstand // 8
        tot = T * self.nchan * nq
        self._pack(((tot + 255) // 256,), (256,), (raw, self._A, np.int64(T), np.int32(self.nchan), np.int32(nq)))
        return T

    def _launch(
        self, T: int, mode: int, favg: int = 1, scale: Optional[float] = None, *, out: Any = None, q: Any = None,
        out128: Any = None, q128: Any = None, rfi32: Any = None, rfi128: Any = None,
    ) -> None:  # fmt: skip
        z = np.uint64(0)
        sc = self.scale if scale is None else scale
        Fo, Fo128 = self.nchan * 32 // favg, self.nchan * 128
        st32 = (rfi32.mu, rfi32.isd, np.int64(rfi32.nfreq)) if rfi32 is not None else (z, z, np.int64(0))
        st128 = (rfi128.mu, rfi128.isd, np.int64(rfi128.nfreq)) if rfi128 is not None else (z, z, np.int64(0))
        flags = (rfi32.flags if rfi32 is not None else z, rfi128.flags if rfi128 is not None else z)
        r = rfi32 if rfi32 is not None else rfi128
        cc, qs = (r.chan_clip, r.qscale) if r is not None else (0.0, 0.0)
        if rfi32 is not None and rfi128 is not None and (rfi32.chan_clip, rfi32.qscale) != (cc, qs):
            raise ValueError("both branches must use the same chan_clip and qscale")
        ntiles = self.nchan * (T // 128) * (self.bpad // 64)
        args = (
            self._A, self.Wd, np.int32(T), np.int32(self.nstand), np.int32(self.nchan), np.int32(self.bpad),
            np.float32(sc), np.float32(sc),
            out if out is not None else z, q if q is not None else z, np.int32(Fo), np.int64((T // 32) * Fo),
            out128 if out128 is not None else z, q128 if q128 is not None else z, np.int32(Fo128),
            np.int64((T // 128) * Fo128), *st32, *st128, *flags, np.float32(cc), np.float32(qs),
        )  # fmt: skip
        self._kernel(mode, favg)((min(self.nsm, ntiles),), (256,), args, shared_mem=_SMEM)

    def _empty(self, n: int, F: int, dtype: Any = None) -> Any:
        return self.cp.empty((self.bpad, n, F), dtype or self.cp.float32)

    # ------------------------------------------------------------------------------------------ products
    def form(self, raw: Any, out: Optional[Any] = None) -> Any:
        """Beamform a block (T, nchan, nstand, 2) uint8 -> (nbeam, T / nup, nfreq_out) float32 (CuPy)."""
        with self.cp.cuda.Device(self.device):
            T = self._repack(raw)
            if self.nup == 32:
                full = self._empty(T // 32, self.nfreq_out)
                self._launch(T, 0, self.favg, out=full)
            else:
                full = self._empty(T // 128, self.nfreq_out)
                self._launch(T, M_N128 | M_NO32, out128=full)
            if out is None:
                return full[: self.nbeam]
            out[...] = full[: self.nbeam]
            return out

    def form_dual(self, raw: Any) -> tuple[Any, Any]:
        """N = 32 and N = 128 power from one pass (``favg = 1``).

        Returns
        -------
        (P32, P128)
            CuPy float32 (nbeam, T / 32, nchan * 32) and (nbeam, T / 128, nchan * 128), fftshifted
            (channel ``j`` <- bin ``(j + N / 2) % N`` of each coarse channel).
        """
        if self.favg != 1:
            raise ValueError("form_dual needs favg = 1")
        with self.cp.cuda.Device(self.device):
            T = self._repack(raw)
            P32, P128 = self._empty(T // 32, self.nchan * 32), self._empty(T // 128, self.nchan * 128)
            self._launch(T, M_N128, out=P32, out128=P128)
            return P32[: self.nbeam], P128[: self.nbeam]

    def level_quantizer(self, nup: int, nt: int, **kw: Any) -> Any:
        """A :class:`~lwagt.timemachine.beamform.levels.LevelQuantizer` for this engine's beams.

        ``nup`` (32 or 128) selects the branch, ``nt`` = output samples per block (``T / nup``); other keyword
        arguments are passed on (``qscale``, ``chan_clip``, ``time_clip``, ``zero_dm``, ``alpha``).
        """
        from .levels import LevelQuantizer

        if self.Wd is None:
            raise RuntimeError("call set_weights() first")
        if nup not in (32, 128):
            raise ValueError("nup must be 32 or 128")
        return LevelQuantizer(self.nbeam, self.nchan * nup, nt, device=self.device, **kw)

    def form_levels(self, raw: Any, rfi32: Any = None, rfi128: Any = None) -> dict[int, dict[int, Any]]:
        """Beamform with the RFI / int8 epilogue and finalise into dedispersion levels.

        Parameters
        ----------
        raw
            (T, nchan, nstand, 2) uint8 block; ``T`` a multiple of 4096 (N = 32) or 16384 (N = 128).
        rfi32, rfi128
            :class:`~lwagt.timemachine.beamform.levels.LevelQuantizer` of the N = 32 and / or N = 128 branch
            (from :meth:`level_quantizer`), holding the running statistics. Statistics that are missing or
            flagged (a dead channel came alive, a channel lost its samples) are bootstrapped from an fp32
            pass over this block first.

        Returns
        -------
        dict
            ``{N: {d: (nbeam, nchan * N, T / N / d) int8}}`` for the requested branches: channel-major
            levels with rows in **descending** frequency, ready for :func:`lwagt.core.dedisp.search_levels`.
        """
        if rfi32 is None and rfi128 is None:
            raise ValueError("give rfi32 and / or rfi128")
        if self.favg != 1:
            raise ValueError("form_levels needs favg = 1")
        cp = self.cp
        with cp.cuda.Device(self.device):
            T = self._repack(raw)
            for r, n in ((rfi32, 32), (rfi128, 128)):
                if r is not None and (
                    r.nt != T // n or r.nfreq != self.nchan * n or r.nbeam != self.nbeam or r.device != self.device
                ):
                    raise ValueError(
                        f"N = {n} quantizer does not match: block gives ({self.nbeam}, {T // n}, {self.nchan * n})"
                    )
            boot = [r for r in (rfi32, rfi128) if r is not None and r.needs_bootstrap()]
            if boot:
                ps = self.scale * self.power_scale
                if rfi32 in boot and rfi128 in boot:
                    P32, P128 = self._empty(T // 32, self.nchan * 32), self._empty(T // 128, self.nchan * 128)
                    self._launch(T, M_N128, scale=ps, out=P32, out128=P128)
                    rfi32.bootstrap(P32)
                    rfi128.bootstrap(P128)
                elif rfi32 in boot:
                    P32 = self._empty(T // 32, self.nchan * 32)
                    self._launch(T, 0, scale=ps, out=P32)
                    rfi32.bootstrap(P32)
                else:
                    P128 = self._empty(T // 128, self.nchan * 128)
                    self._launch(T, M_N128 | M_NO32, scale=ps, out128=P128)
                    rfi128.bootstrap(P128)
                P32 = P128 = None
            q32 = self._empty(T // 32, self.nchan * 32, cp.int8) if rfi32 is not None else None
            q128 = self._empty(T // 128, self.nchan * 128, cp.int8) if rfi128 is not None else None
            mode = (M_Q32 if rfi32 is not None else M_NO32) | (M_N128 | M_Q128 if rfi128 is not None else 0)
            self._launch(T, mode, scale=self.scale * self.power_scale, q=q32, q128=q128, rfi32=rfi32, rfi128=rfi128)
            out = {}
            if rfi32 is not None:
                out[32] = rfi32.finalize(q32)
            if rfi128 is not None:
                out[128] = rfi128.finalize(q128)
            return out
