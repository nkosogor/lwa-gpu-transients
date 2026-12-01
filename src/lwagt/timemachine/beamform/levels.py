"""RFI / int8 epilogue of the beamformer -> int8 levels of the core dedispersion engine.

The core engine's prep pass (:meth:`lwagt.core.dedisp.engine.GpuEngine.prep`) normalises every channel,
clips samples and 64-sample blocks, applies a DM-0 time mask and zero-DM subtraction and quantises to int8
at decimations 1, 2, 4, 8, 16. Here the same work is split in two:

1. **Epilogue** (in the beamformer kernel, per output value, :meth:`KTiledBeamformer.form_levels
   <lwagt.timemachine.beamform.ktiled.KTiledBeamformer.form_levels>`): ``x`` (beam power, rounded to fp16)
   -> ``z = (x - mu) / sd`` -> ``|z| > chan_clip`` -> 0 -> ``q = rint(qscale z)`` (with the prep pass's
   fp16 rounding of ``z``), int8, time-major. The beam power never leaves the GPU in fp32.
2. **Finalize** (:meth:`LevelQuantizer.finalize`, per block of ``nt`` output samples and beam): 64-sample
   block clip, zero-DM subtraction and DM-0 time mask (:func:`lwagt.core.dedisp.dm0_mask`) from exact
   integer column sums, and the levels ``Q_d`` (channel-major, descending frequency), i.e. the input of
   :func:`lwagt.core.dedisp.search_levels` / :meth:`~lwagt.core.dedisp.engine.GpuEngine.load_levels`.

Statistics differ from the prep pass in one respect: they are **causal**. They are bootstrapped from one
fp32 pass (the prep pass's per-channel estimator, :func:`rfi_rowstats`) and then updated from the int8
stream of every block (3-sigma window, exponential average with factor ``alpha``) for the next block; the
prep pass uses the statistics of the block itself. With identical statistics the levels agree with the
prep pass to within one quantisation step (block-clip decisions at the threshold aside). A beam is
re-bootstrapped when a dead channel comes alive or a channel loses more than half of its samples.

:func:`levels_reference` is the NumPy definition of steps 1-2 for one block.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ...core.dedisp.reference import dm0_mask
from ...core.gpu import load_module, read_kernel_source

__all__ = ["LEVELS", "LevelQuantizer", "levels_reference"]

#: Decimations produced by the finalisation (those of the core engine).
LEVELS = (1, 2, 4, 8, 16)
_SQRT_HALF = np.float32(0.70710678)


def _module() -> Any:
    src = read_kernel_source("lwagt.core.dedisp.kernels", "common.cuh", "prep.cu") + read_kernel_source(
        "lwagt.timemachine.beamform.kernels", "levels.cu"
    )
    names = ["rfi_rowstats", "lv_block", "lv_levels", "lv_stats", "lv_isd"]
    return load_module(src, names, ("-std=c++17", "--use_fast_math"))  # the core engine's options


class LevelQuantizer:
    """Running statistics and finalisation of one beamformer output branch (N = 32 or 128).

    Parameters
    ----------
    nbeam
        Beams.
    nfreq
        Fine channels (``nchan * N``), ascending as produced by the beamformer.
    nt
        Output samples per block (a multiple of 128).
    qscale, chan_clip, time_clip
        As the core engine (:class:`~lwagt.core.dedisp.engine.EngineConfig`).
    zero_dm
        Zero-DM subtraction and DM-0 time mask (the core engine always applies them with ``rfi=True``).
    alpha
        Exponential-average factor of the statistics update (1 = replace by the last block's).
    nmin_frac
        A channel with fewer than ``nmin_frac * nt`` samples within 3 sigma flags its beam.
    device
        CUDA device.
    """

    def __init__(
        self,
        nbeam: int,
        nfreq: int,
        nt: int,
        *,
        qscale: float = 20.0,
        chan_clip: float = 5.0,
        time_clip: float = 5.0,
        zero_dm: bool = True,
        alpha: float = 0.125,
        nmin_frac: float = 0.5,
        device: int = 0,
    ) -> None:
        import cupy as cp

        if nt % 128 or nfreq % 32:
            raise ValueError("nt must be a multiple of 128 and nfreq of 32")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.cp = cp
        self.nbeam, self.nfreq, self.nt = int(nbeam), int(nfreq), int(nt)
        self.nrow = -(-self.nbeam // 64) * 64  # the beamformer's padded beam count
        self.qscale, self.chan_clip, self.time_clip = float(qscale), float(chan_clip), float(time_clip)
        self.zero_dm, self.alpha, self.device = bool(zero_dm), float(alpha), device
        if not 0.0 < nmin_frac <= 1.0:
            raise ValueError("nmin_frac must be in (0, 1]")
        self.nmin = int(nmin_frac * nt)
        with cp.cuda.Device(device):
            self._mod = _module()
            R, F = self.nrow, self.nfreq
            self.mu = cp.zeros((R, F), cp.float32)
            self.sd = cp.zeros((R, F), cp.float32)
            self.isd = cp.zeros((R, F), cp.float32)
            self.flags = cp.zeros(R, cp.uint32)
            self._colsum = cp.zeros((R, nt), cp.int32)
            self._n = cp.zeros((R, F), cp.int32)
            self._s1 = cp.zeros((R, F), cp.int32)
            self._s2 = cp.zeros((R, F), cp.int64)
            self._nblk = cp.zeros(1, cp.uint32)
        self._ready = np.zeros(self.nbeam, bool)

    def _k(self, name: str) -> Any:
        return self._mod.get_function(name)

    def needs_bootstrap(self) -> bool:
        """True if some beam has no statistics yet or was flagged (dead channel alive, channel lost)."""
        if not self._ready.all():
            return True
        return bool(self.flags[: self.nbeam].any())

    def bootstrap(self, P: Any, beams: Optional[ArrayLike] = None) -> None:
        """Per-(beam, channel) statistics from fp32 power ``P`` (>= nbeam, nt, nfreq) on the GPU.

        ``P`` must be scaled like the epilogue's input (the engine's ``power_scale``). Default ``beams``:
        those without statistics or flagged (all on the first call). Clears their flags.
        """
        cp = self.cp
        with cp.cuda.Device(self.device):
            if beams is None:
                fl = self.flags[: self.nbeam].get()
                beams = np.flatnonzero(~self._ready | (fl != 0))
            k = self._k("rfi_rowstats")
            for b in np.asarray(beams, np.int64):
                X = cp.ascontiguousarray(P[b].T).astype(cp.float16)  # (nfreq, nt), the prep pass's fp16 input
                k((self.nfreq,), (512,), (X, np.int64(X.shape[1]), np.int32(X.shape[1]), self.mu[b], self.sd[b]))
                self.flags[b] = 0
                self._ready[b] = True
            n = self.sd.size
            self._k("lv_isd")((-(-n // 256),), (256,), (self.sd, self.isd, np.int64(n)))

    def set_stats(self, mu: ArrayLike, sd: ArrayLike) -> None:
        """Set the statistics (nbeam, nfreq) explicitly (e.g. from another estimator)."""
        cp = self.cp
        with cp.cuda.Device(self.device):
            self.mu[: self.nbeam] = cp.asarray(mu, cp.float32)
            self.sd[: self.nbeam] = cp.asarray(sd, cp.float32)
            n = self.sd.size
            self._k("lv_isd")((-(-n // 256),), (256,), (self.sd, self.isd, np.int64(n)))
            self.flags[:] = 0
        self._ready[:] = True

    def finalize(self, q: Any, update: bool = True) -> dict[int, Any]:
        """Epilogue output -> int8 levels; then update the statistics for the next block.

        Parameters
        ----------
        q
            (nrow, nt, nfreq) int8 from the beamformer epilogue (modified in place by the block clip).
        update
            Update the statistics from this block.

        Returns
        -------
        dict
            ``{d: (nbeam, nfreq, nt / d) int8}`` CuPy, rows in descending frequency.
        """
        cp = self.cp
        R, F, nt, qs = self.nrow, self.nfreq, self.nt, self.qscale
        if tuple(q.shape) != (R, nt, F) or q.dtype != cp.int8:
            raise ValueError(f"q must be ({R}, {nt}, {F}) int8")
        with cp.cuda.Device(self.device):
            self._colsum.fill(0)
            self._k("lv_block")(
                (-(-F // 1024), R), (256,),
                (q, np.int64(nt * F), np.int32(nt), np.int32(F), np.int32(int(self.chan_clip * 8 * qs)),
                 np.int32(int(3 * qs)), self._colsum, self._n, self._s1, self._s2, self._nblk),
            )  # fmt: skip
            if self.zero_dm:
                s0 = (self._colsum.astype(cp.float32) / np.float32(F)) * np.float32(1.0 / qs)
                keep = (~dm0_mask(s0, None, self.time_clip)).astype(cp.float32)
            else:
                s0 = cp.zeros((R, nt), cp.float32)
                keep = cp.ones((R, nt), cp.float32)
            Q = {d: cp.empty((R, F, nt // d), cp.int8) for d in LEVELS}
            self._k("lv_levels")(
                (nt // 128, F // 32, R), (256,),
                (q, np.int64(nt * F), np.int32(nt), np.int32(F), s0, keep, np.float32(qs), *(Q[d] for d in LEVELS)),
            )  # fmt: skip
            if update:
                n = R * F
                self._k("lv_stats")(
                    (-(-n // 256),), (256,),
                    (self._n, self._s1, self._s2, self.mu, self.sd, self.isd, np.int32(R), np.int32(F), np.float32(qs),
                     np.int32(self.nmin), self.flags, np.float32(self.alpha)),
                )  # fmt: skip
            return {d: Q[d][: self.nbeam] for d in LEVELS}


def levels_reference(
    P: ArrayLike,
    mu: ArrayLike,
    sd: ArrayLike,
    *,
    qscale: float = 20.0,
    chan_clip: float = 5.0,
    time_clip: float = 5.0,
    zero_dm: bool = True,
) -> dict[int, NDArray[np.int8]]:
    """NumPy definition of the epilogue + finalisation for one block.

    Parameters
    ----------
    P
        (nbeam, nt, nfreq) beam power (scaled as the epilogue's input), ascending frequency.
    mu, sd
        (nbeam, nfreq) statistics.

    Returns
    -------
    dict
        ``{d: (nbeam, nfreq, nt / d) int8}``, rows in descending frequency.
    """
    x = np.asarray(P, np.float32).astype(np.float16).astype(np.float32)
    mu = np.asarray(mu, np.float32)[:, None, :]
    sd = np.asarray(sd, np.float32)[:, None, :]
    with np.errstate(divide="ignore"):
        isd = np.where(sd > 1e-6, np.float32(1.0) / (sd + np.float32(1e-12)), np.float32(0.0)).astype(np.float32)
    z = ((x - mu) * isd).astype(np.float32)
    z = np.where((isd == 0) | (np.abs(z) > chan_clip), np.float32(0.0), z)
    q = np.clip(np.rint(z.astype(np.float16).astype(np.float32) * np.float32(qscale)), -127, 127).astype(np.int32)
    B, nt, F = q.shape
    nb = nt // 64
    qb = q[:, : nb * 64].reshape(B, nb, 64, F)
    bad = np.abs(qb.sum(2)) > int(chan_clip * 8 * qscale)
    qb *= ~bad[:, :, None, :]
    if zero_dm:
        s0 = (q.sum(2).astype(np.float32) / np.float32(F)) * np.float32(1.0 / qscale)
        keep = (~dm0_mask(s0, None, time_clip)).astype(np.float32)
    else:
        s0 = np.zeros((B, nt), np.float32)
        keep = np.ones((B, nt), np.float32)
    v = (q.astype(np.float32) * np.float32(1.0 / qscale) - s0[:, :, None]) * keep[:, :, None]
    out = {}
    for d in LEVELS:
        if d > 1:
            v = (v[:, 0::2] + v[:, 1::2]) * _SQRT_HALF
        lv = np.clip(np.rint(v * np.float32(qscale)), -127, 127).astype(np.int8)
        out[d] = np.ascontiguousarray(lv.transpose(0, 2, 1)[:, ::-1])
    return out
