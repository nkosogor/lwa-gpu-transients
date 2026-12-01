"""GPU dedispersion + single-pulse search engine (CuPy + CUDA kernels compiled at run time).

Pipeline per beam
-----------------
*Prep pass* (once, full resolution, blocks of ``prep_block`` samples): fp16 block on the GPU ->
optional user preprocessing (e.g. :func:`lwagt.core.rfi.highpass` and :func:`lwagt.core.rfi.clean`)
-> fast RFI pass (per-channel robust normalise + clip, 64-sample block clip, DM-0 time mask,
zero-DM subtraction) -> int8 quantisation ``q = rint(qscale * z)`` at decimations 1, 2, 4, ... (sum
of ``d`` samples / sqrt(d), so every level has unit variance) -> copied to pinned host memory.

*Level passes* (per decimation ``d``, chunks of ``chunk`` level samples): the int8 input window
lives in a GPU ring buffer (only ``chunk`` new columns are copied per chunk, asynchronously on a
copy stream while the previous chunk computes). Dedispersion is the 3-stage subband scheme of
:class:`~lwagt.core.dedisp.subband.SubbandPlan` with one generic shift-and-sum kernel (int8 inputs
and intermediates scaled by ``qmid``, packed half2 accumulation, fp16 output; stages A and B use
double-buffered ``cp.async`` staging). Search: running-mean baseline from block sums fused into
the last stage, per-chunk robust boxcar statistics *per width* (plain + 3-sigma clipped pass on
every ``stats_stride``-th 2048-sample tile), best-width S/N per sample, threshold, GPU candidate list.

Validated configuration: int8 intermediates with scale 8
(clip at 15.9 sigma per intermediate subband; scale 16 clipped the brightest pulsar pulses).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..candidates.table import CANDIDATE_DTYPE, empty_candidates
from ..gpu import load_module, read_kernel_source
from .physics import delay_samples_per_dm
from .plan import DMPlan, Segment
from .reference import dm0_mask
from .subband import SubbandPlan

log = logging.getLogger(__name__)

__all__ = ["ArraySource", "EngineConfig", "GpuEngine"]

#: source(t0, n, X, stream): fill X[:, :n] (fp16, (nchan, prep_block) on the GPU) with native samples [t0, t0 + n).
Source = Callable[[int, int, Any, Any], None]

TILE = 2048  # search tile (samples)
BB = 64  # baseline block (samples)
SPT = 8  # output samples per thread in the shift-and-sum kernel (TT = 2048)
RPS_AB = 2  # input rows per staging round, stages A/B (cp.async kernel)
RPS_C = 4  # input rows per staging round, stage C
NGB = 16  # medium groups per CTA, stage B
NCP = 2  # shifted prefix copies in the detection kernel
MAX_WIDTH = 256  # largest boxcar (decimated samples) supported by the search kernels
MAX_NW = 16  # largest number of widths


def _even(x: int) -> int:
    return x + (x & 1)


def _r16(x: int) -> int:
    return -(-x // 16) * 16


def _pad_cols(a: NDArray, mult: int) -> NDArray:
    n = a.shape[-1]
    m = -(-n // mult) * mult
    if m == n:
        return np.ascontiguousarray(a)
    return np.ascontiguousarray(np.concatenate([a, np.repeat(a[..., -1:], m - n, -1)], -1))


def _spread(off: NDArray, ng: int) -> int:
    sp = 0
    for b0 in range(0, off.shape[1], ng):
        blk = off[:, b0 : b0 + ng]
        if blk.shape[1]:
            sp = max(sp, int((blk.max(1) - blk.min(1)).max()))
    return sp


@dataclass
class EngineConfig:
    """Tunables of :class:`GpuEngine` (defaults = validated recommended configuration).

    Attributes
    ----------
    chunk
        Output samples per level chunk (statistics are per chunk).
    prep_block
        Native samples per prep-pass block (statistics of the fast RFI pass are per block).
    ng1
        Coarse DM groups per stage-A launch (8 or 16).
    threshold
        Detection threshold (S/N).
    stats_stride
        Robust statistics use every ``stats_stride``-th 2048-sample tile.
    detrend
        Running-mean baseline window (samples).
    cand_cap
        Capacity of the per-chunk GPU candidate list.
    qscale
        int8 quantisation scale of the input (``q = rint(qscale * z)``).
    qmid
        Scale of the int8 stage-A/B intermediates.
    rfi
        Run the fast RFI pass in the prep pass. If False, the input must already be normalised
        (zero mean, unit variance per channel).
    chan_clip, time_clip
        Sample / block clip and DM-0 time-mask thresholds (robust sigma) of the fast RFI pass.
    max_fine
        Cap on fine DMs per medium group (stage-C lane packing).
    overlap1
        Stage-A output overhead assumed by the automatic subband choice.
    device
        CUDA device index.
    """

    chunk: int = 65536
    prep_block: int = 65536
    ng1: int = 16
    threshold: float = 6.0
    stats_stride: int = 4
    detrend: int = 4096
    cand_cap: int = 1 << 24
    qscale: float = 20.0
    qmid: float = 8.0
    rfi: bool = True
    chan_clip: float = 5.0
    time_clip: float = 5.0
    max_fine: int = 32
    overlap1: float = 0.15
    device: int = 0

    def validate(self) -> None:
        """Raise ``ValueError`` for unsupported settings."""
        if self.ng1 not in (8, 16):
            raise ValueError("ng1 must be 8 or 16")
        if self.chunk % 16 or self.prep_block % 16 or self.chunk <= 0 or self.prep_block <= 0:
            raise ValueError("chunk and prep_block must be positive multiples of 16")
        if self.stats_stride < 1:
            raise ValueError("stats_stride must be >= 1")


class _Timer:
    """Accumulates CUDA-event GPU time per label on one stream."""

    def __init__(self, cp: Any, stream: Any) -> None:
        self.cp, self.s = cp, stream
        self.pend: list = []
        self.t: dict[str, float] = {}

    def ev(self) -> Any:
        e = self.cp.cuda.Event()
        e.record(self.s)
        return e

    def add(self, k: str, e0: Any) -> None:
        self.pend.append((k, e0, self.ev()))

    def flush(self) -> None:
        self.s.synchronize()
        for k, a, b in self.pend:
            self.t[k] = self.t.get(k, 0.0) + self.cp.cuda.get_elapsed_time(a, b) / 1e3
        self.pend = []


class _SegmentTables:
    """GPU offset tables of one segment (3-stage subband plan) for output chunks of ``T`` level samples."""

    def __init__(
        self, cp: Any, seg: Segment, freqs: NDArray, tsamp: float, T: int, eps: float, cfg: EngineConfig, dm_off: int
    ) -> None:
        self.seg = seg
        self.d = seg.d
        self.dms = np.asarray(seg.dms)
        self.widths = np.asarray(seg.widths, np.int32)
        self.nw = len(self.widths)
        if self.widths.max() > MAX_WIDTH or self.nw > MAX_NW:
            raise ValueError(
                f"segment d={seg.d}: {self.nw} widths up to {self.widths.max()} samples; the GPU search supports "
                f"<= {MAX_NW} widths of <= {MAX_WIDTH} samples (reduce wmax or use a coarser plan)"
            )
        k = delay_samples_per_dm(freqs, tsamp * self.d)
        t0 = time.time()
        self.hp = hp = SubbandPlan(k, self.dms, eps=eps, max_fine=cfg.max_fine, overlap1=cfg.overlap1)
        self.lo_max = int((self.widths.max() - 1) // 2)
        self.hi_max = int(self.widths.max() // 2)
        self.T = T
        self.To = _even(T + self.lo_max + self.hi_max)
        self.ng1 = ng1 = cfg.ng1
        n1 = len(hp.G1)
        self.n1 = n1
        self.nchan = hp.nchan
        nmed = np.array([len(x) for x in hp.G2_of_G1])
        self.nmed_max = M = int(nmed.max())
        nf = np.zeros(n1 * M, np.int32)
        for g1, ids in enumerate(hp.G2_of_G1):
            for m, g2 in enumerate(ids):
                nf[g1 * M + m] = len(hp.G2[g2])
        self.nf_max = F = int(nf.max())
        # skew: stage-B outputs only span To + spread of stage C
        off3p, skew2 = [], []
        for g2 in range(len(hp.G2)):
            o3 = hp.off3[g2]
            sk = o3.min(1)
            off3p.append(o3 - sk[:, None])
            skew2.append(sk)
        sub2_of_sub1 = np.repeat(np.arange(hp.nsub2), np.diff(hp.seg2))
        self.NGC = 16 if F > 8 else 8
        Mp = -(-M // NGB) * NGB
        Fp = -(-F // self.NGC) * self.NGC
        OFF2 = np.zeros((n1, hp.nsub1, Mp), np.int32)
        OFF3 = np.zeros((n1 * M, hp.nsub2, Fp), np.int32)
        ROWDM = -np.ones(n1 * M * F, np.int32)
        ROWSH = np.zeros(n1 * M * F, np.int32)
        for g1, ids in enumerate(hp.G2_of_G1):
            cols = []
            for m, g2 in enumerate(ids):
                cols.append(hp.off2[g2] + skew2[g2][sub2_of_sub1])
                o3 = _pad_cols(off3p[g2], Fp) if off3p[g2].shape[1] < Fp else off3p[g2]
                OFF3[g1 * M + m] = o3
                fine = hp.G2[g2]
                r0 = (g1 * M + m) * F
                ROWDM[r0 : r0 + len(fine)] = fine + dm_off
                ROWSH[r0 : r0 + len(fine)] = hp.base3[fine]
            OFF2[g1] = _pad_cols(np.stack(cols, 1), Mp)[:, :Mp] if len(cols) < Mp else np.stack(cols, 1)
        self.R3 = int(max(o.max() for o in off3p))
        self.L2 = _r16(self.To + self.R3 + 2)
        # stage-A output windows per (coarse group, subband): only what stage B reads
        YLO = np.zeros((n1, hp.nsub1), np.int64)
        YHI = np.zeros((n1, hp.nsub1), np.int64)
        for g1, ids in enumerate(hp.G2_of_G1):
            cols2 = OFF2[g1][:, : len(ids)]
            YLO[g1] = cols2.min(1) & ~1
            YHI[g1] = cols2.max(1) + self.L2 + 2
            OFF2[g1] -= YLO[g1][:, None].astype(np.int32)
        self.LY = _r16(int((YHI - YLO).max()))
        self.L1abs = _even(int(YHI.max()) + 2)
        self.R1 = int(hp.off1.max())
        self.L1 = self.LY
        self.Mp, self.Fp = Mp, Fp
        OFF1p = _pad_cols(hp.off1, 16)
        self.msA, self.msB, self.msC = [], [], []
        for g0 in range(0, n1, ng1):
            self.msA.append(_spread(OFF1p[:, g0 : g0 + ng1], min(16, ng1)))
            self.msB.append(max(_spread(OFF2[g], NGB) for g in range(g0, min(n1, g0 + ng1))))
            self.msC.append(max(_spread(OFF3[b], self.NGC) for b in range(g0 * M, min(n1, g0 + ng1) * M)))
        self.rows_blk = ng1 * M * F
        self.Tin = _even(self.L1abs + self.R1 + 2)
        # device tables
        self.OFF1 = cp.asarray(OFF1p)
        self.YLO = cp.asarray(YLO.astype(np.int32))
        self.NMED = cp.asarray(nmed.astype(np.int32))
        self.NF = cp.asarray(nf)
        self.OFF2 = cp.asarray(OFF2)
        self.OFF3 = cp.asarray(OFF3)
        self.ROWDM = cp.asarray(ROWDM)
        self.ROWSH = cp.asarray(ROWSH)
        self.seg1 = cp.asarray(hp.seg1.astype(np.int32))
        self.seg2 = cp.asarray(hp.seg2.astype(np.int32))
        self.one = cp.asarray(np.array([0, hp.nsub2], np.int32))
        self.widths_d = cp.asarray(self.widths)
        self.osA = 1.0 / (cfg.qscale * math.sqrt(self.nchan / hp.nsub1))
        self.osB = 1.0 / math.sqrt(hp.nsub1 / hp.nsub2)
        self.osC = 1.0 / math.sqrt(hp.nsub2)
        cp.cuda.Device().synchronize()
        log.info(
            "segment d=%d DM %.2f-%.2f ndm=%d nw=%d %s Tin=%d spread A/B/C=%d/%d/%d plan %.1fs",
            self.d, seg.dm_lo, seg.dm_hi, len(self.dms), self.nw, hp.describe(), self.Tin,
            max(self.msA), max(self.msB), max(self.msC), time.time() - t0,
        )  # fmt: skip


def _kernel_names(ng1: int) -> list[str]:
    names = []
    for ng in sorted({8, ng1}):
        names.append(f"ssum3<{ng},{SPT},{RPS_AB},1,1,i8>")  # stage A (ring input, windowed int8 output)
    names.append(f"ssum3<{NGB},{SPT},{RPS_AB},0,0,i8>")  # stage B
    for ng in (8, 16):
        names.append(f"ssum2<{ng},{SPT},{RPS_C},i8,0,2,__half>")  # stage C (+ block sums)
    names += ["rfi_apply_q<8>", "rfi_apply_q<16>", f"bdet3<{NCP}>"]
    names += ["rfi_rowstats", "rfi_norm_clip", "bline", "boxs2"]
    return names


class GpuEngine:
    """Multi-resolution dedispersion + single-pulse search on one GPU.

    Parameters
    ----------
    freqs_mhz
        Channel frequencies (MHz), **descending** (row order of the input).
    nt
        Number of native samples (multiple of 16).
    tsamp
        Native sampling time (s).
    plan
        DM plan (:func:`~lwagt.core.dedisp.plan.make_plan`); decimations up to 16.
    config
        Engine tunables.

    Examples
    --------
    >>> eng = GpuEngine(freqs, nt, tsamp, plan)                      # doctest: +SKIP
    >>> cands = eng.run(ArraySource(data, eng.config.prep_block))     # doctest: +SKIP
    """

    def __init__(
        self, freqs_mhz: ArrayLike, nt: int, tsamp: float, plan: DMPlan, config: Optional[EngineConfig] = None
    ) -> None:
        import cupy as cp

        self.cp = cp
        self.config = cfg = config or EngineConfig()
        cfg.validate()
        cp.cuda.Device(cfg.device).use()
        self.freqs = np.asarray(freqs_mhz, np.float64)
        if np.any(np.diff(self.freqs) > 0):
            raise ValueError("channels must be sorted by descending frequency")
        if nt % 16:
            raise ValueError("nt must be a multiple of 16")
        self.nchan, self.nt, self.ts = len(self.freqs), int(nt), float(tsamp)
        self.plan = plan
        self.levels = plan.levels
        if max(self.levels) > 16:
            raise ValueError("the GPU engine supports decimations up to 16")
        self.cs = cp.cuda.Stream(non_blocking=True)  # compute
        self.xs = cp.cuda.Stream(non_blocking=True)  # host-to-device copies
        self.tm = _Timer(cp, self.cs)
        src = read_kernel_source("lwagt.core.dedisp.kernels", "common.cuh", "shift_sum.cu", "prep.cu", "search.cu")
        t0 = time.time()
        self._mod = load_module(src, _kernel_names(cfg.ng1), ("-std=c++17", "--use_fast_math"))
        self.compile_s = time.time() - t0
        self._fin0, self._fin2 = _finalisers(cp)
        offs = np.cumsum([0] + [s.ndm for s in plan.segments])
        self.seg_of_dm = np.repeat(np.arange(len(plan.segments)), [s.ndm for s in plan.segments])
        self.all_dms = plan.all_dms
        self.tables: dict[int, list[_SegmentTables]] = {}
        for d in self.levels:
            self.tables[d] = [
                _SegmentTables(cp, s, self.freqs, self.ts, cfg.chunk, plan.eps, cfg, int(offs[i]))
                for i, s in enumerate(plan.segments)
                if s.d == d
            ]
        self.counter = cp.zeros(1, cp.uint64)
        self.cands = cp.empty((cfg.cand_cap, 4), cp.int32)
        self._dummy = cp.zeros(4, cp.float32)
        self.found: list[tuple[int, NDArray]] = []
        self.Q: dict[int, tuple[Any, NDArray]] = {}
        self.wall: dict[str, float] = {}
        self.rfi_masked = 0
        self._prepared = False
        cp.cuda.Device().synchronize()

    # ------------------------------------------------------------------------------------------ helpers
    def K(self, name: str) -> Any:
        """Compiled kernel ``name``."""
        return self._mod.get_function(name)

    @property
    def timers(self) -> dict[str, float]:
        """Accumulated GPU time (s) per stage (CUDA events)."""
        return dict(self.tm.t)

    def _alloc_host(self) -> None:
        cp = self.cp
        for d in self.levels:
            n = self.nchan * (self.nt // d)
            if d not in self.Q:
                mem = cp.cuda.alloc_pinned_memory(max(n, 1))
                self.Q[d] = (mem, np.frombuffer(mem, np.int8, n).reshape(self.nchan, self.nt // d))

    # ------------------------------------------------------------------------------------------ prep
    def prep(self, source: Source, preprocess: Optional[Callable[[Any], None]] = None) -> None:
        """Prep pass: read all data through ``source``, clean, quantise and store every level.

        Parameters
        ----------
        source
            ``source(t0, n, X, stream)`` fills ``X[:, :n]`` (fp16 GPU array of shape
            ``(nchan, prep_block)``) with native samples ``[t0, t0 + n)`` and returns when done.
        preprocess
            Optional in-place GPU preprocessing of each block ``X[:, :n]`` (runs on the compute
            stream before the fast RFI pass), e.g. a running-median high-pass and the full RFI chain.
        """
        cp, cfg = self.cp, self.config
        Tp = cfg.prep_block
        Dk = 16 if max(self.levels) > 8 else 8
        self._alloc_host()
        nC = self.nchan
        X = cp.empty((nC, Tp), cp.float16)
        Qb = {d: cp.empty((nC, Tp // d), cp.int8) for d in (1, 2, 4, 8, 16)}
        mu = cp.empty(nC, cp.float32)
        sd = cp.empty(nC, cp.float32)
        colsum = cp.empty(Tp, cp.float32)
        nclip = cp.zeros(1, cp.uint64)
        tm, s = self.tm, self.cs
        t_wall = time.time()
        masked = cp.zeros((), cp.int64)
        for t0 in range(0, self.nt, Tp):
            n = min(Tp, self.nt - t0)
            n16 = -(-n // 16) * 16
            with s:
                if n16 > n:
                    X[:, n:n16] = 0
            source(t0, n, X, s)
            if preprocess is not None:
                e0 = tm.ev()
                with s:
                    preprocess(X[:, :n])
                tm.add("preprocess", e0)
            L = n16
            e0 = tm.ev()
            with s:
                if cfg.rfi:
                    self.K("rfi_rowstats")((nC,), (512,), (X, np.int64(Tp), np.int32(n), mu, sd), stream=s)
                    colsum.fill(0)
                    RBk, B = 32, 64
                    nb = n // B
                    self.K("rfi_norm_clip")(
                        (-(-L // 256), -(-nC // RBk)), (256,),
                        (X, np.int64(Tp), np.int32(L), np.int32(nC), np.int32(RBk), mu, sd,
                         np.float32(cfg.chan_clip), np.int32(nb * B), colsum, nclip),
                        stream=s,
                    )  # fmt: skip
                    s0 = colsum[:L] / nC
                    tmask = dm0_mask(s0, n, cfg.time_clip, B)
                    keep = (~tmask).astype(cp.float32)
                    masked += tmask[:n].sum()
                else:
                    s0 = cp.zeros(L, cp.float32)
                    keep = cp.ones(L, cp.float32)
                    keep[n:] = 0
            tm.add("rfi", e0)
            e0 = tm.ev()
            self.K(f"rfi_apply_q<{Dk}>")(
                (-(-L // (256 * Dk)), nC), (256,),
                (X, np.int64(Tp), np.int32(L), s0, keep, np.float32(cfg.qscale), Qb[1], Qb[2], Qb[4], Qb[8], Qb[16]),
                stream=s,
            )  # fmt: skip
            tm.add("quant", e0)
            e0 = tm.ev()
            for d in self.levels:
                nd = min(L // d, self.nt // d - t0 // d)
                if nd <= 0:
                    continue
                host = self.Q[d][1]
                cp.cuda.runtime.memcpy2DAsync(
                    host.ctypes.data + t0 // d, self.nt // d, Qb[d].data.ptr, L // d, nd, nC,
                    cp.cuda.runtime.memcpyDeviceToHost, s.ptr,
                )  # fmt: skip
            tm.add("d2h", e0)
            tm.flush()
        self.rfi_masked = int(masked.get())
        self.wall["prep"] = time.time() - t_wall
        self._prepared = True
        del X, Qb
        cp.get_default_memory_pool().free_all_blocks()

    def load_levels(self, levels: Mapping[int, Any], t0: int = 0) -> None:
        """Store pre-quantised int8 levels instead of running the prep pass (e.g. a beamformer epilogue).

        Parameters
        ----------
        levels
            ``{d: (nchan, n / d) int8}`` (NumPy or CuPy) for every decimation of the plan, rows in engine
            order (descending frequency): ``rint(qscale * z_d)`` of the cleaned, unit-variance data
            decimated by ``d`` (sum of ``d`` samples / sqrt(d)), with this engine's ``qscale``.
        t0
            Native sample of column 0 (a multiple of 16); call repeatedly to fill the time range in units.
        """
        if t0 < 0 or t0 % 16:
            raise ValueError("t0 must be a non-negative multiple of 16")
        missing = [d for d in self.levels if d not in levels]
        if missing:
            raise ValueError(f"levels missing for decimations {missing}")
        self._alloc_host()
        for d in self.levels:
            x = levels[d]
            if x.shape[0] != self.nchan or x.dtype != np.int8:
                raise ValueError(f"level {d}: expected ({self.nchan}, n) int8, got {x.shape} {x.dtype}")
            a = t0 // d
            m = min(x.shape[1], self.nt // d - a)
            if m > 0:
                self.Q[d][1][:, a : a + m] = self.cp.asnumpy(x[:, :m])
        self._prepared = True

    # ------------------------------------------------------------------------------------------ level pass
    def run_level(self, d: int) -> int:
        """Dedisperse and search all segments of decimation ``d``; returns the number of chunks."""
        cp, cfg = self.cp, self.config
        tabs = self.tables[d]
        ntd = self.nt // d
        T = cfg.chunk
        Tin = max(p.Tin for p in tabs)
        lo = max(p.lo_max for p in tabs)
        Lr = (Tin + T + 15) // 16 * 16
        nC = self.nchan
        host = self.Q[d][1]
        with self.xs:
            ring = cp.zeros((nC, Lr), cp.int8)
        Y1 = cp.empty(max(cfg.ng1 * p.hp.nsub1 * p.L1 for p in tabs), cp.int8)
        Y2 = cp.empty(max(cfg.ng1 * p.nmed_max * p.hp.nsub2 * p.L2 for p in tabs), cp.int8)
        rows = max(p.rows_blk for p in tabs)
        To = max(p.To for p in tabs)
        OUT = cp.empty(rows * To, cp.float16)
        nbmax = -(-To // BB)
        BS = cp.empty(rows * nbmax, cp.float32)
        BL = cp.empty(rows * nbmax, cp.float32)
        nwm = max(p.nw for p in tabs)
        bufs = dict(
            BS=BS, BL=BL, OUT=OUT, Y1=Y1, Y2=Y2,
            st=cp.zeros(rows * nwm * 3, cp.float64), m64=cp.zeros(rows * nwm),
            mf=cp.zeros(rows * nwm, cp.float32), isf=cp.zeros(rows * nwm, cp.float32),
        )  # fmt: skip
        nchunks = -(-ntd // T)
        cp.cuda.Device().synchronize()
        tm, s, xs = self.tm, self.cs, self.xs
        hostptr = host.ctypes.data
        done: dict[int, Any] = {}

        def load(a: int, b: int) -> None:  # level-time columns [a, b) -> ring slots, on xs
            u = a
            while u < b:
                slot = u % Lr
                n = min(b - u, Lr - slot)
                lo_ok, hi_ok = max(u, 0), min(u + n, ntd)
                if hi_ok > lo_ok:
                    cp.cuda.runtime.memcpy2DAsync(
                        ring.data.ptr + (lo_ok % Lr), Lr, hostptr + lo_ok, ntd, hi_ok - lo_ok, nC,
                        cp.cuda.runtime.memcpyHostToDevice, xs.ptr,
                    )  # fmt: skip
                if lo_ok > u or hi_ok < u + n:  # zero columns outside the data
                    for zu, zv in ((u, min(lo_ok, u + n)), (max(hi_ok, u), u + n)):
                        if zv > zu:
                            with xs:
                                ring[:, zu % Lr : zu % Lr + (zv - zu)].fill(0)
                u += n

        def xev() -> Any:
            e = cp.cuda.Event()
            e.record(xs)
            return e

        t_wall = time.time()
        e_load, xpend = [], []
        a0 = xev()
        load(-lo, -lo + Tin)
        ev = xev()
        e_load.append(ev)
        xpend.append((a0, ev))
        for c in range(nchunks):
            if c + 1 < nchunks:  # prefetch chunk c+1 (its slots were used by chunk c-1)
                if c - 1 in done:
                    xs.wait_event(done[c - 1])
                a = (c + 1) * T - lo + Tin - T
                a0 = xev()
                load(a, a + T)
                ev = xev()
                e_load.append(ev)
                xpend.append((a0, ev))
            s.wait_event(e_load[c])
            tg0 = c * T - lo
            ring0 = tg0 % Lr
            Tc = min(T, ntd - c * T)
            with s:
                self.counter.fill(0)
            for p in tabs:
                self._chunk(p, ring, Lr, (ring0 + lo - p.lo_max) % Lr, tg0 + (lo - p.lo_max), Tc, bufs)
            ev = cp.cuda.Event()
            ev.record(s)
            done[c] = ev
            n = int(self.counter.get(stream=s)[0])
            if n > cfg.cand_cap:
                raise RuntimeError(f"candidate overflow ({n} > cand_cap={cfg.cand_cap}); raise the threshold or cap")
            if n:
                self.found.append((d, self.cands[:n].get(stream=s).copy()))
            tm.flush()
            log.debug("d=%d chunk %d/%d", d, c + 1, nchunks)
        xs.synchronize()
        for a0, b0 in xpend:
            tm.t["h2d"] = tm.t.get("h2d", 0.0) + cp.cuda.get_elapsed_time(a0, b0) / 1e3
        self.wall[f"level{d}"] = time.time() - t_wall
        ring = None  # release the ring buffer (also referenced by the load closure)
        del bufs
        cp.get_default_memory_pool().free_all_blocks()
        return nchunks

    def _shift_sum(
        self, name: str, NG: int, RPS: int, X: Any, ldx: int, xbs: int, xlen: int, ring0: int, ringL: int,
        off: Any, ldo: int, obs: int, seg: Any, nseg: int, ngb: Any, ngmax: int, Y: Any, ldy_g: int,
        ldy_s: int, ybs: int, nt_out: int, nbatch: int, maxspread: int, oscale: float, *, double_buffer: bool,
        ylo: Any = None, ylen: int = 0, BS: Any = None, nbk: int = 0,
    ) -> None:  # fmt: skip
        TT = 256 * SPT
        npair = (((TT + int(maxspread)) // 2 + 2) + 3) & ~3
        smem = RPS * 2 * npair * 4
        if double_buffer:
            smem += 2 * RPS * ((2 * npair + 28 + 15) & ~15)
        k = self.K(name)
        if smem > 48 * 1024:
            k.max_dynamic_shared_size_bytes = smem
        grid = (-(-ngmax // NG), -(-nt_out // TT), nbatch * nseg)
        z = np.uint64(0)
        args = (
            X, np.int64(ldx), np.int64(xbs), np.int32(xlen), np.int64(ring0), np.int32(ringL),
            off, np.int32(ldo), np.int64(obs), seg, np.int32(nseg), ngb if ngb is not None else z, np.int32(ngmax),
            Y, np.int64(ldy_g), np.int64(ldy_s), np.int64(ybs), np.int32(nt_out), np.int32(maxspread),
            np.float32(oscale), ylo if ylo is not None else z, np.int32(ylen), BS if BS is not None else z,
            np.int32(nbk), np.int64(0),
        )  # fmt: skip
        k(grid, (256,), args, shared_mem=smem, stream=self.cs)

    def _chunk(self, p: _SegmentTables, ring: Any, Lr: int, r0: int, tg0: int, Tc: int, b: dict) -> None:
        tm, hp, cfg = self.tm, p.hp, self.config
        QM = cfg.qmid
        M = p.nmed_max
        nb = -(-p.To // BB)
        for bi, g0 in enumerate(range(0, p.n1, p.ng1)):
            nb1 = min(p.ng1, p.n1 - g0)
            NGA = 8 if nb1 <= 8 else min(16, p.ng1)  # small remainder block: 8-lane CTAs
            e0 = tm.ev()
            self._shift_sum(
                f"ssum3<{NGA},{SPT},{RPS_AB},1,1,i8>", NGA, RPS_AB, ring, Lr, 0, 0, r0, Lr,
                p.OFF1[:, g0:], p.OFF1.shape[1], 0, p.seg1, hp.nsub1, None, nb1,
                b["Y1"], hp.nsub1 * p.L1, p.L1, 0, p.L1abs, 1, p.msA[bi], p.osA * QM,
                double_buffer=True, ylo=p.YLO[g0:], ylen=p.LY,
            )  # fmt: skip
            tm.add("stageA", e0)
            e0 = tm.ev()
            self._shift_sum(
                f"ssum3<{NGB},{SPT},{RPS_AB},0,0,i8>", NGB, RPS_AB, b["Y1"], p.L1, hp.nsub1 * p.L1, p.L1, 0, 1,
                p.OFF2[g0:], p.Mp, hp.nsub1 * p.Mp, p.seg2, hp.nsub2, p.NMED[g0:], M,
                b["Y2"], hp.nsub2 * p.L2, p.L2, M * hp.nsub2 * p.L2, p.L2, nb1, p.msB[bi], p.osB,
                double_buffer=True,
            )  # fmt: skip
            tm.add("stageB", e0)
            e0 = tm.ev()
            self._shift_sum(
                f"ssum2<{p.NGC},{SPT},{RPS_C},i8,0,2,__half>", p.NGC, RPS_C, b["Y2"], p.L2, hp.nsub2 * p.L2, p.L2,
                0, 1, p.OFF3[g0 * M :], p.Fp, hp.nsub2 * p.Fp, p.one, 1, p.NF[g0 * M :], p.nf_max,
                b["OUT"], p.To, 0, p.nf_max * p.To, p.To, nb1 * M, p.msC[bi], p.osC / QM,
                double_buffer=False, BS=b["BS"], nbk=nb,
            )  # fmt: skip
            tm.add("stageC", e0)
            nrows = nb1 * M * p.nf_max
            r = g0 * M * p.nf_max
            self._search(p, nrows, p.ROWDM[r:], p.ROWSH[r:], tg0, Tc, nb, b)

    def _search(
        self, p: _SegmentTables, nrows: int, rowdm: Any, rowsh: Any, tg0: int, Tc: int, nb: int, b: dict
    ) -> None:
        tm, s, cfg = self.tm, self.cs, self.config
        To, nw, TS = p.To, p.nw, TILE
        hb = max(1, int(round(cfg.detrend / 2 / BB)))
        e0 = tm.ev()
        self.K("bline")(
            (nrows,), (128,), (b["BS"], np.int32(nb), np.int32(hb), np.int32(BB), np.int32(To), rowdm, b["BL"]),
            shared_mem=(nb + 1) * 4, stream=s,
        )  # fmt: skip
        tm.add("detrend", e0)
        e0 = tm.ev()
        smem = ((TS + p.lo_max + p.hi_max + 2 + 1) & ~1) * 4 + 3 * nw * 8 + 2 * nw * 4
        grid = (-(-Tc // TS), nrows)
        stc = b["st"][: nrows * nw * 3]
        m64c = b["m64"][: nrows * nw]
        mfc = b["mf"][: nrows * nw]
        isc = b["isf"][: nrows * nw]
        common = (
            b["OUT"], np.int64(To), b["BL"], np.int32(nb), np.int32(BB), np.int32(p.lo_max), np.int32(Tc),
            np.int32(To), p.widths_d, np.int32(nw), np.int32(p.lo_max), np.int32(p.hi_max), np.int32(TS),
        )  # fmt: skip
        tail = (rowdm, rowsh, np.int64(tg0), self.counter, self.cands, np.uint64(cfg.cand_cap))
        kst = self.K("boxs2")
        if smem > 48 * 1024:
            kst.max_dynamic_shared_size_bytes = smem
        with s:
            for mode, thr, fin in ((0, 0.0, self._fin0), (2, 3.0, self._fin2)):
                stc.fill(0)
                kst(grid, (256,), (*common, np.int32(mode), np.int32(cfg.stats_stride), stc, mfc, isc, np.float32(thr), *tail),
                    shared_mem=smem, stream=s)  # fmt: skip
                fin(stc, m64c, mfc, isc)
        tm.add("stats", e0)
        e0 = tm.ev()
        Lp = ((TS + p.lo_max + p.hi_max + 1 + 3) & ~3) + 4
        sm2 = NCP * Lp * 4
        kd = self.K(f"bdet3<{NCP}>")
        if sm2 > 48 * 1024:
            kd.max_dynamic_shared_size_bytes = sm2
        kd(grid, (256,), (*common, np.int32(0), self._dummy, mfc, isc, np.float32(cfg.threshold), *tail),
           shared_mem=sm2, stream=s)  # fmt: skip
        tm.add("detect", e0)

    # ------------------------------------------------------------------------------------------ results
    def candidates(self) -> NDArray:
        """Candidate table (:data:`~lwagt.core.candidates.table.CANDIDATE_DTYPE`) of everything found so far."""
        recs = []
        segs = self.plan.segments
        for d, c in self.found:
            gi = c[:, 0]
            sg = self.seg_of_dm[gi]
            wid = np.array([segs[k].widths[w] for k, w in zip(sg, c[:, 2])], np.int64)
            r = np.zeros(len(c), CANDIDATE_DTYPE)
            r["snr"] = c[:, 3].view(np.float32)
            r["dm"] = self.all_dms[gi]
            r["sample"] = c[:, 1].astype(np.int64) * d + (d - 1) // 2
            r["time"] = (r["sample"] + 0.5) * self.ts
            r["width"] = wid * d
            r["d"] = d
            recs.append(r)
        return np.concatenate(recs) if recs else empty_candidates()

    def run(self, source: Optional[Source] = None, preprocess: Optional[Callable[[Any], None]] = None) -> NDArray:
        """Prep pass + every level; returns the candidate table.

        With ``source=None`` the prep pass is skipped and the levels stored with :meth:`load_levels` are searched.
        """
        self.found = []
        if source is not None:
            self.prep(source, preprocess=preprocess)
        elif not self._prepared:
            raise RuntimeError("no input: pass a source or call load_levels() first")
        for d in self.levels:
            self.run_level(d)
        return self.candidates()

    def release(self) -> None:
        """Free pinned host memory and GPU tables."""
        self.Q.clear()
        self._prepared = False
        self.tables.clear()
        self.cp.get_default_memory_pool().free_all_blocks()
        self.cp.get_default_pinned_memory_pool().free_all_blocks()


def _finalisers(cp: Any) -> tuple[Any, Any]:
    """Per-width statistics from the (sum, sum^2, n) accumulators: plain pass and 3-sigma clipped pass."""
    fin0 = cp.ElementwiseKernel(
        "raw float64 st",
        "float64 mean64, float32 mean, float32 istd",
        """
        const double n = st[3 * i + 2], s1 = st[3 * i], s2 = st[3 * i + 1];
        const double m = s1 / n; double var = (s2 - s1 * s1 / n) / (n - 1.0);
        mean64 = m; mean = (float)m; istd = (float)(1.0 / sqrt(var > 1e-30 ? var : 1e-30));
        """,
        "lwagt_fin0",
    )
    fin2 = cp.ElementwiseKernel(
        "raw float64 st",
        "float64 mean64, float32 mean, float32 istd",
        """
        const double c = st[3 * i + 2]; const double n = c > 2.0 ? c : 2.0;
        const double s1 = st[3 * i], s2 = st[3 * i + 1];
        mean64 = mean64 + s1 / n; double var = (s2 - s1 * s1 / n) / (n - 1.0);
        mean = (float)mean64; istd = (float)(0.98657 / sqrt(var > 1e-30 ? var : 1e-30));
        """,
        "lwagt_fin2",
    )
    return fin0, fin2


@dataclass
class ArraySource:
    """Prep-pass source reading a host array (or memmap) of shape (nchan, nt).

    Parameters
    ----------
    data
        (nchan, nt) array, any float dtype; rows in the order of ``perm`` (default: as stored).
    block
        Prep block length (must equal the engine's ``prep_block``).
    perm
        Optional row permutation: engine row ``i`` reads ``data[perm[i]]`` (to sort by descending frequency).
    scale
        Optional per-engine-row factor applied before the fp16 conversion (avoid fp16 overflow of
        large power values).
    nthreads
        Threads gathering rows into the pinned staging buffer.
    """

    data: Any
    block: int
    perm: Optional[NDArray] = None
    scale: Optional[NDArray] = None
    nthreads: int = 8
    read_s: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        import cupy as cp

        self._cp = cp
        nC = self.data.shape[0]
        self._pin = cp.cuda.alloc_pinned_memory(nC * self.block * 2)
        self._stage = np.frombuffer(self._pin, np.float16, nC * self.block).reshape(nC, self.block)
        self._idx = np.arange(nC) if self.perm is None else np.asarray(self.perm)
        self._sc = None if self.scale is None else np.asarray(self.scale, np.float32)[:, None]

    def _fill(self, r0: int, r1: int, t0: int, n: int) -> None:
        idx = self._idx[r0:r1]
        if len(idx) and np.all(np.diff(idx) == 1):
            blk = np.asarray(self.data[idx[0] : idx[-1] + 1, t0 : t0 + n])
        else:
            blk = np.asarray(self.data[idx, t0 : t0 + n])
        if self._sc is not None:
            blk = blk * self._sc[r0:r1]
        self._stage[r0:r1, :n] = blk

    def __call__(self, t0: int, n: int, X: Any, stream: Any) -> None:
        from concurrent.futures import ThreadPoolExecutor

        cp = self._cp
        tt = time.time()
        nC = self.data.shape[0]
        step = -(-nC // self.nthreads)
        with ThreadPoolExecutor(self.nthreads) as pool:
            list(pool.map(lambda r: self._fill(r, min(nC, r + step), t0, n), range(0, nC, step)))
        cp.cuda.runtime.memcpy2DAsync(
            X.data.ptr, X.shape[1] * 2, self._stage.ctypes.data, self.block * 2, n * 2, nC,
            cp.cuda.runtime.memcpyHostToDevice, stream.ptr,
        )  # fmt: skip
        stream.synchronize()
        self.read_s += time.time() - tt
