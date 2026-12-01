"""GPU RFI excision chain for dynamic spectra (single-pulse / FRB searches).

Stages (data are read about 5 times and written twice; everything else works on small tables):

0. **Block statistics** (one fused kernel): per channel and block of ``block`` samples the number of
   valid (non-zero) samples, the mean and the 2nd-4th central moments.
1. **Channel and time-variable flags** from those tables. Data model: one sample is one voltage
   spectrum (``tsamp * channel width ~ 1``) summed over ``d`` polarisations: power ~ Gamma(d)
   (Stokes I: d = 2), amplitude ~ chi_2d; ``kind="auto"`` separates them by the skewness and measures d.
   Generalised spectral kurtosis per (channel, block); per-channel log-mean, log(std/mean) and SK
   against a smoothed bandpass (running median + periodic channel-response pattern removed); IQRM on
   the per-channel log std; block mean/std outliers against a bandpass x broadband-gain model;
   broadband blocks and mostly-flagged channels dropped.
2. **Normalisation** (bandpass x gain model interpolated between block centres) and a
   distribution-aware per-sample clip.
3. **SumThreshold** on down-sampled z-score grids, both directions, + dilation.
4. **DM-0**: multi-scale robust-z clipping of broadband bursts in the band-averaged series, with a
   dispersion-aware protection of bright low-DM pulses; optional zero-DM filter.
5. **Re-centring**: flagged samples are 0 = the local channel mean of the cleaned data.

Needs CuPy. The output is per-channel normalised (zero mean, unit variance; flagged = 0).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..constants import K_DM, LWA_COARSE_BW_MHZ, LWA_FINE_F0_MHZ
from ..gpu import load_module, read_kernel_source
from .config import RFIConfig
from .stats import clip_threshold, dilate, iqrm, robust_z, sk_sigma, sumthreshold

log = logging.getLogger(__name__)

__all__ = ["RFIMask", "block_stats", "clean"]


def _names() -> list[str]:
    names = []
    for t in ("float", "__half"):
        names += [f"blockstats<{t},{v}>" for v in (1, 2, 4, 8, 16)]
        names += [f"{k}<{t}>" for k in ("normalize", "downsample", "colsum", "apply", "candsum")]
    return names


def kern(name: str) -> Any:
    """Compiled RFI kernel ``name``."""
    src = read_kernel_source("lwagt.core.rfi.kernels", "rfi.cu")
    return load_module(src, _names(), ("-std=c++14",)).get_function(name)


def _tn(X: Any) -> str:
    return "__half" if X.dtype.itemsize == 2 else "float"


def _runmed(x: NDArray, w: int) -> NDArray:
    from scipy.ndimage import median_filter

    return median_filter(x, size=w, mode="nearest")


def _rz_cols(cp: Any, A: Any, valid: Any, axis: int) -> Any:
    """Robust z of a 2-D cupy array along ``axis`` using only ``valid`` entries."""
    Am = cp.where(valid, A, cp.nan)
    med = cp.nanmedian(Am, axis=axis, keepdims=True)
    mad = 1.4826 * cp.nanmedian(cp.abs(Am - med), axis=axis, keepdims=True)
    mad = cp.where(cp.isfinite(mad) & (mad > 0), mad, cp.inf)
    return (A - cp.nan_to_num(med)) / mad


@dataclass
class RFIMask:
    """Compact description of everything :func:`clean` flagged.

    Attributes
    ----------
    nchan, nt, block
        Shape of the cleaned window and the statistics block length.
    chan
        (nchan,) whole channels flagged.
    cb
        (nchan, nblk) channel x block flags (incl. whole channels and broadband blocks).
    tmask
        (nt,) DM-0 / broadband time flags.
    st
        SumThreshold masks at their native resolution: list of (channels per cell, samples per cell, mask).
    stats
        Summary numbers (flagged fraction, data model, counts per test, runtime).
    chan_info
        Per-channel statistics, residuals and flag reasons.
    """

    nchan: int
    nt: int
    block: int
    chan: NDArray
    cb: NDArray
    tmask: NDArray
    st: list
    stats: dict = field(default_factory=dict)
    chan_info: dict = field(default_factory=dict)

    @property
    def frac(self) -> float:
        """Exact flagged fraction of the window (incl. per-sample clips)."""
        return float(self.stats.get("flagged_frac", float("nan")))

    def dense(self, c0: int = 0, c1: Optional[int] = None, t0: int = 0, t1: Optional[int] = None) -> NDArray:
        """Boolean (c1-c0, t1-t0) mask (without the per-sample clips, which are not stored)."""
        c1 = self.nchan if c1 is None else c1
        t1 = self.nt if t1 is None else t1
        c = np.arange(c0, c1)[:, None]
        t = np.arange(t0, t1)[None, :]
        m = self.cb[c, np.minimum(t // self.block, self.cb.shape[1] - 1)] | self.tmask[t]
        for fc, ft, sm in self.st:
            m |= sm[np.minimum(c // fc, sm.shape[0] - 1), np.minimum(t // ft, sm.shape[1] - 1)]
        return m


def block_stats(X: Any, B: int, zval: Optional[ArrayLike] = None) -> Any:
    """(nchan, nblk, 5) cupy array: n_valid, mean, central moments 2-4 per channel and block of ``B`` samples."""
    import cupy as cp

    nchan, nt = X.shape
    if B % 256 or B > 4096:
        raise ValueError("block must be a multiple of 256 and <= 4096")
    nblk = -(-nt // B)
    out = cp.empty((nchan, nblk, 5), cp.float32)
    zv = cp.zeros(nchan, cp.float32) if zval is None else cp.asarray(zval, cp.float32)
    k = kern(f"blockstats<{_tn(X)},{B // 256}>")
    k(
        (nblk, nchan),
        (256,),
        (X, np.int64(X.strides[0] // X.itemsize), np.int32(nt), np.int32(B), np.int32(nblk), zv, out),
    )
    return out


def _dm0_protect(
    cp: Any,
    X: Any,
    ld: Any,
    freqs: NDArray,
    tsamp: float,
    a1: tuple,
    a2: tuple,
    hitm: Any,
    cfg: RFIConfig,
    nsb: int = 8,
) -> Any:
    """Un-flag DM-0 hit regions that are brighter when dedispersed to a small DM (real low-DM pulses)."""
    nchan, nt = X.shape
    rows = np.unique(np.r_[np.arange(0, nchan, max(32, (nchan // nsb) // 32 * 32)), nchan])
    zs, kds = [], []
    kd_all = K_DM * (np.asarray(freqs, np.float64) ** -2 - np.max(freqs) ** -2) / tsamp
    for r0, r1 in zip(rows[:-1], rows[1:]):
        S = cp.zeros(nt, cp.float32)
        N = cp.zeros(nt, cp.float32)
        m1 = cp.ascontiguousarray(a1[0][r0 // int(a1[1]) :]) if int(a1[1]) > 0 else a1[0]
        m2 = cp.ascontiguousarray(a2[0][r0 // int(a2[1]) :]) if int(a2[1]) > 0 else a2[0]
        kern(f"colsum<{_tn(X)}>")(
            (-(-nt // 256), -(-(r1 - r0) // 512)), (256,),
            (X[r0:r1], ld, np.int32(r1 - r0), np.int32(nt), np.int32(512), m1, a1[1], a1[2], a1[3], m2, a2[1], a2[2], a2[3], S, N),
        )  # fmt: skip
        z = cp.where(N > 0.5, S / cp.sqrt(cp.maximum(N, 1)), 0)
        zz = z[N > 0.5]
        if zz.size > 10:
            med = cp.median(zz)
            mad = 1.4826 * cp.median(cp.abs(zz - med))
            z = cp.where(N > 0.5, (z - med) / cp.maximum(mad, 1e-12), 0)
        zs.append(z)
        kds.append(float(np.mean(kd_all[r0:r1])))
    Z = cp.stack(zs)
    kdv = np.array(kds)
    ns = len(kdv)
    dms = np.r_[0.0, np.geomspace(0.2, cfg.dm0_protect_dm, 40)]
    hm = cp.asnumpy(hitm)
    d = np.diff(np.r_[0, hm.astype(np.int8), 0])
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0]
    if len(starts) == 0:
        return hitm
    best = np.zeros((len(dms), len(starts)))
    for W in (4, 16, 64):
        cs = cp.zeros((ns, nt + 1), cp.float32)
        cs[:, 1:] = cp.cumsum(Z, axis=1)
        Zw = cp.zeros_like(Z)
        Zw[:, : nt - W + 1] = (cs[:, W:] - cs[:, :-W]) / math.sqrt(W)
        for j, dm in enumerate(dms):
            sh = np.rint(kdv * dm).astype(np.int64)
            acc = cp.zeros(nt, cp.float32)
            for k in range(ns):
                if sh[k] < nt:
                    acc[: nt - sh[k]] += Zw[k, sh[k] :]
            a = np.abs(cp.asnumpy(acc)) / math.sqrt(ns)
            cm = np.array([a[max(s_ - W, 0) : min(e_ + 1, nt)].max() for s_, e_ in zip(starts, ends)])
            best[j] = np.maximum(best[j], cm)
    disp = best[1:].max(0) > cfg.dm0_protect_ratio * np.maximum(best[0], 1e-3)
    out = hm.copy()
    for s_, e_, dd in zip(starts, ends, disp):
        if dd:
            out[s_:e_] = False
    return cp.asarray(out)


def _fine_position(freqs: NDArray, period: int) -> NDArray[np.int64]:
    if period <= 0:
        return np.zeros(len(freqs), np.int64)
    g = np.rint((freqs - LWA_FINE_F0_MHZ) / (LWA_COARSE_BW_MHZ / period)).astype(np.int64)
    return g % period


def clean(
    block: Any,
    freqs_mhz: ArrayLike,
    tsamp: float,
    cfg: Optional[RFIConfig] = None,
    offsets: Optional[ArrayLike] = None,
    static_bad: Optional[ArrayLike] = None,
    missing_zero: bool = True,
    timers: Optional[dict] = None,
) -> tuple[RFIMask, Any]:
    """Clean a (nchan, nt) dynamic spectrum on the GPU.

    Parameters
    ----------
    block
        (nchan, nt) channel-major data, CuPy (modified **in place**) or NumPy (copied to the GPU, the
        cleaned data are returned as NumPy); float16 or float32; any channel order.
    freqs_mhz
        Frequency of every row (MHz); used for the bandpass smoothing and the dispersion-aware DM-0 test.
    tsamp
        Sampling time (s).
    cfg
        Chain configuration (default :class:`RFIConfig` = ``"frb"`` preset).
    offsets
        Optional per-channel constant subtracted from the stored values (physical = stored + offset),
        needed for the SK and std/mean statistics.
    static_bad
        Optional (nchan,) bool of channels to flag unconditionally.
    missing_zero
        Stored value 0 means "not recorded".
    timers
        Optional dict receiving wall time per stage.

    Returns
    -------
    (RFIMask, cleaned)
        Mask summary and the cleaned data (zero mean, unit variance per channel, flagged = 0).
    """
    import cupy as cp

    cfg = cfg or RFIConfig()
    tm = {} if timers is None else timers

    def tick(k: str, t0: float) -> None:
        cp.cuda.Device().synchronize()
        tm[k] = tm.get(k, 0.0) + time.time() - t0

    as_np = isinstance(block, np.ndarray)
    X = cp.asarray(block) if as_np else block
    if X.ndim != 2 or X.dtype not in (cp.float16, cp.float32) or X.strides[1] != X.itemsize:
        raise ValueError("block must be a 2-D float16/float32 array with contiguous rows")
    nchan, nt = X.shape
    ld = np.int64(X.strides[0] // X.itemsize)
    freqs = np.asarray(freqs_mhz, np.float64)
    off = np.zeros(nchan) if offsets is None else np.asarray(offsets, np.float64)
    zval = np.zeros(nchan, np.float32) if missing_zero else np.full(nchan, np.nan, np.float32)
    zval_d = cp.asarray(zval)
    B = int(cfg.block)
    nblk = -(-nt // B)
    T0 = time.time()
    # ---------------------------------------------------------------- 0. block statistics
    t0 = time.time()
    st = block_stats(X, B, zval)
    tick("stats", t0)
    t0 = time.time()
    n, m, v, m3, m4 = (st[..., i] for i in range(5))
    blen = cp.asarray(np.minimum(B, nt - np.arange(nblk) * B).astype(np.float32))[None, :]
    valid = n >= cfg.min_valid * blen
    off_d = cp.asarray(off, cp.float32)[:, None]
    mt = m + off_d
    ratio = v / cp.maximum(mt * mt, 1e-30)
    vr = ratio[valid]
    med_ratio = float(cp.median(vr)) if vr.size else 1.0
    skew = m3 / cp.maximum(v, 1e-30) ** 1.5
    med_skew = float(cp.median(skew[valid])) if vr.size else 2.0
    kind = cfg.kind
    if kind == "auto":
        kind = "power" if med_skew > 1.0 else "amplitude"
    if kind == "amplitude":
        E2 = v + mt * mt
        E4 = m4 + 4 * mt * m3 + 6 * mt * mt * v + mt**4
        R = E4 / cp.maximum(E2 * E2, 1e-30) - 1
    else:
        R = ratio
    d_emp = 1.0 / max(float(cp.median(R[valid])) if vr.size else 1.0, 1e-6)
    d = float(round(d_emp)) if (round(d_emp) >= 1 and abs(d_emp / round(d_emp) - 1) < 0.1) else d_emp
    nn = cp.maximum(n, 2)
    SK = (nn * d + 1) / (nn - 1) * R
    sks = cp.asarray(sk_sigma(cp.asnumpy(nn).astype(np.float64), d).astype(np.float32))
    skmed = float(cp.median(SK[valid])) if vr.size else 1.0
    skz = cp.zeros_like(SK) if kind == "gauss" else (SK / skmed - 1) / sks
    sd = cp.sqrt(cp.maximum(v, 0))
    stats: dict[str, Any] = dict(
        kind=kind, shape_d=d, d_emp=d_emp, median_skew=med_skew, median_var_over_mean2=med_ratio,
        median_SK=skmed, block=B, nblk=nblk,
    )  # fmt: skip
    # ---------------------------------------------------------------- 1. channel flags
    static = np.zeros(nchan, bool) if static_bad is None else np.asarray(static_bad, bool).copy()
    vfrac = cp.asnumpy(valid.mean(1))
    dead = (vfrac < 0.05) | ~np.isfinite(vfrac)
    chan_bad = static | dead
    cb = ~valid
    cb[cp.asarray(chan_bad)] = True

    def chmed(A: Any, msk: Any) -> NDArray:
        return cp.asnumpy(cp.nanmedian(cp.where(msk, A, cp.nan), axis=1))

    mean_c, std_c, sk_c = chmed(mt, valid), chmed(sd, valid), chmed(SK, valid)
    with np.errstate(all="ignore"):
        lmean = np.log(np.maximum(mean_c, 1e-30))
        lstd = np.log(np.maximum(std_c, 1e-30))
        lrat = lstd - lmean
    good = ~chan_bad & np.isfinite(lmean) & np.isfinite(lstd) & (std_c > 0)
    chan_bad |= ~good
    order = np.argsort(freqs)
    gb = _fine_position(freqs, cfg.fine_period)
    npos = max(cfg.fine_period, 1)
    flags: dict[str, Any] = dict(static=int(static.sum()), dead=int(dead.sum()))
    resid: dict[str, NDArray] = {}
    reasons: dict[str, NDArray] = {}
    if (cfg.chan or cfg.iqrm) and good.any():
        for nm, vec in (("mean", lmean), ("ratio", lrat), ("sk", sk_c)):
            x = vec.copy()
            x[~good] = np.nan
            xs = x[order]
            okk = np.isfinite(xs)
            fill = np.interp(np.arange(len(xs)), np.nonzero(okk)[0], xs[okk]) if okk.any() else np.zeros(len(xs))
            sm = np.empty_like(x)
            sm[order] = _runmed(fill, cfg.bp_width)
            r = x - sm
            pat = np.array(
                [np.nanmedian(r[(gb == k) & good]) if ((gb == k) & good).any() else 0.0 for k in range(npos)]
            )
            resid[nm] = r - pat[gb]
        if cfg.chan:
            for nm, r in list(resid.items()):
                z = robust_z(r, good)
                f = good & (np.abs(z) > cfg.chan_thr)
                if nm == "mean":
                    f &= np.abs(r) > cfg.chan_mean_min
                flags["chan_" + nm] = int(f.sum())
                chan_bad |= f
                reasons["chan_" + nm] = f
        if cfg.iqrm:
            xs = lstd[order].copy()
            gs = good[order] & ~chan_bad[order]
            f = np.zeros(nchan, bool)
            f[order] = iqrm(xs, cfg.iqrm_radius * nchan, cfg.iqrm_thr, gs)
            flags["iqrm"] = int(f.sum())
            chan_bad |= f
            reasons["iqrm"] = f
    good = ~chan_bad
    gd = cp.asarray(good)
    rel = mt / cp.asarray(np.where(good, mean_c, np.nan), cp.float32)[:, None]
    g = cp.nanmedian(cp.where(valid & gd[:, None], rel, cp.nan), axis=0)
    g = cp.where(cp.isfinite(g), g, 1.0)
    # ---------------------------------------------------------------- 1b. time-variable flags
    if cfg.tv and good.any():
        okv = valid & gd[:, None]
        f_sk = okv & (cp.abs(skz) > cfg.sk_thr)
        relm = rel / g[None, :] - 1
        rels = sd / cp.asarray(np.where(good, std_c, np.nan), cp.float32)[:, None] / g[None, :] - 1
        zm = _rz_cols(cp, relm, okv & ~f_sk, 1)
        zs = _rz_cols(cp, rels, okv & ~f_sk, 1)
        f_blk = okv & ((cp.abs(zm) > cfg.blk_thr) | (cp.abs(zs) > cfg.blk_thr))
        cb |= f_sk | f_blk
        flags["cb_sk"] = int(f_sk.sum())
        flags["cb_blk"] = int(f_blk.sum())
        gh = cp.asnumpy(g).astype(np.float64)
        bbg = np.abs(robust_z(gh - _runmed(gh, 9))) > cfg.bb_gain_thr
        frac_b = cp.asnumpy((cb & gd[:, None]).sum(0) / max(int(good.sum()), 1))
        vb = cp.asnumpy(valid[gd].any(0))
        bb = ((frac_b > cfg.bb_frac) | bbg) & vb
        if bb.any():
            cb[:, cp.asarray(np.nonzero(bb)[0])] = True
        frac_c = cp.asnumpy((cb & cp.asarray(vb)[None, :]).sum(1)) / max(int(vb.sum()), 1)
        f = good & (frac_c > cfg.chan_frac)
        chan_bad |= f
        reasons["chan_tvfrac"] = f
        reasons["bb_blocks"] = bb
        flags.update(bb_blocks=int(bb.sum()), bb_gain_blocks=int((bbg & vb).sum()), chan_tvfrac=int(f.sum()))
    cb[cp.asarray(chan_bad)] = True
    mc = np.where(np.isfinite(mean_c), mean_c, 0.0)
    sc = np.where(np.isfinite(std_c) & (std_c > 0), std_c, 1.0)
    base = (cp.asarray(mc, cp.float32)[:, None] * g[None, :] - off_d).astype(cp.float32)
    iscl = (1.0 / (cp.asarray(sc, cp.float32)[:, None] * g[None, :])).astype(cp.float32)
    cbm = cb.astype(cp.uint8)
    tick("tables", t0)
    # ---------------------------------------------------------------- 2. normalise + sample clip
    t0 = time.time()
    hi, lo = clip_threshold(kind, cfg.samp_p, d)
    nclip = cp.zeros(1, cp.uint64)
    gx = min(-(-nt // 256), 64)
    kern(f"normalize<{_tn(X)}>")(
        (gx, nchan), (256,),
        (X, ld, np.int32(nt), np.int32(B), np.int32(nblk), zval_d, base, iscl, cbm,
         np.float32(min(hi, 3e38)), np.float32(max(lo, -3e38)), nclip),
    )  # fmt: skip
    tick("normalize", t0)
    del st, n, m, v, m3, m4, mt, ratio, R, SK, skz, sd
    # ---------------------------------------------------------------- 3. SumThreshold
    stm = []
    if cfg.sumthr:
        t0 = time.time()
        for fc, ft in cfg.st_res:
            nco, nto = -(-nchan // fc), -(-nt // ft)
            Z = cp.empty((nco, nto), cp.float32)
            N = cp.empty((nco, nto), cp.float32)
            kern(f"downsample<{_tn(X)}>")(
                (-(-nto // 128), nco), (128,),
                (X, ld, np.int32(nchan), np.int32(nt), np.int32(fc), np.int32(ft), np.int32(nto), Z, N),
            )  # fmt: skip
            emp = N < 0.5
            sub = Z[~emp]
            if sub.size > 4_000_000:
                sub = sub[:: sub.size // 4_000_000]
            if sub.size:
                med = cp.median(sub)
                mad = 1.4826 * cp.median(cp.abs(sub - med))
                Z = (Z - med) / cp.maximum(mad, 1e-12)
            msk = sumthreshold(Z, emp, cfg.st_chi1, cfg.st_rho, cfg.st_mmax)
            new = dilate(msk & ~emp, cfg.st_dilate)
            stm.append((fc, ft, new))
            flags[f"st_{fc}x{ft}_cells"] = float(new.mean())
        tick("sumthreshold", t0)
    # ---------------------------------------------------------------- 4. DM-0 series, time mask
    t0 = time.time()
    dummy8 = cp.zeros(1, cp.uint8)
    dummyf = cp.zeros(1, cp.float32)

    def mk_args(i: int) -> tuple:
        if i < len(stm):
            fc, ft, sm_ = stm[i]
            return sm_.astype(cp.uint8), np.int32(fc), np.int32(ft), np.int32(sm_.shape[1])
        return dummy8, np.int32(0), np.int32(1), np.int32(1)

    a1, a2 = mk_args(0), mk_args(1)
    tmask_d = None
    if cfg.dm0:
        S = cp.zeros(nt, cp.float32)
        Nn = cp.zeros(nt, cp.float32)
        kern(f"colsum<{_tn(X)}>")(
            (-(-nt // 256), -(-nchan // 512)), (256,),
            (X, ld, np.int32(nchan), np.int32(nt), np.int32(512), *a1, *a2, S, Nn),
        )  # fmt: skip
        have = Nn > 0.5
        z0 = cp.where(have, S / cp.sqrt(cp.maximum(Nn, 1)), 0).astype(cp.float32)
        zz = z0[have]
        if zz.size:
            med = cp.median(zz)
            mad = 1.4826 * cp.median(cp.abs(zz - med))
            z0 = cp.where(have, (z0 - med) / cp.maximum(mad, 1e-12), 0)
        tmask_d = ~have
        cs = cp.zeros(nt + 1, cp.float64)
        cs[1:] = cp.cumsum(z0)
        for W in cfg.dm0_scales:
            if nt <= W:
                continue
            bx = (cs[W:] - cs[:-W]) / math.sqrt(W)
            sub = bx[:: max(1, W // 2)]
            bm = cp.median(sub)
            bs = 1.4826 * cp.median(cp.abs(sub - bm))
            hit = (cp.abs(bx - bm) > cfg.dm0_thr * cp.maximum(bs, 1e-12)).astype(cp.int32)
            hc = cp.zeros(len(hit) + 1, cp.int32)
            hc[1:] = cp.cumsum(hit)
            j = cp.arange(nt)
            nst = len(hit)
            lo_ = cp.clip(j - W + 1 - cfg.dm0_dilate, 0, nst)
            hi_ = cp.clip(j + 1 + cfg.dm0_dilate, 0, nst)
            tmask_d |= (hc[hi_] - hc[lo_]) > 0
        hitm = tmask_d & have
        if cfg.dm0_protect and bool(hitm.any()):
            n_before = int(hitm.sum())
            hitm = _dm0_protect(cp, X, ld, freqs, tsamp, a1, a2, hitm, cfg)
            flags["dm0_protected"] = n_before - int(hitm.sum())
        tmask_d = hitm | ~have
        flags["dm0_samples"] = int(hitm.sum())
    tick("dm0", t0)
    # ---------------------------------------------------------------- final apply
    t0 = time.time()
    nmask = cp.zeros(1, cp.uint64)
    kern(f"apply<{_tn(X)}>")(
        (gx, nchan), (256,),
        (X, ld, np.int32(nchan), np.int32(nt), *a1, *a2,
         tmask_d.astype(cp.uint8) if tmask_d is not None else dummy8, np.int32(tmask_d is not None),
         dummyf, np.int32(0), nmask),
    )  # fmt: skip
    tick("apply", t0)
    if cfg.recenter:
        t0 = time.time()
        Bc = int(cfg.recenter_block)
        nbc = -(-nt // Bc)
        st2 = block_stats(X, Bc, np.zeros(nchan, np.float32))
        base2 = cp.ascontiguousarray(cp.where(st2[..., 0] > 0, st2[..., 1], 0).astype(cp.float32))
        kern(f"normalize<{_tn(X)}>")(
            (gx, nchan), (256,),
            (X, ld, np.int32(nt), np.int32(Bc), np.int32(nbc), cp.zeros(nchan, cp.float32), base2,
             cp.ones((nchan, nbc), cp.float32), cp.zeros((nchan, nbc), cp.uint8), np.float32(3e38),
             np.float32(-3e38), cp.zeros(1, cp.uint64)),
        )  # fmt: skip
        tick("recenter", t0)
    if cfg.zerodm:
        t0 = time.time()
        S = cp.zeros(nt, cp.float32)
        Nn = cp.zeros(nt, cp.float32)
        none = (dummy8, np.int32(0), np.int32(1), np.int32(1))
        kern(f"colsum<{_tn(X)}>")(
            (-(-nt // 256), -(-nchan // 512)),
            (256,),
            (X, ld, np.int32(nchan), np.int32(nt), np.int32(512), *none, *none, S, Nn),
        )
        zdm = cp.where(Nn > 0.5, S / cp.maximum(Nn, 1), 0).astype(cp.float32)
        kern(f"apply<{_tn(X)}>")(
            (gx, nchan), (256,),
            (X, ld, np.int32(nchan), np.int32(nt), *none, *none, dummy8, np.int32(0), zdm, np.int32(1), cp.zeros(1, cp.uint64)),
        )  # fmt: skip
        tick("zerodm", t0)
    stats.update(flags)
    stats.update(
        nclip=int(nclip.get()[0]), flagged_frac=float(nmask.get()[0]) / (nchan * nt), chan_flagged=int(chan_bad.sum()),
        cb_frac=float(cb.mean()), clip_hi=float(hi), time_frac=float(tmask_d.mean()) if tmask_d is not None else 0.0,
        runtime=time.time() - T0,
    )  # fmt: skip
    log.debug("rfi clean: %s", stats)
    mask = RFIMask(
        nchan=nchan, nt=nt, block=B, chan=chan_bad, cb=cp.asnumpy(cb),
        tmask=cp.asnumpy(tmask_d) if tmask_d is not None else np.zeros(nt, bool),
        st=[(fc, ft, cp.asnumpy(sm_)) for fc, ft, sm_ in stm], stats=stats,
        chan_info=dict(mean=mean_c, std=std_c, sk=sk_c, dead=dead, static=static, gain=cp.asnumpy(g),
                       **{"resid_" + k: v_ for k, v_ in resid.items()}, **{"flag_" + k: v_ for k, v_ in reasons.items()}),
    )  # fmt: skip
    return mask, (cp.asnumpy(X) if as_np else X)
