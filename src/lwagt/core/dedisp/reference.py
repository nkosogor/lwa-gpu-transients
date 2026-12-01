"""Pure-NumPy reference implementation of the dedispersion + single-pulse search.

It follows the GPU engine (:mod:`lwagt.core.dedisp.engine`) step by step, with two deliberate
differences: dedispersion uses the *exact* integer delay ``rint(k_c DM)`` of every channel (no
subband approximation) and all arithmetic is floating point (no int8 / fp16 storage). It is slow
(``O(ndm * nchan * nt)``) and meant for tests, small data and checking GPU results.

Steps (identical semantics in both implementations)
---------------------------------------------------
1. *Prep* (per block of ``prep_block`` native samples, optional fast RFI pass): per-channel robust
   mean/std (3-sigma clipped refinement), normalise, clip ``|z| > chan_clip``, zero 64-sample blocks
   whose mean exceeds ``chan_clip`` / 8, DM-0 time mask (samples or 64-sample blocks of the band
   average deviating by more than ``time_clip`` robust sigma), zero-DM subtraction.
2. *Decimate* to every level ``d`` of the plan: sum of ``d`` samples / sqrt(d) (unit variance).
3. *Dedisperse* each segment's DMs at its level; series = sum over channels / sqrt(nchan); the time
   index is the arrival time at the highest frequency.
4. *Search* in chunks of ``chunk`` level samples: running-mean baseline (64-sample block sums,
   window ``detrend`` samples, linear interpolation), boxcar means for every width, per-chunk
   robust statistics *per width* on every ``stats_stride``-th tile of 2048 samples (plain pass,
   then a 3-sigma clipped pass with the Gaussian truncation correction 0.98657), best-width S/N per
   sample, threshold.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..candidates.table import CANDIDATE_DTYPE, empty_candidates
from ..rfi.stats import xp_of
from .physics import delay_samples_per_dm
from .plan import DMPlan, Segment

log = logging.getLogger(__name__)

__all__ = [
    "decimate",
    "dedisperse",
    "dm0_mask",
    "prep_reference",
    "reference_search",
    "reference_search_levels",
    "search_series",
]

TILE = 2048
CLIP_CORR = 0.98657  # std of a 3-sigma-truncated unit Gaussian
BLOCK_BASELINE = 64


def _rowstats(x: NDArray[np.float32]) -> tuple[NDArray, NDArray]:
    """Per-row mean and std with one 3-sigma clipped refinement (as the GPU kernel)."""
    x = x.astype(np.float64)
    mu = x.mean(1)
    sd = x.std(1) + 1e-12
    dev = x - mu[:, None]
    ok = np.abs(dev) < 3.0 * sd[:, None]
    n = np.maximum(ok.sum(1), 2)
    t1 = np.where(ok, dev, 0.0).sum(1)
    t2 = np.where(ok, dev * dev, 0.0).sum(1)
    d = t1 / n
    return mu + d, np.sqrt(np.maximum(t2 / n - d * d, 0.0)) / CLIP_CORR


def prep_reference(
    data: ArrayLike,
    rfi: bool = True,
    block: int = 65536,
    chan_clip: float = 5.0,
    time_clip: float = 5.0,
) -> tuple[NDArray[np.float32], int]:
    """Normalise and flag (fast RFI pass) a (nchan, nt) block-wise.

    Returns
    -------
    z : numpy.ndarray
        float32 (nchan, nt) cleaned data (unit variance where unflagged, 0 where flagged).
    nmasked : int
        Number of time samples masked by the DM-0 time mask.
    """
    x = np.asarray(data)
    nchan, nt = x.shape
    if not rfi:
        return np.ascontiguousarray(x, np.float32), 0
    out = np.empty((nchan, nt), np.float32)
    masked = 0
    B = BLOCK_BASELINE
    for t0 in range(0, nt, block):
        blk = np.asarray(x[:, t0 : t0 + block], np.float32)
        n = blk.shape[1]
        mu, sd = _rowstats(blk)
        sc = np.where(sd > 1e-6, 1.0 / (sd + 1e-12), 0.0)
        z = ((blk - mu[:, None]) * sc[:, None]).astype(np.float32)
        z[np.abs(z) > chan_clip] = 0.0
        nb = n // B
        if nb:
            zb = z[:, : nb * B].reshape(nchan, nb, B)
            bm = zb.mean(2) * 8.0  # mean * sqrt(64)
            zb[np.abs(bm) > chan_clip] = 0.0
        s0 = z.sum(0) / nchan
        med = np.median(s0)
        mad = 1.4826 * np.median(np.abs(s0 - med)) + 1e-12
        tmask = np.abs(s0 - med) > time_clip * mad
        if nb:
            sb = (s0[: nb * B] - med).reshape(nb, B).mean(1) * math.sqrt(B)
            tmask[: nb * B] |= np.repeat(np.abs(sb) > time_clip * mad, B)
        masked += int(tmask.sum())
        out[:, t0 : t0 + n] = (z - s0[None, :]) * (~tmask)[None, :]
    return out, masked


def decimate(z: NDArray, d: int, qscale: float = 0.0) -> NDArray[np.float32]:
    """Sum ``d`` consecutive samples and divide by sqrt(d) (keeps unit variance); truncates the tail.

    ``qscale > 0`` emulates the engine's int8 storage: ``clip(rint(qscale * x), -127, 127) / qscale``.
    """
    nchan, nt = z.shape
    n = nt // d
    out = (
        np.asarray(z, np.float32)
        if d == 1
        else (z[:, : n * d].reshape(nchan, n, d).sum(2) / math.sqrt(d)).astype(np.float32)
    )
    if qscale > 0:
        out = np.clip(np.rint(out * qscale), -127, 127).astype(np.float32) / np.float32(qscale)
    return out


def dedisperse(
    zd: NDArray, freqs_mhz: ArrayLike, tres: float, dms: ArrayLike, pre: int = 0, post: int = 0
) -> NDArray[np.float32]:
    """Incoherent dedispersion with exact integer delays.

    Parameters
    ----------
    zd
        (nchan, n) data at resolution ``tres``.
    freqs_mhz
        Channel frequencies (MHz), any order.
    tres
        Time resolution (s).
    dms
        Trial DMs.
    pre, post
        Extra output samples before time 0 and after the end (partial sums / zeros, as on the GPU).

    Returns
    -------
    numpy.ndarray
        (ndm, pre + n + post) series ``sum_c zd[c, t + delay_c] / sqrt(nchan)``; index ``i`` is time
        ``i - pre`` at the highest frequency.
    """
    nchan, n = zd.shape
    k = delay_samples_per_dm(freqs_mhz, tres)
    dms = np.asarray(dms, np.float64)
    L = pre + n + post
    zp = np.zeros((nchan, L + int(np.ceil(k.max() * max(dms.max(initial=0.0), 0.0))) + 2), np.float32)
    zp[:, pre : pre + n] = zd
    out = np.zeros((len(dms), L), np.float32)
    for j, dm in enumerate(dms):
        delay = np.rint(k * dm).astype(np.int64)
        acc = out[j]
        for c in range(nchan):
            acc += zp[c, delay[c] : delay[c] + L]
    out /= np.float32(math.sqrt(nchan))
    return out


def _baseline(Y: NDArray, To: int, detrend: int) -> NDArray:
    """Running-mean baseline of rows of Y (block sums + interpolation between block centres)."""
    BB = BLOCK_BASELINE
    nrow = Y.shape[0]
    nb = -(-To // BB)
    pad = np.zeros((nrow, nb * BB), np.float64)
    pad[:, :To] = Y[:, :To]
    bs = pad.reshape(nrow, nb, BB).sum(2)
    C = np.concatenate([np.zeros((nrow, 1)), np.cumsum(bs, 1)], 1)
    hb = max(1, int(round(detrend / 2 / BB)))
    k = np.arange(nb)
    a = np.maximum(0, k - hb)
    b = np.minimum(nb - 1, k + hb)
    cnt = np.minimum(To, (b + 1) * BB) - a * BB
    bl = (C[:, b + 1] - C[:, a]) / cnt
    li = np.arange(To)
    kf = (li + 0.5) / BB - 0.5
    k0 = np.floor(kf).astype(np.int64)
    f = kf - k0
    f[k0 < 0] = 0.0
    k0[k0 < 0] = 0
    last = k0 >= nb - 1
    f[last] = 0.0
    k0[last] = nb - 1
    k1 = np.minimum(k0 + 1, nb - 1)
    return bl[:, k0] + f * (bl[:, k1] - bl[:, k0])


def search_series(
    series: NDArray,
    widths: list[int],
    chunk: int,
    threshold: float = 6.0,
    stats_stride: int = 4,
    detrend: int = 4096,
    pre: int = 0,
    ntd: Optional[int] = None,
) -> list[tuple[NDArray, NDArray, NDArray, NDArray]]:
    """Chunked boxcar search of dedispersed series (engine semantics).

    Parameters
    ----------
    series
        (nrow, pre + ntd + post) series; column ``i`` is level time ``i - pre``. Must hold at least
        ``max(widths) // 2`` samples after ``ntd`` and ``(max(widths) - 1) // 2`` before 0 (``pre``).
    widths
        Boxcar widths (samples).
    chunk
        Chunk length (level samples) of the per-chunk statistics.
    ntd
        Number of valid level samples (default ``series.shape[1] - pre``).

    Returns
    -------
    list of (row, sample, width_index, snr) arrays, one tuple per chunk with detections.
    """
    nrow = series.shape[0]
    ntd = series.shape[1] - pre if ntd is None else ntd
    w = np.asarray(widths, np.int64)
    lo_max, hi_max = int((w.max() - 1) // 2), int(w.max() // 2)
    if pre < lo_max:
        raise ValueError("series needs at least (max width - 1)//2 samples before time 0")
    To = chunk + lo_max + hi_max
    To += To & 1
    out = []
    for c in range(-(-ntd // chunk)):
        Tc = min(chunk, ntd - c * chunk)
        g0 = c * chunk - lo_max  # level time of local index 0
        Y = np.zeros((nrow, To), np.float64)
        a, b = g0 + pre, min(g0 + pre + To, series.shape[1])
        Y[:, : b - a] = series[:, a:b]
        V = Y - _baseline(Y, To, detrend)
        P = np.concatenate([np.zeros((nrow, 1)), np.cumsum(V, 1)], 1)
        q = np.arange(Tc)
        li = lo_max + q
        sel = ((q // TILE) % stats_stride) == 0
        best = np.full((nrow, Tc), -1e30)
        bw = np.zeros((nrow, Tc), np.int64)
        for wi, ww in enumerate(w):
            lo, hi = (ww - 1) // 2, ww // 2
            bx = (P[:, li + hi + 1] - P[:, li - lo]) / ww
            s = bx[:, sel]
            n0 = s.shape[1]
            m0 = s.mean(1)
            var0 = (np.sum(s * s, 1) - np.sum(s, 1) ** 2 / n0) / (n0 - 1)
            is0 = 1.0 / np.sqrt(np.maximum(var0, 1e-30))
            dv = s - m0[:, None]
            keep = np.abs(dv * is0[:, None]) < 3.0
            cn = np.maximum(keep.sum(1), 2)
            s1 = np.where(keep, dv, 0).sum(1)
            s2 = np.where(keep, dv * dv, 0).sum(1)
            m = m0 + s1 / cn
            var = (s2 - s1 * s1 / cn) / (cn - 1)
            istd = CLIP_CORR / np.sqrt(np.maximum(var, 1e-30))
            snr = (bx - m[:, None]) * istd[:, None]
            upd = snr > best
            best = np.where(upd, snr, best)
            bw = np.where(upd, wi, bw)
        r, t = np.nonzero(best > threshold)
        if len(r):
            out.append((r, c * chunk + t, bw[r, t], best[r, t].astype(np.float32)))
    return out


def dm0_mask(s0: Any, n: Optional[int] = None, time_clip: float = 5.0, block: int = BLOCK_BASELINE) -> Any:
    """DM-0 time mask of the fast RFI pass (NumPy or CuPy, vectorised over leading axes).

    Parameters
    ----------
    s0
        (..., L) float32 band average of the normalised data.
    n
        Statistics (median, 1.4826 MAD) come from the first ``n`` samples (default ``L``); samples from
        ``n`` on are masked.
    time_clip
        Threshold (robust sigma) for single samples and for ``block``-sample means (times sqrt(block)).

    Returns
    -------
    array
        Boolean (..., L), True where masked.
    """
    xp = xp_of(s0)
    L = s0.shape[-1]
    n = L if n is None else n
    med = xp.median(s0[..., :n], axis=-1, keepdims=True)
    mad = 1.4826 * xp.median(xp.abs(s0[..., :n] - med), axis=-1, keepdims=True) + 1e-12
    tmask = xp.abs(s0 - med) > time_clip * mad
    nb = n // block
    if nb:
        sb = (s0[..., : nb * block] - med).reshape((*s0.shape[:-1], nb, block)).mean(-1) * np.float32(np.sqrt(block))
        tmask[..., : nb * block] |= xp.repeat(xp.abs(sb) > time_clip * mad, block, axis=-1)
    tmask[..., n:] = True
    return tmask


def _search_prepared(
    level: Any, f: NDArray, tsamp: float, plan: DMPlan, threshold: float, chunk: int, stats_stride: int, detrend: int
) -> NDArray:
    """Dedisperse and search every plan segment; ``level(d)`` returns the (nchan, nt / d) data at decimation d."""
    recs = []
    for d in plan.levels:
        zd = level(d)
        ntd = zd.shape[1]
        seg: Segment
        for seg in (s for s in plan.segments if s.d == d):
            w = np.asarray(seg.widths)
            pre = int((w.max() - 1) // 2)
            post = chunk + int(w.max()) + 2
            ser = dedisperse(zd, f, tsamp * d, seg.dms, pre=pre, post=post)
            for r, smp, wi, snr in search_series(
                ser, seg.widths, chunk, threshold, stats_stride, detrend, pre=pre, ntd=ntd
            ):
                rec = np.zeros(len(r), CANDIDATE_DTYPE)
                rec["snr"] = snr
                rec["dm"] = seg.dms[r]
                rec["sample"] = smp * d + (d - 1) // 2
                rec["time"] = (rec["sample"] + 0.5) * tsamp
                rec["width"] = w[wi] * d
                rec["d"] = d
                recs.append(rec)
            log.debug("reference: d=%d DM %.2f-%.2f done", d, seg.dm_lo, seg.dm_hi)
    return np.concatenate(recs) if recs else empty_candidates()


def reference_search(
    data: ArrayLike,
    freqs_mhz: ArrayLike,
    tsamp: float,
    plan: DMPlan,
    *,
    threshold: float = 6.0,
    rfi: bool = True,
    chunk: int = 65536,
    stats_stride: int = 4,
    detrend: int = 4096,
    prep_block: int = 65536,
    chan_clip: float = 5.0,
    time_clip: float = 5.0,
    qscale: float = 20.0,
) -> NDArray:
    """Run the full search on the CPU.

    Parameters
    ----------
    data
        (nchan, nt) dynamic spectrum, rows sorted by descending frequency.
    freqs_mhz
        Row frequencies (MHz), descending.
    tsamp
        Native sampling time (s).
    plan
        DM plan (:func:`lwagt.core.dedisp.plan.make_plan`).
    qscale
        Emulate the engine's int8 input quantisation with this scale (0 = keep floats).

    Returns
    -------
    numpy.ndarray
        Candidate table (:data:`lwagt.core.candidates.table.CANDIDATE_DTYPE`), one row per
        (DM trial, time sample) above threshold.
    """
    f = np.asarray(freqs_mhz, np.float64)
    if np.any(np.diff(f) > 0):
        raise ValueError("rows must be sorted by descending frequency")
    z, _ = prep_reference(data, rfi=rfi, block=prep_block, chan_clip=chan_clip, time_clip=time_clip)
    return _search_prepared(lambda d: decimate(z, d, qscale), f, tsamp, plan, threshold, chunk, stats_stride, detrend)


def reference_search_levels(
    levels: Mapping[int, ArrayLike],
    freqs_mhz: ArrayLike,
    tsamp: float,
    plan: DMPlan,
    *,
    threshold: float = 6.0,
    chunk: int = 65536,
    stats_stride: int = 4,
    detrend: int = 4096,
    qscale: float = 20.0,
) -> NDArray:
    """Search pre-quantised int8 levels on the CPU (what :func:`reference_search` does after its prep pass).

    Parameters
    ----------
    levels
        ``{d: (nchan, nt / d) int8}`` for every decimation of the plan: ``rint(qscale * z_d)`` of the
        cleaned, unit-variance data decimated by ``d`` (as written by the engine's prep pass).
    freqs_mhz
        Row frequencies (MHz), descending.
    qscale
        Quantisation scale of the levels.

    Returns
    -------
    numpy.ndarray
        Candidate table, as :func:`reference_search`.
    """
    f = np.asarray(freqs_mhz, np.float64)
    if np.any(np.diff(f) > 0):
        raise ValueError("rows must be sorted by descending frequency")
    missing = [d for d in plan.levels if d not in levels]
    if missing:
        raise ValueError(f"levels missing for decimations {missing}")
    return _search_prepared(
        lambda d: np.asarray(levels[d], np.float32) / np.float32(qscale),
        f, tsamp, plan, threshold, chunk, stats_stride, detrend,
    )  # fmt: skip
