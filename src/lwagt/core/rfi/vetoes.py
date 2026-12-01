"""Candidate-level RFI vetoes and multi-beam coincidence.

* :func:`cand_diagnostics` (GPU): for each candidate, S/N at DM 0 and at trial DMs around the
  candidate DM, and per-sub-band S/N, measured on the cleaned dynamic spectrum.
* :func:`cand_classify`: tests on those diagnostics (DM-0 ratio, single-sub-band dominance, DM extent).
* :func:`multibeam_coincidence`: events seen in many beams at once are terrestrial.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..constants import K_DM

__all__ = [
    "DM_OFFSETS",
    "cand_classify",
    "cand_diagnostics",
    "dm_delay_per_unit",
    "expected_dm_curve",
    "multibeam_coincidence",
]

#: Trial DM offsets of the diagnostics, in units of delta_w (the DM error that smears a pulse by one width).
DM_OFFSETS = (-16.0, -8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0, 16.0)


def dm_delay_per_unit(freqs_mhz: ArrayLike, f_ref_mhz: float, tsamp: float) -> NDArray[np.float64]:
    """Delay (samples per DM unit) of every channel relative to ``f_ref_mhz``."""
    return np.asarray(K_DM * (np.asarray(freqs_mhz, np.float64) ** -2 - f_ref_mhz**-2) / tsamp)


def expected_dm_curve(kd: ArrayLike, dm: float, w: int, ddms: ArrayLike) -> NDArray[np.float64]:
    """Expected S/N(dm + ddm) / S/N(dm) of a width-``w`` (samples) boxcar pulse at ``dm``.

    Searched with a width-``w`` boxcar at the best time, for the actual channel set (integer-sample
    delays), independent white noise per channel.
    """
    kd = np.asarray(kd, np.float64)
    N = len(kd)
    out = []
    d0 = np.rint(kd * dm).astype(np.int64)
    for dd in np.atleast_1d(ddms):
        s = np.rint(kd * (dm + dd)).astype(np.int64) - d0
        s -= s.min()
        p = np.convolve(np.bincount(s), np.ones(w))
        out.append(np.convolve(p, np.ones(w)).max() / (N * w))
    return np.array(out)


def cand_diagnostics(
    X: Any,
    tg0: int,
    kd: ArrayLike,
    cands: NDArray,
    nsb: int = 8,
    xs: Sequence[float] = DM_OFFSETS,
    noff: int = 24,
    dm_max: Optional[float] = None,
) -> Optional[dict]:
    """Per-candidate diagnostics on the cleaned GPU window ``X`` (nchan, L); column 0 is sample ``tg0``.

    Parameters
    ----------
    cands
        Structured array with ``sample`` (top-of-band box start convention of the window), ``width``
        (samples), ``dm``, ``snr``.
    kd
        Delay per DM unit (samples) of every row relative to the top of the band.
    nsb
        Number of sub-bands.

    Returns
    -------
    dict or None
        ``snr_dm`` (ncand, 1 + len(xs)) S/N at DM 0 and at ``dm + x delta_w``; ``snr_sb`` (ncand, nsb)
        per-sub-band S/N at the candidate DM; ``trial_dms``; ``xs``; ``jb`` (column of offset 0).
    """
    import cupy as cp

    from .chain import _tn, kern

    nchan, L = X.shape
    nc = len(cands)
    if nc == 0:
        return None
    kd = np.asarray(kd, np.float64)
    sbid = np.empty(nchan, np.int32)
    o_ = np.argsort(kd)
    sbid[o_] = (np.arange(nchan) * nsb // nchan).astype(np.int32)
    w = np.maximum(cands["width"].astype(np.int64), 1)
    dm = cands["dm"].astype(np.float64)
    span = kd.max() - kd.min()
    delta = w / max(span, 1e-9)
    xsa = np.asarray(xs, np.float64)
    dms = np.concatenate([np.zeros((nc, 1)), dm[:, None] + xsa[None, :] * delta[:, None]], 1)
    dms = np.clip(dms, 0, dm_max if dm_max is not None else np.inf)
    nj = dms.shape[1]
    kmed = float(np.median(kd))
    delay = np.rint(dms[:, :, None] * kd[None, None, :]).astype(np.int64)
    shift = np.rint((dms - dm[:, None]) * kmed).astype(np.int64)
    delay = delay - shift[:, :, None]
    lo = (w - 1) // 2
    tcol = cands["sample"].astype(np.int64) - lo - tg0
    span_t = 100 * int(max(w.max(), 16))
    offs = np.linspace(-span_t, span_t, noff).astype(np.int64)
    offs = np.r_[0, offs[np.abs(offs) > 4 * w.max()]]
    nk = len(offs)
    out = cp.zeros((nc, nj, nk, nsb), cp.float32)
    kern(f"candsum<{_tn(X)}>")(
        (nc, nj, nk), (256,),
        (X, np.int64(X.strides[0] // X.itemsize), np.int32(nchan), np.int32(L), cp.asarray(tcol.astype(np.int32)),
         cp.asarray(w.astype(np.int32)), cp.asarray(delay.reshape(nc * nj, nchan).astype(np.int32)),
         cp.asarray(offs.astype(np.int32)), np.int32(nj), np.int32(nk), cp.asarray(sbid), np.int32(nsb), out),
        shared_mem=4 * nsb,
    )  # fmt: skip
    o = cp.asnumpy(out)
    on, offv = o[:, :, 0, :], o[:, :, 1:, :]

    def rsd(a: NDArray, axis: int) -> tuple[NDArray, NDArray]:
        med = np.median(a, axis=axis)
        return 1.4826 * np.median(np.abs(a - np.expand_dims(med, axis)), axis=axis), med

    s_tot, m_tot = rsd(offv.sum(-1), 2)
    snr_dm = (on.sum(-1) - m_tot) / np.maximum(s_tot, 1e-12)
    jb = 1 + int(np.argmin(np.abs(xsa)))
    s_sb, m_sb = rsd(offv[:, jb], 1)
    snr_sb = (on[:, jb] - m_sb) / np.maximum(s_sb, 1e-12)
    return dict(snr_dm=snr_dm, snr_sb=snr_sb, xs=xsa, trial_dms=dms, jb=jb)


def cand_classify(
    cl: NDArray,
    diag: Optional[dict],
    kd: ArrayLike,
    snr_thr: float = 6.0,
    r0_max: float = 0.5,
    curve_sig: float = 4.0,
    curve_rel: float = 0.3,
    occ_max: float = 0.5,
    extent_max: float = 3.0,
    dm_min: float = 1.0,
    use_curve: bool = False,
) -> dict[str, NDArray[np.bool_]]:
    """Candidate-level RFI tests (True = RFI-like) on clusters ``cl`` with diagnostics ``diag`` (same order).

    Tests
    -----
    dm0
        S/N(DM 0) / S/N(DM) > ``r0_max`` or DM < ``dm_min`` (a dispersed pulse loses its S/N at DM 0).
    band
        More than ``occ_max`` of the positive sub-band signal in one sub-band.
    extent
        Cluster DM extent > ``extent_max`` x the extent expected for its S/N and width.
    curve
        Some trial DM keeps much more S/N than a dispersed broadband pulse can (off by default: it
        rejected 11-19 % of injected real pulses).

    Returns
    -------
    dict
        Boolean arrays per test and the verdict ``"rfi"`` (``dm0 | band | extent`` [| ``curve``]).
    """
    kd = np.asarray(kd, np.float64)
    nc = len(cl)
    res = {k: np.zeros(nc, bool) for k in ("dm0", "curve", "band", "extent")}
    if nc == 0 or diag is None:
        res["rfi"] = np.zeros(nc, bool)
        return res
    sdm, xs, jb = diag["snr_dm"], diag["xs"], diag["jb"]
    ref = np.maximum(sdm[:, jb], 1e-3)
    res["dm0"] = (sdm[:, 0] / ref > r0_max) | (cl["dm"] < dm_min)
    pos = np.clip(diag["snr_sb"], 0, None)
    res["band"] = (pos.max(1) / np.maximum(pos.sum(1), 1e-6) > occ_max) & (pos.sum(1) > 0)
    span = kd.max() - kd.min()
    for i in range(nc):
        dmi = float(cl["dm"][i])
        w = int(max(cl["width"][i], 1))
        if dmi < dm_min:
            continue
        dd = diag["trial_dms"][i, 1:] - dmi
        ex = sdm[i, 1:] - expected_dm_curve(kd, dmi, w, dd) * ref[i]
        ok = np.abs(xs) >= 2
        res["curve"][i] = bool(np.any(ok & (ex > curve_sig) & (ex > curve_rel * ref[i])))
        snr = float(cl["snr"][i])
        if snr > snr_thr:
            dg = (w / span) * np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64])
            e = expected_dm_curve(kd, dmi, w, np.minimum(dg, dmi)) * snr
            below = np.nonzero(e < snr_thr)[0]
            ext = dg[below[0]] if len(below) else dmi
            obs = float(max(cl["dm_max"][i] - dmi, dmi - cl["dm_min"][i]))
            res["extent"][i] = obs > extent_max * ext + 0.5
    res["rfi"] = res["dm0"] | res["band"] | res["extent"] | (res["curve"] if use_curve else False)
    return res


def multibeam_coincidence(
    cluster_lists: dict[Any, NDArray],
    tol_s: float = 0.5,
    dm_tol_frac: float = 0.2,
    nbeam_max: int = 3,
    snr_min: float = 6.0,
) -> dict[Any, tuple[NDArray[np.int32], NDArray[np.bool_]]]:
    """Flag events seen in more than ``nbeam_max`` beams.

    Parameters
    ----------
    cluster_lists
        ``{beam: clusters}`` with fields ``time`` (s, top of band), ``dm``, ``snr``.
    tol_s, dm_tol_frac
        Coincidence window: ``|dt| <= tol_s`` and ``|dDM| < dm_tol_frac * DM + 2``.

    Returns
    -------
    dict
        ``{beam: (number of beams seeing each cluster with S/N >= snr_min, RFI flag)}``.
    """
    beams = list(cluster_lists)
    allc = [(b, cluster_lists[b][cluster_lists[b]["snr"] >= snr_min]) for b in beams]
    out = {}
    for b, c in allc:
        nseen = np.ones(len(c), np.int32)
        for b2, c2 in allc:
            if b2 == b or len(c2) == 0 or len(c) == 0:
                continue
            o = np.argsort(c2["time"])
            t2, d2 = c2["time"][o], c2["dm"][o]
            lo = np.searchsorted(t2, c["time"] - tol_s)
            hi = np.searchsorted(t2, c["time"] + tol_s, side="right")
            for i in range(len(c)):
                if hi[i] > lo[i] and np.any(np.abs(d2[lo[i] : hi[i]] - c["dm"][i]) < dm_tol_frac * c["dm"][i] + 2.0):
                    nseen[i] += 1
        out[b] = (nseen, nseen > nbeam_max)
    return out
