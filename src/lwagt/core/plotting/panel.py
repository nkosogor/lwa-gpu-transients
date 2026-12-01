"""Single-pulse diagnostic panel.

:func:`pulse_panel_data` (NumPy only) refines a candidate on a local (DM, width) grid and computes:

* the dedispersed, boxcar-smoothed S/N profile;
* the dedispersed dynamic spectrum (sub-bands x time bins);
* the DM-time "bowtie" S/N image (delays referenced to the band centre, so it is a symmetric X);
* the raw (dispersed) sweep with the **same** sub-band and time binning;
* S/N versus trial DM with the analytic expectation for a boxcar pulse.

:func:`plot_pulse_panel` draws them with matplotlib (optional dependency, imported lazily).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..constants import K_DM

__all__ = ["PanelData", "plot_pulse_panel", "pulse_panel_data"]


def _robust_std(x: NDArray, axis: Optional[int] = None) -> Any:
    med = np.nanmedian(x, axis=axis, keepdims=True)
    return 1.4826 * np.nanmedian(np.abs(x - med), axis=axis)


def _boxcar(ts: NDArray, w: int) -> NDArray:
    """Trailing boxcar sum / sqrt(w) (NaN for the first w-1 samples)."""
    if w <= 1:
        return ts.astype(np.float64)
    c = np.concatenate([[0.0], np.cumsum(ts, dtype=np.float64)])
    out = np.full(len(ts), np.nan)
    out[w - 1 :] = (c[w:] - c[:-w]) / np.sqrt(w)
    return out


def _dedisperse(dyn: NDArray, freqs: NDArray, dm: float, tsamp: float, fref: float) -> tuple[NDArray, int]:
    """Integer-sample dedispersion of (nchan, T) to reference ``fref``; zero padded at the end."""
    d = np.rint(K_DM * dm * (freqs**-2 - fref**-2) / tsamp).astype(np.int64)
    dmin = int(d.min())
    d -= dmin
    T = dyn.shape[1]
    pad = np.concatenate([dyn, np.zeros((dyn.shape[0], int(d.max())), dyn.dtype)], 1)
    idx = np.arange(T)[None, :] + d[:, None]
    return np.take_along_axis(pad, idx, 1), dmin


@dataclass
class PanelData:
    """Everything the panel shows (all times in s relative to the refined peak)."""

    snr: float
    dm: float
    width: int
    t_peak: float
    tsamp: float
    f_lo: float
    f_hi: float
    profile_t: NDArray
    profile: NDArray
    dedisp_img: NDArray
    raw_img: NDArray
    raw_t0: float
    tbin: int
    sub_freqs: NDArray
    bowtie: NDArray
    bowtie_dms: NDArray
    bowtie_half: float
    snr_vs_dm: NDArray
    snr_expected: NDArray
    dm_catalog: Optional[float] = None
    info: dict = field(default_factory=dict)


def _subband(x: NDArray, bin_of: NDArray, good: NDArray, nsub: int) -> NDArray:
    out = np.full((nsub, x.shape[1]), np.nan)
    for k in range(nsub):
        sel = (bin_of == k) & good
        if sel.any():
            out[k] = x[sel].mean(0)
    return out


def _tdown(x: NDArray, f: int) -> NDArray:
    n = (x.shape[1] // f) * f
    return x[:, :n].reshape(x.shape[0], n // f, f).mean(2)


def _zrows(img: NDArray, clip: float = np.inf) -> NDArray:
    med = np.nanmedian(img, 1, keepdims=True)
    sd = 1.4826 * np.nanmedian(np.abs(img - med), 1, keepdims=True)
    sd[~np.isfinite(sd) | (sd == 0)] = np.nan
    z = (img - med) / sd
    z[np.abs(z) > clip] = np.nan
    return z


def pulse_panel_data(
    dyn: ArrayLike,
    freqs_mhz: ArrayLike,
    tsamp: float,
    t_guess: float,
    dm_guess: float,
    *,
    t0: float = 0.0,
    ddm: Optional[float] = None,
    ndm: int = 81,
    widths: Sequence[int] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64),
    search_win: float = 0.15,
    show_win: float = 0.25,
    nsub: int = 32,
    chan_clip: float = 5.0,
    dm_catalog: Optional[float] = None,
) -> PanelData:
    """Refine a candidate and compute the panel images.

    Parameters
    ----------
    dyn
        (nchan, T) dynamic spectrum covering the pulse and its full sweep (plus some context).
    freqs_mhz
        Row frequencies (MHz), any order.
    tsamp
        Sampling time (s).
    t_guess, dm_guess
        Approximate arrival time at the top of the band (s, same clock as ``t0``) and DM.
    t0
        Time of column 0 of ``dyn``.
    ddm
        Half-range of the local DM grid (default: DM error that smears 0.1 s across the band, 0.5-4).
    widths
        Boxcar widths (samples) of the local search.
    search_win, show_win
        Half-windows (s) of the local peak search and of the displayed profile.
    nsub
        Number of frequency sub-bands of the images.
    chan_clip
        Channels whose robust std is a > ``chan_clip`` sigma outlier are masked.
    """
    x = np.asarray(dyn, np.float64)
    f = np.asarray(freqs_mhz, np.float64)
    o = np.argsort(f)
    x, f = x[o], f[o]
    med = np.median(x, 1, keepdims=True)
    sd = _robust_std(x, 1)
    good = np.isfinite(sd) & (sd > 0)
    x[good] = (x[good] - med[good]) / sd[good][:, None]
    x[~good] = 0
    chs = np.std(x, 1)
    if good.sum() > 3:
        z = (chs - np.median(chs[good])) / (_robust_std(chs[good]) + 1e-9)
        good &= np.abs(z) < chan_clip
    x[~good] = 0
    x[good] -= x[good].mean(1, keepdims=True)
    ng = max(int(good.sum()), 1)
    flo, fhi = float(f[good].min()), float(f[good].max())
    fc = 0.5 * (flo + fhi)
    kband = K_DM * (flo**-2 - fhi**-2)
    if ddm is None:
        ddm = float(np.clip(0.1 / kband, 0.5, 4.0))
    dms = np.linspace(max(0.0, dm_guess - ddm), dm_guess + ddm, ndm)
    tc = int(round((t_guess - t0) / tsamp))
    lo, hi = tc - int(search_win / tsamp), tc + int(search_win / tsamp)
    best = (-np.inf, dm_guess, 1, tc)
    for dm in dms:
        dd, _ = _dedisperse(x, f, dm, tsamp, fhi)
        ts = dd[good].sum(0) / np.sqrt(ng)
        for w in widths:
            b = _boxcar(ts, w)
            noise = _robust_std(b[np.isfinite(b)])
            seg = b[max(lo + w - 1, w - 1) : hi + w]
            if seg.size == 0 or not np.isfinite(seg).any():
                continue
            j = int(np.nanargmax(seg)) + max(lo + w - 1, w - 1)
            snr = (b[j] - np.nanmedian(b)) / noise
            if snr > best[0]:
                best = (snr, dm, w, j)
    snr, bdm, bw, bj = best
    # bowtie at the best width, band-centre reference
    half = int(0.12 / tsamp)
    shift = int(np.rint(K_DM * bdm * (fc**-2 - fhi**-2) / tsamp))
    bow = []
    for dm in dms:
        dd, dmin = _dedisperse(x, f, dm, tsamp, fc)
        b = _boxcar(dd[good].sum(0) / np.sqrt(ng), bw)
        b = (b - np.nanmedian(b)) / _robust_std(b[np.isfinite(b)])
        c = bj + shift + dmin
        row = np.full(2 * half, np.nan)
        a0, a1 = c - half, c + half
        s0, s1 = max(a0, 0), min(a1, len(b))
        if s1 > s0:
            row[s0 - a0 : s1 - a0] = b[s0:s1]
        bow.append(row)
    bowa = np.array(bow)
    snr_dm = np.nanmax(np.where(np.isfinite(bowa), bowa, -np.inf), 1)
    W = bw * tsamp
    dt = np.abs(dms - bdm) * kband
    expect = snr * np.where(dt < W, 1.0, np.sqrt(W / np.maximum(dt, 1e-12)))
    # profile and images
    dd, _ = _dedisperse(x, f, bdm, tsamp, fhi)
    prof = _boxcar(dd[good].sum(0) / np.sqrt(ng), bw)
    prof = (prof - np.nanmedian(prof)) / _robust_std(prof[np.isfinite(prof)])
    h = (bw - 1) // 2  # trailing boxcar -> centred profile
    profc = np.full(len(prof), np.nan)
    profc[: len(prof) - h] = prof[h:]
    nwin = int(show_win / tsamp)
    centre = bj - (bw - 1) // 2  # boxcar is trailing: centre of the window
    p0, p1 = max(centre - nwin, 0), min(centre + nwin, x.shape[1])
    fb = np.linspace(flo, fhi + 1e-9, nsub + 1)
    bin_of = np.clip(np.digitize(f, fb) - 1, 0, nsub - 1)
    tbin = max(1, bw // 2)
    ds = _zrows(_tdown(_subband(dd[:, p0:p1], bin_of, good, nsub), tbin))
    r1 = min(x.shape[1], p1 + int(np.ceil(bdm * kband / tsamp)))
    raw = _zrows(_tdown(_subband(x[:, p0:r1], bin_of, good, nsub), tbin), clip=10.0)
    t_peak = t0 + (centre + 0.5) * tsamp
    return PanelData(
        snr=float(snr), dm=float(bdm), width=int(bw), t_peak=float(t_peak), tsamp=tsamp, f_lo=flo, f_hi=fhi,
        profile_t=(np.arange(p0, p1) - centre) * tsamp, profile=profc[p0:p1], dedisp_img=ds,
        raw_img=raw, raw_t0=(p0 - centre) * tsamp, tbin=tbin, sub_freqs=0.5 * (fb[1:] + fb[:-1]), bowtie=bowa,
        bowtie_dms=dms, bowtie_half=half * tsamp, snr_vs_dm=snr_dm, snr_expected=expect, dm_catalog=dm_catalog,
        info=dict(nchan_good=int(good.sum()), ddm=ddm),
    )  # fmt: skip


def plot_pulse_panel(pd: PanelData, title: str = "", out: Union[str, None] = None, dpi: int = 130) -> Any:
    """Draw the panel; returns the matplotlib Figure (saved to ``out`` if given)."""
    try:
        import matplotlib

        if out is not None:
            matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install 'lwagt[plot]'") from exc
    ms = 1e3
    fig = plt.figure(figsize=(13, 8))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 2.2], width_ratios=[1.2, 1.2, 1.1], hspace=0.35, wspace=0.32)
    tw = pd.width * pd.tsamp
    ax = fig.add_subplot(gs[0, 0])
    prof = pd.profile[: len(pd.profile_t)]
    ax.plot(pd.profile_t[: len(prof)] * ms, prof, "k", lw=0.8)
    ax.axvspan(-tw / 2 * ms, tw / 2 * ms, color="r", alpha=0.15)
    ax.set_ylabel("S/N")
    ax.set_title(f"dedispersed, DM {pd.dm:.2f}, boxcar {tw * ms:.1f} ms", fontsize=9)
    ax = fig.add_subplot(gs[1, 0])
    tb = pd.tbin * pd.tsamp
    ext: tuple[float, float, float, float] = (
        float(pd.profile_t[0] * ms),
        float((pd.profile_t[0] + pd.dedisp_img.shape[1] * tb) * ms),
        float(pd.sub_freqs[0]),
        float(pd.sub_freqs[-1]),
    )
    ax.imshow(pd.dedisp_img, aspect="auto", origin="lower", cmap="viridis", extent=ext, vmin=-1.5, vmax=4)
    ax.set_xlabel("time from peak (ms)")
    ax.set_ylabel("frequency (MHz)")
    ax.set_title(f"dedispersed dynamic spectrum ({tb * ms:.1f} ms bins)", fontsize=9)
    ax = fig.add_subplot(gs[:, 1])
    ext = (pd.raw_t0 * ms, (pd.raw_t0 + pd.raw_img.shape[1] * tb) * ms, float(pd.sub_freqs[0]), float(pd.sub_freqs[-1]))
    ax.imshow(pd.raw_img, aspect="auto", origin="lower", cmap="viridis", extent=ext, vmin=-1.5, vmax=4)
    ff = np.linspace(pd.f_lo, pd.f_hi, 100)
    gap = 6 * tw * ms + 25
    for off in (-gap, gap):
        ax.plot(K_DM * pd.dm * (ff**-2 - pd.f_hi**-2) * ms + off, ff, color="w", ls=(0, (3, 5)), lw=0.7, alpha=0.6)
    ax.set_xlabel("time from peak at top of band (ms)")
    ax.set_title("raw (dispersed), same binning; guides = sweep (offset)", fontsize=9)
    ax = fig.add_subplot(gs[1, 2])
    im = ax.imshow(
        pd.bowtie, aspect="auto", origin="lower", cmap="magma_r", vmin=0, vmax=max(pd.snr, 6),
        extent=(-pd.bowtie_half * ms, pd.bowtie_half * ms, float(pd.bowtie_dms[0]), float(pd.bowtie_dms[-1])),
    )  # fmt: skip
    if pd.dm_catalog is not None:
        ax.axhline(pd.dm_catalog, color="c", ls="--", lw=1)
    ax.set_xlabel("time (ms, band-centre ref.)")
    ax.set_ylabel("trial DM")
    ax.set_title("DM-time bowtie (S/N)", fontsize=9)
    fig.colorbar(im, ax=ax, orientation="horizontal", label="S/N", pad=0.18)
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(pd.bowtie_dms, pd.snr_vs_dm, "k", lw=1, label="measured")
    ax.plot(pd.bowtie_dms, pd.snr_expected, "r:", lw=1, label="expected")
    ax.set_xlabel("trial DM", fontsize=8)
    ax.set_ylabel("peak S/N", fontsize=8)
    ax.legend(fontsize=7)
    fig.suptitle(
        (title + "  " if title else "")
        + f"S/N {pd.snr:.1f}, DM {pd.dm:.2f}, width {tw * ms:.1f} ms, t = {pd.t_peak:.3f} s  [{pd.f_lo:.2f}-{pd.f_hi:.2f} MHz]",
        fontsize=11,
    )
    if out is not None:
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return fig
