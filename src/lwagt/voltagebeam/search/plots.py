"""Giant-pulse panel and search summary plots (matplotlib optional, imported lazily).

:func:`gp_panel` cuts the window around a candidate from a raw filterbank, applies the same per-channel
high-pass as the search, computes the single-pulse panel of :mod:`lwagt.core.plotting` and fits a
scattered profile (:mod:`~lwagt.voltagebeam.search.scattering`) to the dedispersed light curve.
"""

from __future__ import annotations

import os
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ...core.constants import K_DM
from ...core.plotting import PanelData, plot_pulse_panel, pulse_panel_data
from .scattering import fit_scattered_profile, scattered_profile

__all__ = ["gp_panel", "gp_panel_data", "plot_search_summary"]


def gp_panel_data(
    beam: Any,
    t: float,
    dm: float,
    *,
    context: float = 2.0,
    highpass_s: float = 11.0,
    show_win: float = 1.0,
    dm_catalog: Optional[float] = None,
    nsub: int = 48,
) -> tuple[PanelData, Optional[dict[str, float]]]:
    """Panel data and scattered-profile fit for a candidate in an opened raw beam.

    Parameters
    ----------
    beam
        :class:`lwagt.core.io.RawBeam`.
    t, dm
        Candidate time (s, top of the band) and DM.
    context
        Seconds before the pulse and after its sweep that are read.
    highpass_s
        Running-median high-pass window (s); 0 disables. The window read is extended to cover it.
    show_win
        Half-width (s) of the displayed light curve.
    """
    from ...core.rfi import highpass

    f = beam.freqs
    sweep = K_DM * (dm + 4) * (f.min() ** -2 - f.max() ** -2)
    pad = max(context, highpass_s)
    i0 = max(0, int((t - pad) / beam.tsamp))
    i1 = min(beam.nt, int((t + sweep + pad) / beam.tsamp))
    x = beam.physical(i0, i1)
    if highpass_s > 0:
        x = highpass(x, int(round(highpass_s / beam.tsamp)))
    widths = tuple(sorted({int(w) for w in np.unique(np.geomspace(1, max(2, 0.5 / beam.tsamp), 16).astype(int))}))
    pd = pulse_panel_data(
        x, f, beam.tsamp, t, dm, t0=i0 * beam.tsamp, widths=widths, show_win=show_win, search_win=0.3,
        nsub=nsub, dm_catalog=dm_catalog,
    )  # fmt: skip
    ok = np.isfinite(pd.profile)
    fit = None
    if ok.sum() > 10:
        # the panel light curve is boxcar-smoothed (box << tau for scattered pulses): this mainly widens sigma
        fit = fit_scattered_profile(pd.profile_t[: len(pd.profile)][ok], pd.profile[ok] / np.sqrt(pd.width))
    return pd, fit


def gp_panel(
    beam: Any,
    t: float,
    dm: float,
    out: Optional[Union[str, os.PathLike]] = None,
    title: str = "",
    **kw: Any,
) -> tuple[Any, PanelData, Optional[dict[str, float]]]:
    """Draw the giant-pulse panel (core single-pulse panel + scattered fit on the light curve).

    Returns ``(figure, panel data, fit)``; saved to ``out`` if given.
    """
    pd, fit = gp_panel_data(beam, t, dm, **kw)
    fig = plot_pulse_panel(pd, title=title, out=None)
    if fit is not None:
        ax = fig.axes[0]
        tt = pd.profile_t
        model = scattered_profile(tt, fit["amp"], fit["t0"], fit["sigma"], fit["tau"], fit["c"]) * np.sqrt(pd.width)
        ax.plot(tt * 1e3, model, color="C3", lw=1.0, label=f"scattered fit: tau = {fit['tau'] * 1e3:.0f} ms")
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    if out is not None:
        fig.savefig(out, dpi=130, bbox_inches="tight")
    return fig, pd, fit


def plot_search_summary(
    clusters: NDArray,
    out: Optional[Union[str, os.PathLike]] = None,
    title: str = "",
    snr_min: float = 6.0,
    dm_mark: Optional[float] = None,
) -> Any:
    """DM-time plane of the clusters (marker size ~ S/N), S/N histogram and S/N versus DM."""
    try:
        import matplotlib

        if out is not None:
            matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install 'lwagt[plot]'") from exc
    c = clusters[clusters["snr"] >= snr_min] if len(clusters) else clusters
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
    if len(c):
        s = 4 + 8 * (c["snr"] - snr_min) ** 1.3
        sc = ax[0].scatter(c["time"], c["dm"], s=s, c=np.log2(np.maximum(c["width"], 1)), cmap="viridis", alpha=0.7)
        fig.colorbar(sc, ax=ax[0], label="log2 width (samples)")
        ax[1].hist(c["snr"], bins=40, log=True, color="0.4")
        ax[2].plot(c["dm"], c["snr"], ".", ms=3, color="k")
    if dm_mark is not None:
        ax[0].axhline(dm_mark, color="C3", ls=":", lw=0.8)
        ax[2].axvline(dm_mark, color="C3", ls=":", lw=0.8)
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("DM (pc cm$^{-3}$)")
    ax[1].set_xlabel("S/N")
    ax[2].set_xlabel("DM")
    ax[2].set_ylabel("S/N")
    fig.suptitle((title + "  " if title else "") + f"{len(c)} clusters with S/N >= {snr_min:g}")
    fig.tight_layout()
    if out is not None:
        fig.savefig(out, dpi=130, bbox_inches="tight")
    return fig
