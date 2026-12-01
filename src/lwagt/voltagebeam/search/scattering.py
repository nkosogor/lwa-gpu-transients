"""Scattered pulse profiles: model, single-pulse fit and the scattering spectrum tau(nu) of stacked pulses.

Model: a Gaussian of width ``sigma`` convolved with a one-sided exponential of time constant ``tau``
(thin-screen scattering), unit area, scaled by ``amp`` on a constant ``c``:

.. math:: f(t) = \\frac{A}{2\\tau}\\exp\\!\\left(\\frac{\\sigma^2}{2\\tau^2} - \\frac{t-t_0}{\\tau}\\right)
          \\mathrm{erfc}\\!\\left(\\frac{1}{\\sqrt2}\\left(\\frac{\\sigma}{\\tau} - \\frac{t-t_0}{\\sigma}\\right)\\right) + c

``t0`` is the unscattered (intrinsic) arrival time. The product is evaluated with the scaled
complementary error function where the exponential would overflow.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["fit_scattered_profile", "scattered_profile", "stack_and_fit", "subband_series"]


def scattered_profile(t: ArrayLike, amp: float, t0: float, sigma: float, tau: float, c: float = 0.0) -> NDArray:
    """Gaussian (``sigma``) convolved with a one-sided exponential (``tau``), area ``amp``, plus ``c``."""
    from scipy.special import erfc, erfcx

    tau = max(float(tau), 1e-9)
    sigma = max(float(sigma), 1e-9)
    x = np.asarray(t, np.float64) - t0
    z = (sigma / tau - x / sigma) / np.sqrt(2.0)
    with np.errstate(over="ignore", under="ignore"):
        pos = erfcx(np.maximum(z, 0.0)) * np.exp(-0.5 * (x / sigma) ** 2)
        neg = np.exp(np.minimum(0.5 * (sigma / tau) ** 2 - x / tau, 700.0)) * erfc(np.minimum(z, 0.0))
    return c + amp * 0.5 / tau * np.where(z > 0, pos, neg)


def fit_scattered_profile(
    t: ArrayLike,
    y: ArrayLike,
    *,
    sigma_bounds: tuple[float, float] = (1e-4, 0.1),
    tau_bounds: tuple[float, float] = (1e-4, 2.0),
    p0: Optional[Sequence[float]] = None,
) -> Optional[dict[str, float]]:
    """Least-squares fit of :func:`scattered_profile` to a pulse profile.

    Parameters
    ----------
    t, y
        Times (s) and profile (any units; noise of order 1 if the errors are to be meaningful).
    sigma_bounds, tau_bounds
        Bounds of the Gaussian width and the scattering time (s).
    p0
        Initial ``(amp, t0, sigma, tau, c)``; default from the profile peak.

    Returns
    -------
    dict or None
        ``amp, t0, sigma, tau, c`` and their 1-sigma errors (``*_err``), or None if the fit failed.
    """
    from scipy.optimize import curve_fit

    t = np.asarray(t, np.float64)
    y = np.asarray(y, np.float64)
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) < 6:
        return None
    if p0 is None:
        k = int(np.argmax(np.convolve(y, np.ones(5) / 5, "same")))
        dt = float(np.median(np.diff(t)))
        tau0 = float(np.clip(10 * dt, tau_bounds[0], tau_bounds[1]))
        sig0 = float(np.clip(3 * dt, sigma_bounds[0], sigma_bounds[1]))
        p0 = [max(y[k], 1e-6) * 2 * tau0, t[k] - tau0, sig0, tau0, float(np.median(y))]
    lo = [0.0, t[0], sigma_bounds[0], tau_bounds[0], -np.inf]
    hi = [np.inf, t[-1], sigma_bounds[1], tau_bounds[1], np.inf]
    p0a = np.clip(np.asarray(p0, np.float64), np.array(lo) + 1e-12, np.array(hi) - 1e-12)
    try:
        popt, pcov = curve_fit(scattered_profile, t, y, p0=p0a, bounds=(lo, hi), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    err = np.sqrt(np.abs(np.diag(pcov)))
    names = ("amp", "t0", "sigma", "tau", "c")
    out = {n: float(v) for n, v in zip(names, popt)}
    out.update({f"{n}_err": float(e) for n, e in zip(names, err)})
    return out


def subband_series(
    dyn: ArrayLike, freqs_mhz: ArrayLike, tsamp: float, dm: float, nsub: int = 8, chan_ok: Optional[ArrayLike] = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Dedisperse a (nchan, nt) dynamic spectrum at one DM into ``nsub`` sub-band series.

    Integer-sample shifts referenced to the highest frequency; channels are normalised by their median
    and robust std first, and samples shifted beyond the end are dropped (series length shrinks by the
    maximum delay).

    Returns
    -------
    (series, sub_freqs)
        (nsub, nt_out) sum over the channels of each sub-band divided by sqrt(n), and the sub-band centres
        (ascending frequency).
    """
    from ...core.constants import K_DM

    x = np.asarray(dyn, np.float64)
    f = np.asarray(freqs_mhz, np.float64)
    o = np.argsort(f)
    x, f = x[o], f[o]
    ok = np.ones(len(f), bool) if chan_ok is None else np.asarray(chan_ok, bool)[o]
    med = np.median(x, axis=1, keepdims=True)
    sd = 1.4826 * np.median(np.abs(x - med), axis=1, keepdims=True)
    ok &= np.isfinite(sd[:, 0]) & (sd[:, 0] > 0)
    x = np.where(ok[:, None], (x - med) / np.where(sd > 0, sd, 1.0), 0.0)
    d = np.rint(K_DM * dm * (f**-2 - f.max() ** -2) / tsamp).astype(np.int64)
    nt = x.shape[1] - int(d.max())
    if nt <= 0:
        raise ValueError("data shorter than the dispersion sweep")
    edges = np.linspace(0, len(f), nsub + 1).astype(int)
    out = np.zeros((nsub, nt))
    for b in range(nsub):
        rows = np.arange(edges[b], edges[b + 1])
        rows = rows[ok[rows]]
        if len(rows) == 0:
            continue
        acc = np.zeros(nt)
        for r in rows:
            acc += x[r, d[r] : d[r] + nt]
        out[b] = acc / np.sqrt(len(rows))
    sub_f = np.array([f[edges[b] : edges[b + 1]].mean() for b in range(nsub)])
    return out, sub_f


def stack_and_fit(
    sub: ArrayLike,
    sub_freqs: ArrayLike,
    tsamp: float,
    times: ArrayLike,
    *,
    nband: int = 4,
    pre: float = 0.6,
    post: float = 1.4,
    search: tuple[float, float] = (-0.3, 0.4),
    smooth: float = 0.05,
    tau_bounds: tuple[float, float] = (0.002, 2.0),
) -> dict[str, Any]:
    """Stack pulses (aligned on their full-band peak) in ``nband`` frequency bands and fit tau per band.

    Parameters
    ----------
    sub
        (nsub, nt) dedispersed sub-band series (:func:`subband_series`).
    sub_freqs
        Sub-band centre frequencies (MHz).
    tsamp
        Sampling time (s).
    times
        Approximate pulse times (s, same clock as the series).
    nband
        Number of bands the sub-bands are grouped into.
    pre, post
        Stack window before / after the peak (s).
    search
        Window (s, relative to each time) in which the smoothed full-band peak is searched.
    smooth
        Boxcar (s) used to find the peak.

    Returns
    -------
    dict
        ``n_stacked``, ``bands`` (``f_mhz``, ``tau``, ``tau_err``, ``sigma`` per band) and, with at least two
        fitted bands, ``alpha`` of ``tau ~ nu^alpha``; ``t`` and ``profiles`` hold the stacks.
    """
    s = np.asarray(sub, np.float64)
    fs = np.asarray(sub_freqs, np.float64)
    g = max(1, s.shape[0] // nband)
    sb = np.array([s[i * g : (i + 1) * g].sum(0) for i in range(nband)])
    fb = np.array([fs[i * g : (i + 1) * g].mean() for i in range(nband)])
    full = sb.sum(0)
    k = max(1, int(smooth / tsamp))
    sm = np.convolve(full, np.ones(k) / k, "same")
    npre, npost = int(pre / tsamp), int(post / tsamp)
    st = np.zeros((nband, npre + npost))
    n = 0
    for t in np.atleast_1d(times):
        i = int(t / tsamp)
        lo, hi = i + int(search[0] / tsamp), i + int(search[1] / tsamp)
        if lo - npre < 0 or hi + npost > len(full) or hi <= lo:
            continue
        p = lo + int(np.argmax(sm[lo:hi]))
        seg = sb[:, p - npre : p + npost]
        base = np.median(sb[:, p - npre : p - npre // 2], axis=1, keepdims=True)
        st += seg - base
        n += 1
    tt = (np.arange(npre + npost) - npre) * tsamp
    res: dict[str, Any] = dict(n_stacked=n, bands=[], t=tt, profiles=st / max(n, 1))
    for b in range(nband):
        r = fit_scattered_profile(tt, st[b] / max(n, 1), tau_bounds=tau_bounds) if n else None
        if r is None:
            res["bands"].append(dict(f_mhz=float(fb[b])))
        else:
            res["bands"].append(dict(f_mhz=float(fb[b]), tau=r["tau"], tau_err=r["tau_err"], sigma=r["sigma"]))
    okb = [r for r in res["bands"] if "tau" in r and r["tau"] > 0]
    if len(okb) >= 2:
        lf = np.log([r["f_mhz"] for r in okb])
        lt = np.log([r["tau"] for r in okb])
        res["alpha"] = float(np.polyfit(lf, lt, 1)[0])
    return res
