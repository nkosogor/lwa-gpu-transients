"""Calibration helpers: applying gains, the astrometric frame tie and a point-source gain solver.

Gain convention: a calibration table holds *multiplicative corrections* ``g`` per (channel, input),
input index ``2 s + p``; calibrated visibilities are ``g_i V_ij conj(g_j)`` and ``g = 0`` flags an input.
Equivalently the data are ``V = G M G^H`` with apparent gains ``G = 1 / g`` and the sky model ``M``.

* :func:`stokes_i`: calibrated Stokes I and weights.
* :func:`frame_tie`: removes a direction-independent position offset ``(dl, dm)`` (an antenna-based
  delay gradient that does not affect beamformed S/N but shifts every source) by
  ``g'_i = g_i exp(-2 pi i f r_i . delta / c)``; :func:`frame_offset` measures it from reference sources.
* :func:`solve_gains`: StEFCal per channel and polarisation against a user-supplied point-source sky
  model (apparent fluxes fitted on baselines between antennas with fixed, known gains), solutions
  smoothed to a delay + phase per antenna and subband, poorly fitting antennas flagged. Typical use:
  hold a calibrated core fixed and solve the outriggers.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..beamform.geometry import C_LIGHT
from ..xcorr.correlator import Visibilities

__all__ = [
    "fit_apparent_fluxes",
    "frame_offset",
    "frame_tie",
    "point_source_model",
    "solve_gains",
    "stefcal",
    "stokes_i",
]


def stokes_i(
    vis: Visibilities,
    gains: ArrayLike,
    ant_ok: Optional[ArrayLike] = None,
    chan_ok: Optional[ArrayLike] = None,
    autos: bool = False,
) -> tuple[NDArray[np.complex64], NDArray[np.float32]]:
    """Calibrated Stokes I ``(C, nbl)`` (mean of the valid polarisations) and weights ``(C, nbl)``.

    Parameters
    ----------
    gains
        (C, 2 nstand) multiplicative gains (0 = flagged).
    ant_ok
        Optional (nstand, 2) bool input mask (e.g. only core antennas).
    chan_ok
        Optional (C,) bool channel mask.
    autos
        Keep the autocorrelations (default: weight 0).
    """
    g = np.asarray(gains, np.complex64)
    bi, bj = vis.bl_i, vis.bl_j
    gx, gy = g[:, 0::2], g[:, 1::2]
    V = vis.vis
    Vx = gx[:, bi] * V[:, 0] * np.conj(gx[:, bj])
    Vy = gy[:, bi] * V[:, 1] * np.conj(gy[:, bj])
    nst = gx.shape[1]
    ok = np.ones((nst, 2), bool) if ant_ok is None else np.asarray(ant_ok, bool)
    okx = (np.abs(gx) > 0) & ok[None, :, 0]
    oky = (np.abs(gy) > 0) & ok[None, :, 1]
    wx = (okx[:, bi] & okx[:, bj]).astype(np.float32)
    wy = (oky[:, bi] & oky[:, bj]).astype(np.float32)
    w = wx + wy
    I = np.where(w > 0, (Vx * wx + Vy * wy) / np.maximum(w, 1e-9), 0)
    cw = np.ones(len(V), bool) if chan_ok is None else np.asarray(chan_ok, bool)
    w = (w > 0) * cw[:, None] * (np.ones(len(bi), bool) if autos else (bi != bj))[None, :]
    return (I * w).astype(np.complex64), w.astype(np.float32)


def frame_tie(gains: ArrayLike, freqs_hz: ArrayLike, enu: ArrayLike, dl: float, dm: float) -> NDArray[np.complex64]:
    """Gains with a direction-independent position offset ``(dl, dm)`` (direction cosines) removed.

    A source imaged at ``s0 + delta`` with ``gains`` appears at ``s0`` with the returned gains.
    """
    g = np.asarray(gains, np.complex64)
    f = np.asarray(freqs_hz, np.float64)
    delta = np.array([dl, dm, 0.0])
    ph = np.exp(-2j * np.pi * f[:, None] * (np.asarray(enu, np.float64) @ delta)[None, :] / C_LIGHT)  # (C, nstand)
    return (g * np.repeat(ph, 2, axis=1)).astype(np.complex64)


def frame_offset(
    measured: ArrayLike, catalog: ArrayLike, snr: Optional[ArrayLike] = None, cap: float = 4.0
) -> dict[str, float]:
    """Weighted mean direction-cosine offset ``measured - catalog`` of reference sources.

    Parameters
    ----------
    measured, catalog
        (N, 2) or (N, 3) ENU directions (only l, m are used).
    snr
        Image S/N per source; weights ``snr^2`` capped at ``cap`` times their median (so one very bright
        source does not dominate).
    """
    a = np.atleast_2d(np.asarray(measured, np.float64))[:, :2]
    b = np.atleast_2d(np.asarray(catalog, np.float64))[:, :2]
    d = a - b
    w = np.ones(len(d)) if snr is None else np.asarray(snr, np.float64) ** 2
    w = np.minimum(w, cap * np.median(w))
    dl, dm = (w[:, None] * d).sum(0) / w.sum()
    return dict(
        dl=float(dl), dm=float(dm), scatter_l=float(np.std(d[:, 0])), scatter_m=float(np.std(d[:, 1])), n=len(d)
    )


def _xp_of(xp: Any) -> Any:
    return np if xp is None else xp


def point_source_model(freqs_hz: ArrayLike, enu: ArrayLike, directions: ArrayLike, xp: Any = None) -> Any:
    """Per-antenna phase factors ``E[c, p, s] = exp(+2 pi i f_c r_p . (s - z) / c)`` (C, NA, S)."""
    xp = _xp_of(xp)
    proj = np.asarray(enu, np.float64) @ (np.atleast_2d(np.asarray(directions, np.float64)) - [0, 0, 1.0]).T / C_LIGHT
    ph = 2 * np.pi * np.asarray(freqs_hz, np.float64)[:, None, None] * proj[None]
    return xp.asarray(np.exp(1j * ph).astype(np.complex64))


def fit_apparent_fluxes(R: Any, Gfix: Any, E: Any, Wb: Any, group: int = 16, xp: Any = None) -> NDArray[np.float64]:
    """Least-squares apparent fluxes (C, S) of point sources from calibrated Stokes I of selected baselines.

    ``R`` (C, 2, NA, NA) data, ``Gfix`` (C, 2, NA) apparent gains (0 = unknown), ``E`` from
    :func:`point_source_model`, ``Wb`` (NA, NA) baseline mask. Fluxes are fitted per group of channels.
    """
    xp = _xp_of(xp)
    ok = xp.abs(Gfix) > 0
    Ginv = xp.where(ok, 1.0 / xp.where(ok, Gfix, 1.0), 0.0)
    Rc = R * Ginv[..., :, None] * Ginv.conj()[..., None, :]
    Wf = (ok[..., :, None] & ok[..., None, :]).astype(xp.float32) * Wb[None, None]
    C, S = R.shape[0], E.shape[-1]
    flux = np.zeros((C, S))
    for c0 in range(0, C, group):
        sl = slice(c0, c0 + group)
        A = E[sl][:, :, None, :] * E[sl][:, None, :, :].conj()  # (g, NA, NA, S)
        Rs = (Rc[sl, 0] + Rc[sl, 1]) / 2
        Ws = (Wf[sl, 0] * Wf[sl, 1]).astype(A.dtype)
        AtA = xp.einsum("cpqs,cpqt,cpq->st", A.conj(), A, Ws).real
        Atb = xp.einsum("cpqs,cpq,cpq->s", A.conj(), Rs, Ws).real
        sol = xp.linalg.lstsq(AtA.astype(xp.float64), Atb.astype(xp.float64), rcond=None)[0]
        flux[sl] = sol.get() if xp is not np else sol
    return flux


def stefcal(R: Any, M: Any, G: Any, update: Any, W: Any, niter: int = 30, xp: Any = None) -> Any:
    """StEFCal (Salvini & Wijnholds 2014) per channel and polarisation.

    Parameters
    ----------
    R
        (C, 2, NA, NA) Hermitian data.
    M
        (C, NA, NA) model (same for both polarisations).
    G
        (C, 2, NA) initial apparent gains (0 = flagged and excluded).
    update
        (C, 2, NA) bool: gains that are solved (the others are held).
    W
        (NA, NA) baseline weights (0 excludes a baseline).
    """
    xp = _xp_of(xp)
    Mx = M[:, None]
    for it in range(niter):
        Z = Mx * G.conj()[..., None, :]
        valid = (xp.abs(G) > 0).astype(xp.float32)[..., None, :] * W[None, None]
        num = (R * Z.conj() * valid).sum(-1)
        den = ((xp.abs(Z) ** 2) * valid).sum(-1)
        Gn = xp.where(den > 0, num / xp.maximum(den, 1e-30), 0)
        Gn = xp.where(update, Gn, G)
        G = Gn if it < 2 else 0.5 * (G + Gn)
    return G


def _smooth_delay_phase(G: NDArray, f: NDArray, chw: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Per antenna/pol: amplitude median and phase = phi0 + 2 pi tau (f - fc) (delay from a lag search)."""
    C, P, NA = G.shape
    fc = f.mean()
    df = f[1] - f[0] if C > 1 else 1.0
    Mf = C * 32
    Gs = np.zeros_like(G)
    rms = np.full((P, NA), np.nan)
    tau = np.zeros((P, NA))
    RES = np.full((C, P, NA), np.nan)
    for p in range(P):
        for k in range(NA):
            gk = G[:, p, k]
            if not np.any(gk != 0) or chw.sum() == 0:
                continue
            u = gk / np.maximum(np.abs(gk), 1e-30)
            spec = np.fft.fft(u * chw, Mf)
            j = int(np.argmax(np.abs(spec)))
            tj = j / (Mf * df)
            tj = tj if j < Mf / 2 else tj - 1 / df
            r = u * np.exp(-2j * np.pi * tj * (f - fc))
            ph0 = np.angle((r * chw).sum())
            res = np.angle(r * np.exp(-1j * ph0))
            rms[p, k] = np.sqrt(np.sum(chw * res**2) / chw.sum())
            RES[:, p, k] = res
            amp = np.median(np.abs(gk[chw > 0])) if np.any(chw > 0) else 0.0
            Gs[:, p, k] = amp * np.exp(1j * (ph0 + 2 * np.pi * tj * (f - fc)))
            tau[p, k] = tj
    return Gs, rms, tau, RES


def solve_gains(
    vis: Visibilities,
    enu: ArrayLike,
    directions: ArrayLike,
    gains0: ArrayLike,
    fixed: ArrayLike,
    *,
    fluxes: Optional[ArrayLike] = None,
    bmin: float = 100.0,
    bfit: float = 40.0,
    niter: int = 30,
    rms_max: float = 0.8,
    coh_min: float = 0.3,
    xp: Any = None,
) -> tuple[NDArray[np.complex64], dict[str, Any]]:
    """Solve antenna gains against a point-source sky model, holding the ``fixed`` antennas.

    Parameters
    ----------
    vis
        Visibilities of a stretch of data (e.g. several seconds), all baselines.
    enu
        (NA, 3) antenna positions.
    directions
        (S, 3) ENU directions of compact sources at the time of ``vis`` (user-supplied sky model, e.g.
        from :func:`~lwagt.timemachine.beamform.geometry.radec_to_enu`).
    gains0
        (C, 2 NA) multiplicative gains: the values used for ``fixed`` antennas and the start for the others
        (0 = unknown).
    fixed
        (NA,) bool: antennas whose gains are held (e.g. a calibrated core).
    fluxes
        Optional (C, S) or (S,) apparent fluxes; default: fitted on baselines between fixed antennas
        longer than ``bfit`` metres.
    bmin
        Only baselines longer than this (m) enter the solution.
    niter
        StEFCal iterations.
    rms_max, coh_min
        Flag antennas whose phase residual rms (rad) after delay smoothing exceeds ``rms_max`` or whose
        coherence with the model is below ``coh_min`` times the median of the fixed antennas.
    xp
        ``numpy`` (default) or ``cupy``.

    Returns
    -------
    (gains, diagnostics)
        (C, 2 NA) multiplicative gains (0 = flagged) and a dict (``fluxes``, ``rms``, ``tau``, ``coherence``,
        ``good``, ``chan_ok``).
    """
    xp = _xp_of(xp)
    r = np.asarray(enu, np.float64)
    NA = len(r)
    f = vis.freqs_hz
    C = len(f)
    fixed_ = np.asarray(fixed, bool)
    iu, ju = vis.bl_i, vis.bl_j
    R = xp.zeros((C, 2, NA, NA), xp.complex64)
    Vt = xp.asarray(vis.vis)
    R[:, :, xp.asarray(iu), xp.asarray(ju)] = Vt
    R[:, :, xp.asarray(ju), xp.asarray(iu)] = Vt.conj()
    cross = iu != ju
    cp_ = np.median(np.abs(vis.vis[:, 0, cross]), axis=1)
    med = np.median(cp_)
    chan_ok = np.abs(cp_ - med) < 5 * 1.4826 * np.median(np.abs(cp_ - med)) + 1e-30
    auto = vis.auto.mean(0).reshape(NA, 2)
    amed = np.median(auto[fixed_]) if fixed_.any() else np.median(auto)
    alive = (auto > 0.3 * amed) & (auto < 3 * amed)  # (NA, 2)
    g0 = np.asarray(gains0, np.complex64).reshape(C, NA, 2).transpose(0, 2, 1)  # (C, 2, NA)
    ok0 = (np.abs(g0) > 0) & alive.T[None]
    G0 = np.where(ok0, 1.0 / np.where(ok0, g0, 1), 0).astype(np.complex64)
    bl = np.linalg.norm(r[:, None, :2] - r[None, :, :2], axis=-1)
    E = point_source_model(f, r, directions, xp)
    if fluxes is None:
        Gfix = np.where(fixed_[None, None], G0, 0)
        flux = fit_apparent_fluxes(R, xp.asarray(Gfix), E, xp.asarray(bl > bfit), xp=xp)
    else:
        flux = np.broadcast_to(np.asarray(fluxes, np.float64), (C, E.shape[-1])).copy()
    fl = xp.asarray(np.clip(flux, 0, None).astype(np.complex64))
    M = xp.einsum("cps,cqs,cs->cpq", E, E.conj(), fl)
    upd = np.broadcast_to(alive.T[None] & ~fixed_[None, None], (C, 2, NA))
    Ginit = np.where(ok0, G0, np.where(upd, 1.0, 0.0)).astype(np.complex64)
    W = xp.asarray(((bl > bmin) & ~np.eye(NA, dtype=bool)).astype(np.float32))
    G = stefcal(R, M, xp.asarray(Ginit), xp.asarray(upd), W, niter, xp)
    Z = M[:, None] * G.conj()[..., None, :]
    valid = (xp.abs(G) > 0).astype(xp.float32)[..., None, :] * W[None, None]
    Rm = G[..., :, None] * Z
    coh = (R * Rm.conj() * valid).sum(-1).real / xp.sqrt(
        xp.maximum(((xp.abs(R) ** 2) * valid).sum(-1) * ((xp.abs(Rm) ** 2) * valid).sum(-1), 1e-30)
    )
    coh = coh.mean(0)
    Gc = G.get() if xp is not np else G
    coh = coh.get() if xp is not np else coh
    # remove the per-channel / pol phase degeneracy: reference to the fixed antennas' initial gains
    if fixed_.any():
        ref = (Gc * G0.conj() * (ok0 & fixed_[None, None])).sum(-1, keepdims=True)
        Gc = Gc * (ref.conj() / np.maximum(np.abs(ref), 1e-30))
    chw = chan_ok.astype(np.float64)
    Gs, rms, tau, RES = _smooth_delay_phase(Gc, f, chw)
    for _ in range(3):  # drop channels with large residuals on the fixed antennas and refit
        sel = fixed_ if fixed_.any() else np.ones(NA, bool)
        cres = np.nanmedian(np.abs(RES[:, :, sel]).reshape(C, -1), axis=1)
        good_c = chw > 0
        if not good_c.any():
            break
        bad = cres > max(0.5, 2.5 * np.nanmedian(cres[good_c]))
        if not (bad & good_c).any():
            break
        chw = chw * ~bad
        Gs, rms, tau, RES = _smooth_delay_phase(Gc, f, chw)
    good = (np.abs(Gs).sum(0) > 0) & (rms < rms_max) & alive.T
    sel = fixed_ & good.all(0)
    cref = np.nanmedian(coh[:, sel]) if sel.any() else np.nanmedian(coh[good])
    good &= coh > coh_min * cref
    gout = np.where(good[None], 1.0 / np.where(good[None], Gs, 1), 0).astype(np.complex64)
    gout[chw == 0] = 0
    gout = np.where(fixed_[None, None] & ok0, np.where(ok0, 1.0 / np.where(ok0, G0, 1), 0), gout)
    diag = dict(fluxes=flux, rms=rms, tau=tau, coherence=coh, good=good, chan_ok=chw > 0)
    return gout.transpose(0, 2, 1).reshape(C, 2 * NA).astype(np.complex64), diag
