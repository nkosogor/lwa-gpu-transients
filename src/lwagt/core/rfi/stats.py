"""Statistics used by the RFI chain (NumPy; the array functions also accept CuPy arrays)."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["clip_threshold", "dilate", "iqrm", "robust_z", "sk_sigma", "sumthreshold", "xp_of"]


def xp_of(a: Any) -> Any:
    """Array module (numpy or cupy) of ``a``."""
    mod = type(a).__module__
    if mod.startswith("cupy"):
        import cupy

        return cupy
    return np


def robust_z(x: ArrayLike, good: Optional[ArrayLike] = None) -> NDArray[np.float64]:
    """Robust z-score (median / 1.4826 MAD) of a vector, statistics from the ``good`` entries."""
    x = np.asarray(x, np.float64)
    xs = x[np.asarray(good, bool)] if good is not None else x
    xs = xs[np.isfinite(xs)]
    if xs.size < 3:
        return np.zeros_like(x)
    med = np.median(xs)
    mad = 1.4826 * np.median(np.abs(xs - med))
    return (x - med) / (mad if mad > 0 else 1e-30)


def iqrm(x: ArrayLike, radius: float, thr: float = 3.0, good: Optional[ArrayLike] = None) -> NDArray[np.bool_]:
    """IQRM outlier flags (Morello et al. 2022, majority-vote formulation).

    Entry ``i`` is compared with its neighbours at lags +-1, +-2, +-3, +-4, +-6, ... (geometric x1.5 up to
    ``radius``). A lagged difference ``x_i - x_{i-l}`` that is a high outlier with respect to the IQR
    spread of all differences at that lag is a vote against ``i``; ``i`` is flagged when it receives more
    than half of the votes it could receive (robust when a neighbour is an outlier itself).

    Parameters
    ----------
    x
        Per-channel statistic (e.g. log std), ordered by frequency.
    radius
        Largest lag (channels).
    thr
        Outlier threshold in IQR sigma.
    good
        Channels allowed to cast / receive votes (others are replaced by the median).
    """
    xv = np.asarray(x, np.float64).copy()
    n = len(xv)
    gd = None if good is None else np.asarray(good, bool)
    if gd is not None:
        xv[~gd] = np.median(xv[gd]) if gd.any() else 0.0
    lags, l = [], 1
    while l <= max(1, int(radius)):
        lags += [l, -l]
        l = max(int(1.5 * l), l + 1)
    votes = np.zeros(n)
    possible = np.zeros(n)
    for l in lags:
        s = np.roll(xv, l)
        if l > 0:
            s[:l] = np.nan
        else:
            s[l:] = np.nan
        d = xv - s
        ok = np.isfinite(d)
        if ok.sum() < 4:
            continue
        q1, med, q3 = np.percentile(d[ok], [25, 50, 75])
        sig = (q3 - q1) / 1.349
        if sig <= 0:
            continue
        votes += ok & (d - med > thr * sig)
        possible += ok
    m = votes > 0.5 * np.maximum(possible, 1)
    if gd is not None:
        m &= gd
    return m


def sk_sigma(M: ArrayLike, d: float = 1.0) -> NDArray[np.float64]:
    """Theoretical std of the generalised spectral kurtosis estimator (Nita & Gary 2010), N = 1.

    ``M`` accumulations of a Gamma(d)-distributed power: ``2 d (d+1) M^2 / ((M-1)(M d+2)(M d+3))``.
    """
    Ma = np.asarray(M, np.float64)
    a = Ma * d
    return np.sqrt(2 * d * (d + 1) * Ma**2 / (np.maximum(Ma - 1, 1) * (a + 2) * (a + 3)))


def clip_threshold(kind: str, p: float, d: float = 1.0) -> tuple[float, float]:
    """Per-sample clip levels (in std units around the mean) for a false-clip probability ``p``.

    ``kind``: ``"power"`` ~ Gamma(d), ``"amplitude"`` ~ chi_{2d}, else Gaussian (two-sided).
    Returns (upper, lower); the lower level is -inf for one-sided (skewed) models.
    """
    from scipy import stats as ss

    if p <= 0:
        return math.inf, -math.inf
    if kind == "power":
        dist = ss.gamma(d)
    elif kind == "amplitude":
        dist = ss.chi(2 * d)
    else:
        k = float(ss.norm.isf(p / 2))
        return k, -k
    mu, sd = float(dist.mean()), float(dist.std())
    return float((dist.isf(p) - mu) / sd), -math.inf


def dilate(m: Any, k: int, axes: tuple[int, ...] = (0, 1)) -> Any:
    """Binary dilation of a 2-D mask by ``k`` cells along each of ``axes`` (wrap-around at edges)."""
    if k <= 0:
        return m
    xp = xp_of(m)
    out = m.copy()
    for ax in axes:
        for s in range(1, k + 1):
            out |= xp.roll(m, s, axis=ax)
            out |= xp.roll(m, -s, axis=ax)
    return out


def sumthreshold(
    Z: Any, mask: Any, chi1: float = 7.0, rho: float = 1.5, mmax: int = 64, axes: tuple[int, ...] = (1, 0)
) -> Any:
    """SumThreshold flagging (Offringa et al. 2010) of a z-score grid.

    For window sizes ``M = 1, 2, 4, ..., mmax`` and both directions, a window whose sum over the
    not-yet-flagged cells exceeds ``chi_M`` times their number, ``chi_M = chi1 / rho^log2(M)``, is flagged
    completely. Flags accumulate between passes (as in AOFlagger).

    Parameters
    ----------
    Z
        2-D z-score grid (NumPy or CuPy).
    mask
        Initial mask (True = flagged / empty), same shape.

    Returns
    -------
    array
        Updated mask (new array).
    """
    xp = xp_of(Z)
    mask = mask.copy()
    M = 1
    while mmax >= M:
        chi = np.float32(chi1 / rho ** math.log2(M))
        for ax in axes:
            A = Z if ax == 1 else Z.T
            mk = mask if ax == 1 else mask.T
            n = A.shape[1]
            if n < M:
                continue
            v = xp.where(mk, xp.float32(0), A).astype(xp.float32)
            c = (~mk).astype(xp.float32)
            cs = xp.zeros((A.shape[0], n + 1), xp.float32)
            cs[:, 1:] = xp.cumsum(v, axis=1)
            cc = xp.zeros((A.shape[0], n + 1), xp.float32)
            cc[:, 1:] = xp.cumsum(c, axis=1)
            S = cs[:, M:] - cs[:, :-M]
            C = cc[:, M:] - cc[:, :-M]
            hit = ((xp.abs(S) > chi * C) & (C > 0.5)).astype(xp.int32)  # window starts
            hc = xp.zeros((A.shape[0], n - M + 2), xp.int32)
            hc[:, 1:] = xp.cumsum(hit, axis=1)
            j = xp.arange(n)
            lo = xp.clip(j - M + 1, 0, n - M + 1)
            hi = xp.clip(j + 1, 0, n - M + 1)
            new = (hc[:, hi] - hc[:, lo]) > 0
            if ax == 1:
                mask |= new
            else:
                mask |= new.T
        M *= 2
    return mask
