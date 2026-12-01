"""Boxcar S/N of a single time series with noise measured separately for every width.

For white noise the boxcar sum of ``w`` samples has std ``sigma_1 sqrt(w)``, and many pipelines
normalise all widths with the 1-sample noise ``sigma_1``. Real dedispersed series contain red
noise (residual baseline drifts, scintillating sources, RFI residuals), so wide boxcars then have
far larger fluctuations than ``sigma_1 sqrt(w)`` and their S/N is overestimated: false alarms pile
up at the widest widths. Measuring the noise of each boxcar series itself (robustly) fixes this:

.. math:: \\mathrm{S/N}_w(t) = \\frac{B_w(t) - \\mathrm{med}(B_w)}{1.4826\\,\\mathrm{MAD}(B_w)},
          \\quad B_w(t) = \\sum_{i=t-\\lfloor (w-1)/2\\rfloor}^{t+\\lfloor w/2\\rfloor} x_i

The GPU engine does the same per chunk and DM trial (with a clipped-std estimator instead of the MAD).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["boxcar_snr", "boxcar_sums", "running_median_detrend", "white_noise_snr"]


def boxcar_sums(x: ArrayLike, w: int) -> NDArray[np.float64]:
    """Centred boxcar sums of width ``w`` (window ``[t - (w-1)//2, t + w//2]``, zero outside)."""
    x = np.asarray(x, np.float64)
    n = len(x)
    c = np.concatenate([[0.0], np.cumsum(x)])
    t = np.arange(n)
    a = np.clip(t - (w - 1) // 2, 0, n)
    b = np.clip(t + w // 2 + 1, 0, n)
    return c[b] - c[a]


def running_median_detrend(x: ArrayLike, window: int, decim: int = 16) -> NDArray[np.float64]:
    """Subtract a running median of ``window`` samples (computed on ``decim``-sample block medians).

    Parameters
    ----------
    x
        Time series.
    window
        Running-median window (samples); use >> the widest pulse (e.g. >= 20x the largest boxcar).
    decim
        Block length of the decimated median (speed); the baseline is interpolated back linearly.
    """
    from scipy.ndimage import median_filter

    x = np.asarray(x, np.float64)
    n = len(x)
    nb = max(1, n // decim)
    xd = np.median(x[: nb * decim].reshape(nb, decim), 1) if n >= decim else np.array([np.median(x)])
    size = max(3, (window // decim) | 1)
    b = median_filter(xd, size=size, mode="nearest")
    base = np.interp(np.arange(n), (np.arange(len(b)) + 0.5) * decim - 0.5, b)
    return x - base


def boxcar_snr(
    x: ArrayLike,
    widths: Sequence[int],
    valid: Optional[ArrayLike] = None,
    min_fill: float = 0.8,
) -> dict[int, NDArray[np.float64]]:
    """Per-width robust S/N of boxcar sums of a (detrended) series.

    Parameters
    ----------
    x
        Time series (already detrended).
    widths
        Boxcar widths (samples).
    valid
        Optional boolean mask of usable samples (flagged samples are set to 0 and boxcars with less than
        ``min_fill`` valid samples get NaN).
    min_fill
        Minimum fraction of valid samples in a boxcar.

    Returns
    -------
    dict
        ``{width: S/N series}`` with the noise of each width measured from its own boxcar series
        (median / 1.4826 MAD).
    """
    x = np.asarray(x, np.float64)
    v = np.ones(len(x), bool) if valid is None else np.asarray(valid, bool)
    y = np.where(v, x, 0.0)
    out: dict[int, NDArray[np.float64]] = {}
    for w in widths:
        s = boxcar_sums(y, int(w))
        cnt = boxcar_sums(v.astype(np.float64), int(w))
        ok = cnt >= min_fill * w
        sb = s[ok]
        med = np.median(sb) if sb.size else 0.0
        sig = 1.4826 * np.median(np.abs(sb - med)) if sb.size else np.inf
        snr = (s - med) / (sig if sig > 0 else np.inf)
        snr[~ok] = np.nan
        out[int(w)] = snr
    return out


def white_noise_snr(x: ArrayLike, widths: Sequence[int]) -> dict[int, NDArray[np.float64]]:
    """S/N with the white-noise assumption ``sigma_w = sigma_1 sqrt(w)`` (for comparison only)."""
    x = np.asarray(x, np.float64)
    med = np.median(x)
    s1 = 1.4826 * np.median(np.abs(x - med))
    return {int(w): (boxcar_sums(x - med, int(w))) / (s1 * np.sqrt(w)) for w in widths}
