"""Per-channel running-median high-pass filter.

Bright, variable sky sources in the beam or its sidelobes (a scintillating nebula, the Sun) and gain
drifts put slow, channel-dependent structure into the dynamic spectrum. The RFI chain then flags a
large fraction of the data (mostly SumThreshold; 33-52 % on Crab voltage-beam data) and the
dedispersed series gain red noise. Subtracting a long per-channel running median (e.g. 11 s, i.e.
>> the widest pulse searched) *before* RFI cleaning removes that structure while keeping pulses:
the flagged fraction on the same data dropped to 18-25 %.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .stats import xp_of

__all__ = ["highpass"]


def _median_filter(xp: Any) -> Any:
    if xp is np:
        from scipy.ndimage import median_filter
    else:
        from cupyx.scipy.ndimage import median_filter
    return median_filter


def highpass(X: Any, window: int, sub: int = 64, chan_block: int = 512) -> Any:
    """In place, per channel: ``x <- x - running_median_t(x) + median_t(x)``.

    The running median over ``window`` samples is computed on ``sub``-sample block medians (approximate
    and fast) and interpolated linearly between block centres. Zeros (missing / flagged samples) are
    ignored and stay 0.

    Parameters
    ----------
    X
        (nchan, nt) NumPy or CuPy array (float16 / float32), modified in place.
    window
        Running-median window (samples), e.g. ``round(11 s / tsamp)``.
    sub
        Block length of the block medians.
    chan_block
        Channels processed at once (bounds the temporary memory).

    Returns
    -------
    array
        ``X`` (for chaining).
    """
    for c0 in range(0, X.shape[0], chan_block):
        _highpass_block(X[c0 : c0 + chan_block], window, sub)
    return X


def _highpass_block(X: Any, window: int, sub: int) -> None:
    xp = xp_of(X)
    nchan, nt = X.shape
    nb = nt // sub
    if nb < 4:
        return
    Xf = X[:, : nb * sub].astype(xp.float32).reshape(nchan, nb, sub)
    Xf = xp.where(Xf == 0, xp.nan, Xf)
    with np.errstate(all="ignore"):
        bm = xp.nanmedian(Xf, axis=2)  # (nchan, nb)
    del Xf
    allnan = xp.all(xp.isnan(bm), axis=1, keepdims=True)
    gm = xp.nanmedian(xp.where(allnan, 0.0, bm), axis=1, keepdims=True)
    bm = xp.where(xp.isnan(bm), gm, bm)
    k = max(3, (window // sub) | 1)
    base = _median_filter(xp)(bm, size=(1, k), mode="nearest")
    cen = (xp.arange(nb, dtype=xp.float32) + 0.5) * sub
    step = 1 << 15
    for t0 in range(0, nt, step):
        t1 = min(nt, t0 + step)
        t = xp.arange(t0, t1, dtype=xp.float32)
        pos = xp.clip((t - cen[0]) / sub, 0, nb - 1)
        i0 = xp.minimum(xp.floor(pos).astype(xp.int64), nb - 1)
        i1 = xp.minimum(i0 + 1, nb - 1)
        w = (pos - i0).astype(xp.float32)
        b = base[:, i0] * (1 - w) + base[:, i1] * w
        x = X[:, t0:t1].astype(xp.float32)
        y = x - b + gm
        X[:, t0:t1] = xp.where(x == 0, 0, y).astype(X.dtype)
