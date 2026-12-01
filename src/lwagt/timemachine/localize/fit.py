"""Two-dimensional Gaussian fit of an image peak (position and its statistical error)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["fit_gauss2d", "gauss2d"]


def gauss2d(
    xy: tuple[ArrayLike, ArrayLike], amp: float, xc: float, yc: float, sx: float, sy: float, th: float, b: float
) -> NDArray[np.float64]:
    """Elliptical Gaussian ``amp exp(-(x'^2 / sx^2 + y'^2 / sy^2) / 2) + b`` rotated by ``th``."""
    x, y = (np.asarray(v, np.float64) for v in xy)
    ct, st = np.cos(th), np.sin(th)
    xp = (x - xc) * ct + (y - yc) * st
    yp = -(x - xc) * st + (y - yc) * ct
    return amp * np.exp(-0.5 * (xp**2 / sx**2 + yp**2 / sy**2)) + b


def fit_gauss2d(
    img: ArrayLike,
    X: ArrayLike,
    Y: ArrayLike,
    x0: Optional[float] = None,
    y0: Optional[float] = None,
    rad: Optional[float] = None,
) -> dict[str, float]:
    """Fit an elliptical Gaussian plus offset to the peak of ``img`` (or the peak within ``rad`` of ``(x0, y0)``).

    Parameters
    ----------
    img, X, Y
        Image and pixel coordinates (same shape).
    x0, y0, rad
        Search the peak near ``(x0, y0)``; ``rad`` is also the fit radius (default: from the half-maximum area).

    Returns
    -------
    dict
        ``peak``, ``amp``, ``x``, ``y``, ``fwhm_a``, ``fwhm_b``, ``pa`` (rad), ``ex``, ``ey`` (1-sigma errors of
        x, y from the fit covariance) and ``npix``.
    """
    from scipy.optimize import curve_fit

    img = np.asarray(img, np.float64)
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    if x0 is None or y0 is None:
        k = int(np.nanargmax(img))
    else:
        sel = np.hypot(X - x0, Y - y0) < (rad if rad else np.inf)
        k = int(np.nanargmax(np.where(sel, img, -np.inf)))
    xk, yk, pk = X.ravel()[k], Y.ravel()[k], img.ravel()[k]
    if rad is None:
        pix = abs((X[0, 1] - X[0, 0]) * (Y[1, 0] - Y[0, 0]))
        rad = 1.2 * np.sqrt(np.sum(img > 0.5 * pk) * pix / np.pi)
    m = np.hypot(X - xk, Y - yk) < rad
    p0 = [pk, xk, yk, rad / 2, rad / 2, 0.0, 0.0]
    popt, pcov = curve_fit(gauss2d, (X[m], Y[m]), img[m], p0=p0, maxfev=20000)
    amp, xc, yc, sx, sy, th, b = popt
    return dict(
        peak=float(amp + b), amp=float(amp), x=float(xc), y=float(yc), fwhm_a=float(2.3548 * abs(sx)),
        fwhm_b=float(2.3548 * abs(sy)), pa=float(th), ex=float(np.sqrt(abs(pcov[1, 1]))),
        ey=float(np.sqrt(abs(pcov[2, 2]))), npix=int(m.sum()),
    )  # fmt: skip
