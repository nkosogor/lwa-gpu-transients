"""Localise a pulse from ON - OFF visibilities: calibrate, image around a guess, fit the peak."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike

from ..xcorr.correlator import Visibilities
from .calibration import stokes_i
from .fit import fit_gauss2d
from .imaging import Imager, _basis, image_noise, radiometer_variance, tangent_grid

__all__ = ["localize"]


def localize(
    diffs: Sequence[Visibilities],
    gains: Sequence[ArrayLike],
    enu: ArrayLike,
    center: ArrayLike,
    *,
    half_deg: float = 3.0,
    npix: int = 81,
    ant_ok: Optional[ArrayLike] = None,
    bmin: float = 0.0,
    n_off: Optional[Sequence[ArrayLike]] = None,
    xp: Any = np,
) -> dict[str, Any]:
    """Image ``ON - OFF`` visibilities of one or more subbands around ``center`` and fit the peak.

    Parameters
    ----------
    diffs
        ``ON - OFF`` visibilities per subband (:func:`lwagt.timemachine.xcorr.correlate_onoff`); their
        ``nsamp`` is the ON sample count.
    gains
        Multiplicative gains (C, 2 nstand) per subband.
    enu
        (nstand, 3) antenna positions.
    center
        ENU direction of the image centre (e.g. the beam that detected the pulse).
    half_deg, npix
        Half-size (deg) and pixels per side of the tangent-plane image.
    ant_ok
        Optional (nstand, 2) input mask.
    bmin
        Drop baselines shorter than this (m).
    n_off
        OFF sample counts per subband (for the radiometer noise); default: the ON counts.
    xp
        ``numpy`` or ``cupy`` for the imager.

    Returns
    -------
    dict
        ``image``, ``x``, ``y`` (grid, deg), ``fit`` (:func:`~lwagt.timemachine.localize.fit.fit_gauss2d`),
        ``direction`` (fitted ENU vector), ``noise`` (radiometer rms of the image) and ``snr``.
    """
    r = np.asarray(enu, np.float64)
    subs, var = [], []
    for k, (d, g) in enumerate(zip(diffs, gains)):
        I, w = stokes_i(d, g, ant_ok)
        blen = np.linalg.norm((r[d.bl_i] - r[d.bl_j])[:, :2], axis=1)
        w = w * (blen >= bmin)[None, :]
        subs.append((d.freqs_hz, I, w))
        noff = d.nsamp if n_off is None else n_off[k]
        var.append(radiometer_variance(d.auto, g, d.bl_i, d.bl_j, d.nsamp, noff))
    bvec = r[diffs[0].bl_i] - r[diffs[0].bl_j]
    X, Y, sv = tangent_grid(center, half_deg, npix)
    img = Imager(xp).image(subs, sv, bvec).reshape(X.shape)
    fit = fit_gauss2d(img, X, Y)
    s0 = np.asarray(center, np.float64) / np.linalg.norm(center)
    e1, e2 = _basis(s0)
    v = s0 + np.tan(np.deg2rad(fit["x"])) * e1 + np.tan(np.deg2rad(fit["y"])) * e2
    noise = image_noise(subs, var)
    return dict(
        image=img, x=X, y=Y, fit=fit, direction=v / np.linalg.norm(v), noise=noise,
        snr=fit["peak"] / noise if noise > 0 else np.nan,
    )  # fmt: skip
