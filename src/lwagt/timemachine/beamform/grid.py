"""All-sky beam grids in direction cosines.

A planar array has a beam of constant shape in direction cosines ``(l, m)`` (``l`` east, ``m``
north), so a uniform hexagonal tiling in ``(l, m)`` covers the sky uniformly. The spacing is a
fraction of the beam FWHM at a reference frequency; FWHM scales as ``1 / f``.

The number of hexagonal rows is computed from the row spacing ``step * sqrt(3) / 2`` (not from
``step``), so the grid reaches the northern and southern edges of the elevation cut.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .geometry import lm_to_enu

__all__ = ["allsky_grid", "beam_fwhm", "hex_grid"]


def hex_grid(step: float, rmax: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Hexagonal grid of points within radius ``rmax`` (same units as ``step``).

    Rows run east-west, ``step * sqrt(3) / 2`` apart, alternate rows shifted by ``step / 2``. Points are
    ordered north to south, then west to east.

    Returns
    -------
    (l, m)
        Coordinates of the grid points.
    """
    if step <= 0:
        raise ValueError("step must be positive")
    n = int(np.ceil(rmax / step)) + 2
    nj = int(np.ceil(rmax / (step * np.sqrt(3) / 2))) + 2  # row count from the row spacing
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-nj, nj + 1), indexing="ij")
    l = (i + 0.5 * (j % 2)) * step
    m = j * step * np.sqrt(3) / 2
    l, m = l.ravel(), m.ravel()
    k = np.hypot(l, m) <= rmax
    l, m = l[k], m[k]
    o = np.lexsort((l, -m))
    return l[o], m[o]


def beam_fwhm(f_mhz: float, fwhm_ref_deg: float = 1.25, f_ref_mhz: float = 55.0) -> float:
    """Beam FWHM (radians, in direction cosine at zenith) at ``f_mhz``, scaled as ``1 / f`` from a reference."""
    return float(np.deg2rad(fwhm_ref_deg * f_ref_mhz / f_mhz))


def allsky_grid(
    f_mhz: float = 75.0,
    el_min_deg: float = 20.0,
    frac: float = 0.9,
    fwhm_ref_deg: float = 1.25,
    f_ref_mhz: float = 55.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Hexagonal all-sky beam grid above an elevation limit.

    Parameters
    ----------
    f_mhz
        Frequency at which the spacing is ``frac`` times the FWHM.
    el_min_deg
        Lowest elevation (the grid radius is ``cos(el_min)`` in direction cosines).
    frac
        Spacing in units of the FWHM.
    fwhm_ref_deg, f_ref_mhz
        FWHM of the array at a reference frequency (instrument property; ~1.25 deg at 55 MHz for a
        ~250 m core).

    Returns
    -------
    (l, m, enu)
        Direction cosines and ENU unit vectors (N, 3) of the beams.
    """
    step = frac * beam_fwhm(f_mhz, fwhm_ref_deg, f_ref_mhz)
    l, m = hex_grid(step, float(np.cos(np.deg2rad(el_min_deg))))
    return l, m, lm_to_enu(l, m)
