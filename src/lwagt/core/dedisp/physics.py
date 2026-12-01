"""Dispersion delay and smearing formulas."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..constants import K_DM, SMEAR_DDPLAN

__all__ = ["band_delay_per_dm", "delay_samples_per_dm", "dm_delay", "intra_channel_smearing"]


def dm_delay(dm: ArrayLike, f_mhz: ArrayLike, f_ref_mhz: float) -> NDArray[np.float64]:
    """Dispersion delay (s) at ``f_mhz`` relative to ``f_ref_mhz``.

    .. math:: \\Delta t = K_{DM}\\,\\mathrm{DM}\\,(f^{-2} - f_{ref}^{-2}),\\quad K_{DM} = 4148.808\\ \\mathrm{s\\,MHz^2\\,pc^{-1}\\,cm^3}

    Positive for ``f < f_ref``. Broadcasts over ``dm`` and ``f_mhz``.
    """
    dm_a = np.asarray(dm, np.float64)
    f = np.asarray(f_mhz, np.float64)
    return np.asarray(K_DM * dm_a * (f**-2 - float(f_ref_mhz) ** -2))


def band_delay_per_dm(freqs_mhz: ArrayLike) -> float:
    """Dispersion sweep across the band per unit DM (s): ``K_DM (f_min^-2 - f_max^-2)``."""
    f = np.asarray(freqs_mhz, np.float64)
    return float(K_DM * (f.min() ** -2 - f.max() ** -2))


def delay_samples_per_dm(freqs_mhz: ArrayLike, tres: float) -> NDArray[np.float64]:
    """Delay of every channel relative to the highest frequency, in samples of ``tres`` per DM unit.

    For channels sorted by descending frequency the result is ascending and starts at 0.
    """
    f = np.asarray(freqs_mhz, np.float64)
    return np.asarray(K_DM * (f**-2 - f.max() ** -2) / tres)


def intra_channel_smearing(dm: float, chan_bw_mhz: float, f_mhz: float) -> float:
    """Dispersion smearing (s) inside one channel of width ``chan_bw_mhz`` at ``f_mhz``.

    Uses the DDplan convention ``8.3 us * DM * df_MHz * f_GHz^-3`` (first-order Taylor expansion of
    the delay across the channel).
    """
    return SMEAR_DDPLAN * dm * chan_bw_mhz / (f_mhz / 1e3) ** 3


def effective_width(*terms: float) -> float:
    """Quadrature sum of time-scale terms (s): ``sqrt(sum t_i^2)``."""
    return math.sqrt(sum(t * t for t in terms))
