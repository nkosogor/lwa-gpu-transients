"""Synthetic TBF voltages: noise plus a dispersed pulse from a point source (tests and examples)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.constants import K_DM
from .beamform.geometry import C_LIGHT

__all__ = ["pack_ci4", "synth_tbf"]


def pack_ci4(z: ArrayLike, rms: Optional[float] = None) -> NDArray[np.uint8]:
    """Round complex values to 4+4-bit integers (optionally rescaled to ``rms`` per component) and pack them."""
    z = np.asarray(z)
    if rms is not None:
        z = z / np.sqrt(np.mean(np.abs(z) ** 2) / 2) * rms
    re = np.clip(np.rint(z.real), -8, 7).astype(np.int64)
    im = np.clip(np.rint(z.imag), -8, 7).astype(np.int64)
    return (((re & 15) << 4) | (im & 15)).astype(np.uint8)


def synth_tbf(
    nsamp: int,
    freqs_hz: ArrayLike,
    enu: ArrayLike,
    direction: ArrayLike,
    *,
    tstep: float,
    t_pulse: float = 0.0,
    dm: float = 0.0,
    width: float = 0.0,
    snr_amp: float = 1.0,
    rms: float = 2.0,
    seed: int = 0,
) -> NDArray[np.uint8]:
    """Packed (nsamp, nchan, nstand, 2) samples of noise plus a pulse from ``direction``.

    The pulse has power ``snr_amp`` (in units of the per-input noise power) for ``width`` seconds, starting
    at ``t_pulse`` (s from sample 0) at the highest channel and dispersed with ``dm``; its voltage at stand
    ``i`` carries the geometric phase ``exp(+2 pi i f r_i . (s - z) / c)`` of the coarse-channel centre ``f``.
    """
    rng = np.random.default_rng(seed)
    f = np.asarray(freqs_hz, np.float64)
    r = np.asarray(enu, np.float64)
    s = np.asarray(direction, np.float64)
    nchan, nst = len(f), len(r)
    ph = np.exp(2j * np.pi * f[:, None] * (r @ (s - [0.0, 0.0, 1.0]))[None, :] / C_LIGHT)  # (C, S)
    t = np.arange(nsamp) * tstep
    out = np.empty((nsamp, nchan, nst, 2), np.uint8)
    fmax = f.max() / 1e6
    for c in range(nchan):
        z = (rng.standard_normal((nsamp, nst, 2)) + 1j * rng.standard_normal((nsamp, nst, 2))) / np.sqrt(2)
        if width > 0 and snr_amp > 0:
            a0 = t_pulse + K_DM * dm * ((f[c] / 1e6) ** -2 - fmax**-2)
            on = (t >= a0) & (t < a0 + width)
            a = (rng.standard_normal((on.sum(), 2)) + 1j * rng.standard_normal((on.sum(), 2))) * np.sqrt(snr_amp / 2)
            z[on] += a[:, None, :] * ph[c][None, :, None]
        out[:, c] = pack_ci4(z * rms)
    return out
