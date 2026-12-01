"""Synthetic dynamic spectra with dispersed, scattered pulses (tests, examples, injections).

Pulse model per channel (centre frequency ``f``, width ``df``): an intrinsic boxcar of width ``W``
convolved with the intra-channel dispersion smear (boxcar of the delay difference across the
channel) and a one-sided exponential scattering tail ``tau(f) = tau_ref (f / f_ref)^-4``, arriving at
``t0 + dm_delay(DM, f, f_top)``; integrated exactly over each sample (numerically, oversampled).

For unit-variance white noise and a boxcar pulse of amplitude ``A`` per channel and sample, the ideal
(matched boxcar, no smearing) S/N is ``A sqrt(nchan W / tsamp)``; :func:`amplitude_for_snr` inverts it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constants import K_DM

__all__ = ["Pulse", "amplitude_for_snr", "band", "inject_pulse", "make_noise"]


def band(nchan: int, f_lo: float, f_hi: float) -> NDArray[np.float64]:
    """Channel centre frequencies (MHz) of ``nchan`` equal channels in [f_lo, f_hi], descending."""
    df = (f_hi - f_lo) / nchan
    return (f_lo + (np.arange(nchan) + 0.5) * df)[::-1].copy()


def make_noise(
    nchan: int,
    nt: int,
    kind: str = "gauss",
    dof: int = 2,
    seed: Optional[int] = 0,
    dtype: type = np.float32,
    mean: float = 0.0,
    gain: Optional[ArrayLike] = None,
) -> NDArray:
    """Noise dynamic spectrum.

    Parameters
    ----------
    kind
        ``"gauss"`` (N(mean, 1)) or ``"chi2"`` (power: chi^2 with ``dof`` degrees of freedom, scaled to
        mean ``dof`` and std ``sqrt(2 dof)``, like detected voltages).
    dof
        Degrees of freedom of the chi^2 noise (2 = one complex sample).
    gain
        Optional per-channel multiplicative bandpass.
    """
    rng = np.random.default_rng(seed)
    if kind == "gauss":
        x = rng.standard_normal((nchan, nt), dtype=np.float32) + mean
    elif kind == "chi2":
        x = rng.chisquare(dof, (nchan, nt)).astype(np.float32) + mean
    else:
        raise ValueError("kind must be 'gauss' or 'chi2'")
    if gain is not None:
        x *= np.asarray(gain, np.float32)[:, None]
    return x.astype(dtype, copy=False)


def amplitude_for_snr(snr: float, nchan: int, width_s: float, tsamp: float, sigma: float = 1.0) -> float:
    """Per-channel, per-sample boxcar amplitude giving an ideal matched-boxcar S/N ``snr``."""
    return snr * sigma / math.sqrt(nchan * max(width_s / tsamp, 1e-12))


@dataclass
class Pulse:
    """A dispersed pulse.

    Attributes
    ----------
    t0
        Arrival time (s) at the highest frequency of the band (start of the boxcar).
    dm
        Dispersion measure (pc cm^-3).
    width
        Intrinsic boxcar width (s).
    amp
        Amplitude per channel and sample (noise sigma units) of the unsmeared boxcar.
    tau_ref
        Scattering time (s) at ``f_ref`` (0 = none).
    f_ref
        Reference frequency (MHz) of ``tau_ref`` and ``spectral_index``.
    spectral_index
        Amplitude scales as ``(f / f_ref)^spectral_index``.
    """

    t0: float
    dm: float
    width: float
    amp: float
    tau_ref: float = 0.0
    f_ref: float = 70.0
    spectral_index: float = 0.0


def _channel_profile(
    t_edges: NDArray, start: float, width: float, smear: float, tau: float, oversample: int
) -> NDArray[np.float64]:
    """Fraction of a unit-area profile (boxcar * smear boxcar * exp tail) in each sample."""
    dt = (t_edges[1] - t_edges[0]) / oversample
    span = width + smear + 8 * tau + 2 * dt
    n = max(2, int(math.ceil(span / dt)) + 2)
    t = start + (np.arange(n) + 0.5) * dt
    prof = np.ones(1)
    w = np.ones(max(1, int(round(width / dt))))
    prof = np.convolve(prof, w)
    if smear > dt:
        prof = np.convolve(prof, np.ones(int(round(smear / dt))))
    if tau > 0:
        k = np.exp(-np.arange(int(math.ceil(8 * tau / dt)) + 1) * dt / tau)
        prof = np.convolve(prof, k)
    prof = prof[:n] if len(prof) >= n else np.pad(prof, (0, n - len(prof)))
    prof /= prof.sum()
    idx = np.floor((t - t_edges[0]) / (t_edges[1] - t_edges[0])).astype(np.int64)
    ok = (idx >= 0) & (idx < len(t_edges) - 1)
    out = np.zeros(len(t_edges) - 1)
    np.add.at(out, idx[ok], prof[ok])
    return out


def inject_pulse(
    data: NDArray,
    freqs_mhz: ArrayLike,
    tsamp: float,
    pulse: Pulse,
    chan_bw_mhz: Optional[float] = None,
    oversample: int = 8,
) -> NDArray:
    """Add a dispersed pulse to ``data`` (nchan, nt) in place and return it.

    The pulse is added only where it falls inside the data; the amplitude refers to the unsmeared
    boxcar (smearing and scattering conserve the fluence per channel).
    """
    f = np.asarray(freqs_mhz, np.float64)
    nchan, nt = data.shape
    if chan_bw_mhz is None:
        chan_bw_mhz = float(np.median(np.abs(np.diff(np.sort(f))))) if nchan > 1 else 0.0
    f_top = f.max()
    fluence = pulse.amp * pulse.width / tsamp  # per channel, in sample units
    for c in range(nchan):
        delay = K_DM * pulse.dm * (f[c] ** -2 - f_top**-2)
        smear = abs(K_DM * pulse.dm * ((f[c] - chan_bw_mhz / 2) ** -2 - (f[c] + chan_bw_mhz / 2) ** -2))
        tau = pulse.tau_ref * (f[c] / pulse.f_ref) ** -4 if pulse.tau_ref > 0 else 0.0
        start = pulse.t0 + delay - smear / 2
        span = pulse.width + smear + 8 * tau
        i0 = max(0, int(math.floor(start / tsamp)) - 1)
        i1 = min(nt, int(math.ceil((start + span) / tsamp)) + 2)
        if i1 <= i0:
            continue
        edges = (np.arange(i0, i1 + 1)) * tsamp
        prof = _channel_profile(edges, start, pulse.width, smear, tau, oversample)
        sc = (f[c] / pulse.f_ref) ** pulse.spectral_index
        data[c, i0:i1] += (fluence * sc * prof).astype(data.dtype)
    return data
