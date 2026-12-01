"""Synthetic voltage beams with a dispersed, scattered pulse (tests and examples).

Noise-like pulsar emission is modelled in the channelised domain: for each block of ``nfft`` samples
the spectrum of each polarisation is complex Gaussian with variance ``1 + A p_k(j)`` in channel ``k``
and spectrum ``j``, where ``p`` is the dispersed, scattered profile of :func:`lwagt.core.synth.inject_pulse`.
An inverse FFT gives the voltages, which are scaled and rounded to 4+4-bit integers (DRX samples).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from ..core.synth import Pulse, inject_pulse
from .channelize.drx import channel_freqs

__all__ = ["synth_drx_streams"]


def synth_drx_streams(
    nfft: int,
    nspec: int,
    srate_hz: float,
    fctr_hz: dict[int, float],
    pulse: Optional[Pulse] = None,
    rms: float = 2.0,
    seed: int = 0,
) -> dict[int, NDArray[np.complex64]]:
    """Integer complex voltages of the four DRX streams with an optional pulse.

    Parameters
    ----------
    nfft
        Block length used to shape the pulse (the channelisation it is designed for).
    nspec
        Number of blocks; every stream has ``nfft * nspec`` samples (make it a multiple of 4096).
    srate_hz
        Complex sample rate.
    fctr_hz
        Centre frequency per tuning ``{1: f1, 2: f2}``.
    pulse
        Pulse (``amp`` is the fractional power increase per channel and spectrum of the unsmeared boxcar,
        times are in s from the first sample); applied to both tunings.
    rms
        Standard deviation of the real and imaginary parts before rounding (4-bit range [-8, 7]).
    """
    rng = np.random.default_rng(seed)
    tbin = nfft / srate_hz
    out: dict[int, NDArray[np.complex64]] = {}
    for tun, fc in sorted(fctr_hz.items()):
        prof = np.zeros((nfft, nspec), np.float64)
        if pulse is not None:
            inject_pulse(prof, channel_freqs(nfft, srate_hz, fc), tbin, pulse)
        var = 1.0 + np.fft.ifftshift(prof, axes=0).T  # (nspec, nfft) in FFT bin order
        for pol in (0, 1):
            spec = (rng.standard_normal((nspec, nfft)) + 1j * rng.standard_normal((nspec, nfft))) * np.sqrt(var / 2)
            v = np.fft.ifft(spec, axis=1).reshape(-1) * np.sqrt(nfft)
            v = v / np.sqrt(np.mean(np.abs(v) ** 2) / 2) * rms
            q = np.clip(np.rint(v.real), -8, 7) + 1j * np.clip(np.rint(v.imag), -8, 7)
            out[2 * (tun - 1) + pol] = q.astype(np.complex64)
    return out
