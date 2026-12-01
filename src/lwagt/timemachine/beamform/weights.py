"""Beamforming weights at the coarse-channel centres, and their int8 / int4 tensor-core layouts.

Weights are ``W[c, p, b, s] = g[c, s, p] exp(i sign 2 pi f_c tau[b, s])``: per coarse channel ``c``
(centre frequency ``f_c``), polarisation ``p``, beam ``b`` and stand ``s``, with the geometric delays
``tau`` of :func:`~lwagt.timemachine.beamform.geometry.geometric_delays` and optional complex
calibration gains ``g`` supplied by the user. A beam voltage is ``V_b = sum_s W[c, p, b, s] x_s``.

Evaluating the weights at the coarse-channel centre (instead of per fine channel) is what allows
beamforming *before* up-channelisation, with 32x fewer weights; the phase error across a 24 kHz
coarse channel is negligible for the array sizes of interest.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["beam_weights", "dequantize", "quantize_i8", "quantize_s4"]


def beam_weights(
    freqs_hz: ArrayLike,
    delays_s: ArrayLike,
    gains: Optional[ArrayLike] = None,
    sign: float = 1.0,
) -> NDArray[np.complex64]:
    """Complex weights (nchan, 2, nbeam, nstand).

    Parameters
    ----------
    freqs_hz
        Coarse-channel centre frequencies (nchan,).
    delays_s
        Geometric delays (nbeam, nstand) in seconds.
    gains
        Calibration gains: (nchan, nstand, 2) or (nchan, 2 * nstand) with input index ``2 s + p``; 0 flags
        an input. Default: all ones.
    sign
        Sign of the geometric phase (+1 for the OVRO-LWA F-engine convention validated on pulsars).
    """
    f = np.asarray(freqs_hz, np.float64)
    tau = np.atleast_2d(np.asarray(delays_s, np.float64))
    nchan, (_nbeam, nstand) = len(f), tau.shape
    ph = np.remainder(sign * 2 * np.pi * f[:, None, None] * tau[None], 2 * np.pi)  # (C, B, S)
    geo = np.exp(1j * ph).astype(np.complex64)
    if gains is None:
        g = np.ones((nchan, nstand, 2), np.complex64)
    else:
        g = np.asarray(gains, np.complex64).reshape(nchan, nstand, 2)
    return (geo[:, None, :, :] * np.transpose(g, (0, 2, 1))[:, :, None, :]).astype(np.complex64)


def quantize_i8(W: ArrayLike, qmax: int = 127) -> tuple[NDArray[np.int8], float]:
    """int8 GEMM layout (nchan, 2, 2 nbeam, 2 nstand) and the scale ``Q`` (weights x Q are integers).

    Row ``2b`` gives Re(beam b) and row ``2b+1`` Im(beam b) for columns ``(Re x_s, Im x_s)``.
    """
    W = np.asarray(W, np.complex64)
    nchan, npol, nbeam, nstand = W.shape
    Q = qmax / max(float(np.max(np.abs(W))), 1e-30)
    wr = np.clip(np.rint(W.real * Q), -qmax, qmax).astype(np.int8)
    wi = np.clip(np.rint(W.imag * Q), -qmax, qmax).astype(np.int8)
    out = np.empty((nchan, npol, nbeam, 2, nstand, 2), np.int8)
    out[:, :, :, 0, :, 0] = wr
    out[:, :, :, 0, :, 1] = -wi
    out[:, :, :, 1, :, 0] = wi
    out[:, :, :, 1, :, 1] = wr
    return out.reshape(nchan, npol, 2 * nbeam, 2 * nstand), Q


def quantize_s4(W: ArrayLike, qmax: int = 7) -> tuple[NDArray[np.uint8], float]:
    """int4 GEMM layout (nchan, 2, 2 nbeam, nstand) bytes and the scale ``Q``.

    Each byte holds two 4-bit weights matching the data byte of a stand (low nibble <-> Im x, high
    nibble <-> Re x): row ``2b`` = ``(Re w, -Im w)``, row ``2b+1`` = ``(Im w, Re w)``.
    """
    W = np.asarray(W, np.complex64)
    nchan, npol, nbeam, nstand = W.shape
    Q = qmax / max(float(np.max(np.abs(W))), 1e-30)
    wr = np.clip(np.rint(W.real * Q), -qmax, qmax).astype(np.int32)
    wi = np.clip(np.rint(W.imag * Q), -qmax, qmax).astype(np.int32)
    out = np.empty((nchan, npol, nbeam, 2, nstand), np.uint8)
    out[:, :, :, 0] = ((wr & 15) << 4) | ((-wi) & 15)
    out[:, :, :, 1] = ((wi & 15) << 4) | (wr & 15)
    return out.reshape(nchan, npol, 2 * nbeam, nstand), Q


def dequantize(W: ArrayLike, qmax: int) -> NDArray[np.complex64]:
    """The complex weights actually applied after quantisation to ``qmax`` levels (``127`` int8, ``7`` int4)."""
    W = np.asarray(W, np.complex64)
    Q = qmax / max(float(np.max(np.abs(W))), 1e-30)
    wr = np.clip(np.rint(W.real * Q), -qmax, qmax)
    wi = np.clip(np.rint(W.imag * Q), -qmax, qmax)
    return ((wr + 1j * wi) / Q).astype(np.complex64)
