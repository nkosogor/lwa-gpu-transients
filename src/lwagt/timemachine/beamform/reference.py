"""NumPy reference beamformer (tests, small data): the definition the GPU engines must reproduce.

For coarse channel ``c`` and polarisation ``p``, ``V_b(t) = sum_s W[c, p, b, s] x_s(t) / 8`` (4-bit
samples scaled to [-1, 1)); each run of ``nup`` consecutive samples is Fourier transformed (no
window), ``|.|^2`` is summed over the two polarisations, the bins are fftshifted (fine channel ``j``
of coarse channel ``c`` at ``f_c + (j - nup / 2) chan_bw / nup``) and ``favg`` fine channels and
``tavg`` spectra are averaged. Output: (nbeam, nframe / tavg, nchan * nup / favg) float32.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..tbf.reader import unpack_ci4

__all__ = ["beamform_reference"]


def beamform_reference(
    raw: ArrayLike, W: ArrayLike, nup: int = 32, tavg: int = 1, favg: int = 1
) -> NDArray[np.float32]:
    """Beamform, up-channelise and detect.

    Parameters
    ----------
    raw
        (T, nchan, nstand, 2) uint8 packed samples; ``T`` a multiple of ``nup * tavg``.
    W
        (nchan, 2, nbeam, nstand) complex weights.
    nup, tavg, favg
        FFT length, time and frequency averaging.
    """
    r = np.asarray(raw, np.uint8)
    T, nchan, _nstand, _ = r.shape
    W = np.asarray(W, np.complex128)
    nbeam = W.shape[2]
    if T % (nup * tavg) or nup % favg:
        raise ValueError("T must be a multiple of nup * tavg and nup a multiple of favg")
    x = unpack_ci4(r, scale=1.0 / 8).astype(np.complex128)  # (T, C, S, P)
    nfr = T // nup
    P = np.zeros((nbeam, nfr, nchan, nup))
    for p in range(2):
        V = np.einsum("tcs,cbs->bct", x[..., p], W[:, p])  # (B, C, T)
        F = np.fft.fft(V.reshape(nbeam, nchan, nfr, nup), axis=-1)
        P += np.transpose(np.abs(F) ** 2, (0, 2, 1, 3))
    P = np.roll(P, nup // 2, axis=-1)  # fftshift
    P = P.reshape(nbeam, nfr // tavg, tavg, nchan, nup // favg, favg).mean(axis=(2, 5))
    return P.reshape(nbeam, nfr // tavg, nchan * nup // favg).astype(np.float32)
