"""Direct (DFT) imaging of calibrated visibilities, image grids and the radiometer noise of an image.

Image definition (exact 3-D, no w-term approximation):

.. math:: I(\\mathbf s) = \\frac{\\sum_{b,c} w_{bc}\\,\\mathrm{Re}\\left[V_{bc}
          \\exp\\left(-2\\pi i f_c\\,\\mathbf b\\cdot(\\mathbf s - \\hat z)/c\\right)\\right]}{\\sum_{b,c} w_{bc}}

with baseline ``b = r_i - r_j`` (ENU, m) and calibrated ``V_ij = g_i <x_i conj(x_j)> conj(g_j)``. A point
source of flux ``S`` in direction ``s0`` gives ``V_ij = S exp(+2 pi i f b.(s0 - z)/c)`` and an image
peak of ``S`` at ``s0``.

:class:`Imager` evaluates the channel sum of each subband with a zero-padded FFT over its uniformly
spaced channels (lag spectrum, oversampled) and linear interpolation at each pixel's delay (fast,
GPU or CPU); :func:`dft_image` is the exact sum (reference).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..beamform.geometry import C_LIGHT

__all__ = ["Imager", "dft_image", "image_noise", "lm_grid", "radiometer_variance", "tangent_grid", "tangent_offsets"]

Subband = tuple[NDArray[np.float64], NDArray[np.complex64], NDArray[np.float32]]


def dft_image(subs: Sequence[Subband], svec: ArrayLike, bvec: ArrayLike) -> NDArray[np.float64]:
    """Exact image at directions ``svec`` (P, 3) from ``[(freqs (C,), V (C, nbl), w (C, nbl)), ...]``."""
    s = np.atleast_2d(np.asarray(svec, np.float64)) - np.array([0.0, 0.0, 1.0])
    b = np.asarray(bvec, np.float64)
    tau = s @ b.T / C_LIGHT  # (P, nbl)
    img = np.zeros(len(s))
    wsum = 0.0
    for f, V, w in subs:
        for c in range(len(f)):
            img += (np.exp(-2j * np.pi * f[c] * tau) * (V[c] * w[c])[None, :]).real.sum(1)
        wsum += float(np.sum(w))
    return img / max(wsum, 1e-30)


class Imager:
    """Lag-interpolated DFT imager.

    Parameters
    ----------
    xp
        ``numpy`` or ``cupy``.
    osamp
        Oversampling of the lag spectrum (interpolation error ~ (pi / osamp)^2 / 8 of the amplitude).
    chunk
        Pixels per batch.
    """

    def __init__(self, xp: Any = np, osamp: int = 16, chunk: int = 256) -> None:
        self.xp, self.osamp, self.chunk = xp, osamp, chunk

    def image(self, subs: Sequence[Subband], svec: ArrayLike, bvec: ArrayLike) -> NDArray[np.float64]:
        """Image values at directions ``svec`` (P, 3); subbands must have uniformly spaced channels."""
        xp = self.xp
        sv = np.atleast_2d(np.asarray(svec, np.float64))
        s = xp.asarray(sv - np.array([0.0, 0.0, 1.0]))
        b = xp.asarray(np.asarray(bvec, np.float64))
        img = xp.zeros(len(sv), xp.float64)
        wsum = 0.0
        for f, V, w in subs:
            nc = len(f)
            M = nc * self.osamp
            df = float(f[1] - f[0]) if nc > 1 else 1.0
            f0 = float(f[0])
            Vw = xp.asarray(np.asarray(V, np.complex128) * np.asarray(w, np.float64))
            Lg = xp.fft.fft(Vw, n=M, axis=0)  # sum_c V_c exp(-2 pi i c k / M)
            Lg = xp.concatenate([Lg, Lg[:1]], 0)
            wsum += float(np.sum(w))
            ar = xp.arange(Lg.shape[1])
            for p0 in range(0, len(sv), self.chunk):
                tau = (s[p0 : p0 + self.chunk] @ b.T) / C_LIGHT  # (P, nbl)
                x = xp.remainder(tau * (df * M), M)
                i0 = xp.floor(x).astype(xp.int64)
                fr = x - i0
                val = Lg[i0, ar[None, :]] * (1 - fr) + Lg[i0 + 1, ar[None, :]] * fr
                img[p0 : p0 + self.chunk] += (val * xp.exp(-2j * np.pi * f0 * tau)).real.sum(1)
        out = img / max(wsum, 1e-30)
        return out.get() if xp is not np else out


def lm_grid(n: int, extent: float = 1.0) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """All-sky grid in direction cosines: ``l``, ``m`` (n, n), ENU vectors (n*n, 3), above-horizon mask."""
    x = np.linspace(-extent, extent, n)
    l, m = np.meshgrid(x, x)
    r2 = l**2 + m**2
    nn = np.sqrt(np.clip(1 - r2, 0, 1))
    return l, m, np.stack([l.ravel(), m.ravel(), nn.ravel()], -1), r2 < 1


def _basis(s0: NDArray) -> tuple[NDArray, NDArray]:
    """Tangent-plane axes at ``s0``: ``e1`` = east projected onto the plane, ``e2 = s0 x e1`` (north at the zenith)."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(s0[0]) < 0.999 else np.array([0.0, 1.0, 0.0])
    e1 = ref - (ref @ s0) * s0
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(s0, e1)


def tangent_grid(center: ArrayLike, half_deg: float, n: int) -> tuple[NDArray, NDArray, NDArray]:
    """Gnomonic grid around the ENU direction ``center``: offsets ``x``, ``y`` (deg, (n, n)) and ENU vectors.

    ``x`` runs along east projected onto the tangent plane and ``y`` along ``center x east`` (at the zenith
    ``x`` = east, ``y`` = north).
    """
    s0 = np.asarray(center, np.float64)
    s0 = s0 / np.linalg.norm(s0)
    e1, e2 = _basis(s0)
    off = np.linspace(-half_deg, half_deg, n)
    X, Y = np.meshgrid(off, off)
    v = s0[None, :] + np.tan(np.deg2rad(X.ravel()))[:, None] * e1 + np.tan(np.deg2rad(Y.ravel()))[:, None] * e2
    return X, Y, v / np.linalg.norm(v, axis=1, keepdims=True)


def tangent_offsets(center: ArrayLike, s: ArrayLike) -> tuple[NDArray, NDArray]:
    """Gnomonic offsets (deg) of directions ``s`` (N, 3) about ``center`` (inverse of :func:`tangent_grid`)."""
    s0 = np.asarray(center, np.float64)
    s0 = s0 / np.linalg.norm(s0)
    e1, e2 = _basis(s0)
    v = np.atleast_2d(np.asarray(s, np.float64))
    d = v @ s0
    return np.rad2deg(np.arctan((v @ e1) / d)), np.rad2deg(np.arctan((v @ e2) / d))


def radiometer_variance(
    auto: ArrayLike, gains: ArrayLike, bl_i: ArrayLike, bl_j: ArrayLike, n_on: ArrayLike, n_off: ArrayLike
) -> NDArray[np.float32]:
    """Variance of Re(Stokes I) of ``ON - OFF`` per (channel, baseline) from the autocorrelations.

    ``Var(Re V_ij) = A_i A_j |g_i g_j|^2 / (2 n)`` per polarisation, Stokes I = (XX + YY) / 2, and the ON and
    OFF windows add ``1/n_on + 1/n_off``.
    """
    A = np.asarray(auto, np.float64) * np.abs(np.asarray(gains)) ** 2  # (C, 2 nstand)
    Ax, Ay = A[:, 0::2], A[:, 1::2]
    bi, bj = np.asarray(bl_i), np.asarray(bl_j)
    fac = 1.0 / np.maximum(np.asarray(n_on, np.float64), 1) + 1.0 / np.maximum(np.asarray(n_off, np.float64), 1)
    return (0.25 * (Ax[:, bi] * Ax[:, bj] + Ay[:, bi] * Ay[:, bj]) / 2 * fac[:, None]).astype(np.float32)


def image_noise(subs: Sequence[Subband], var: Sequence[ArrayLike]) -> float:
    """Thermal rms of a DFT image (position independent): ``sqrt(sum w^2 var) / sum w``."""
    num = sum(float(np.sum(np.asarray(w) ** 2 * np.asarray(v))) for (_, _, w), v in zip(subs, var))
    den = sum(float(np.sum(w)) for (_, _, w) in subs)
    return float(np.sqrt(num) / max(den, 1e-30))
