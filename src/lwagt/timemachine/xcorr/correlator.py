"""Cross-correlation of TBF voltages in dispersion-delayed time windows (NumPy or CuPy).

For each coarse channel (or, with up-channelisation, each fine channel) the samples correlated are
those inside windows placed at the dispersed arrival time of a pulse,

.. math:: a(f) = t_\\mathrm{ref} + K_\\mathrm{DM}\\,\\mathrm{DM}\\,(f^{-2} - f_\\mathrm{ref}^{-2}),

so a single pulse is correlated only where it is. Visibilities are ``V_ij = <x_i conj(x_j)>`` per
polarisation (XX, YY), for the upper triangle of stand pairs including the autocorrelations,
uncalibrated, averaged over the samples used.

Up-channelisation (``nup = N > 1``): each coarse channel is Fourier transformed over ``N``
consecutive samples; fine bin ``k`` sits at the coarse centre plus ``kk chan_bw / N`` (FFT order,
``kk = k`` for ``k < N/2`` else ``k - N``). Windows are placed per fine channel (removing the
intra-coarse-channel dispersion smearing) and, unless ``keep_fine``, the fine channels are summed
back to coarse resolution with the normalisation of ``N = 1``.

The difference of an ON window and OFF windows, ``Delta V = V_ON - V_OFF``, removes the steady sky
and leaves the pulse (:func:`correlate_onoff`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...core.constants import K_DM
from ..tbf.reader import TBFHeader, unpack_ci4

__all__ = ["Visibilities", "arrival_samples", "correlate", "correlate_onoff", "flag_channels", "sample_span"]


@dataclass
class Visibilities:
    """Visibilities of one subband.

    Attributes
    ----------
    freqs_hz
        Channel frequencies (C,).
    vis
        (C, 2, nbl) complex64 mean ``x_i conj(x_j)`` for polarisations X, Y.
    nsamp
        (C,) samples averaged per channel.
    bl_i, bl_j
        Stand indices of the baselines (upper triangle including autocorrelations).
    auto
        (C, 2 nstand) mean power per input (``2 s + p``) over all samples read (noise model).
    """

    freqs_hz: NDArray[np.float64]
    vis: NDArray[np.complex64]
    nsamp: NDArray[np.float64]
    bl_i: NDArray[np.int64]
    bl_j: NDArray[np.int64]
    auto: NDArray[np.float32]

    def __sub__(self, other: Visibilities) -> Visibilities:
        return replace(self, vis=(self.vis - other.vis).astype(np.complex64))


def arrival_samples(
    freqs_mhz: NDArray[np.float64], dm: float, t_ref_unix: float, f_ref_mhz: float, t_first_unix: float, tstep: float
) -> NDArray[np.float64]:
    """Fractional sample index (from ``t_first_unix``) of the dispersed arrival at ``freqs_mhz``."""
    return (t_ref_unix + K_DM * dm * (freqs_mhz**-2 - f_ref_mhz**-2) - t_first_unix) / tstep


def _fine_offsets(nup: int) -> NDArray[np.int64]:
    k = np.arange(nup)
    return np.where(k < nup // 2, k, k - nup) if nup > 1 else np.zeros(1, np.int64)


def sample_span(
    header: TBFHeader,
    dm: float,
    t_ref_unix: float,
    f_ref_mhz: float,
    ranges: Sequence[tuple[float, float]],
    nup: int = 1,
) -> tuple[int, int]:
    """File sample range ``[lo, hi)`` needed to correlate ``ranges`` (s, relative to the arrival)."""
    f = (header.coarse_freqs[:, None] + _fine_offsets(nup)[None, :] * header.chan_bw / nup) / 1e6
    a = arrival_samples(f, dm, t_ref_unix, f_ref_mhz, header.tstart, header.tstep)
    lo = min(float(a.min()) + s0 / header.tstep for s0, _ in ranges) - nup
    hi = max(float(a.max()) + s1 / header.tstep for _, s1 in ranges) + 2 * nup
    lo_i = int(np.floor(lo / nup)) * nup
    return lo_i, int(np.ceil(hi / nup)) * nup


def correlate(
    raw: Any,
    header: TBFHeader,
    first_sample: int,
    dm: float,
    t_ref_unix: float,
    f_ref_mhz: float,
    ranges: Sequence[tuple[float, float]],
    *,
    nup: int = 1,
    keep_fine: bool = False,
    xp: Any = None,
) -> Visibilities:
    """Correlate the samples inside ``ranges`` around the dispersed arrival of a pulse.

    Parameters
    ----------
    raw
        (T, nchan, nstand, 2) uint8 block (NumPy, or CuPy for the GPU) starting at file sample ``first_sample``.
    header
        Header of the TBF file.
    dm, t_ref_unix, f_ref_mhz
        Pulse DM and its arrival time at the reference frequency.
    ranges
        ``[(s0, s1), ...]`` in seconds relative to the arrival in each channel; the union is correlated.
    nup
        Up-channelisation FFT length (1 = coarse channels).
    keep_fine
        Return fine channels instead of summing them back to coarse resolution.
    xp
        Array module (default: that of ``raw``).

    Returns
    -------
    Visibilities
    """
    if xp is None:
        xp = np if isinstance(raw, np.ndarray) else __import__("cupy")
    T, nchan, nst, npol = raw.shape
    ninp = nst * npol
    nfr = T // nup
    ts = header.tstep
    kk = _fine_offsets(nup)
    ffine = header.coarse_freqs[:, None] + kk[None, :] * (header.chan_bw / nup)  # (C, N) Hz
    arr = arrival_samples(ffine / 1e6, dm, t_ref_unix, f_ref_mhz, header.tstart + first_sample * ts, ts)
    iu, ju = np.triu_indices(nst)
    iu_d, ju_d = xp.asarray(iu), xp.asarray(ju)
    nf_out = nup if keep_fine else 1
    vis = np.zeros((nchan * nf_out, 2, len(iu)), np.complex64)
    cnt = np.zeros(nchan * nf_out)
    auto = np.zeros((nchan, ninp), np.float32)
    for c in range(nchan):
        X = unpack_ci4(xp.asarray(raw[: nfr * nup, c]), xp=xp).reshape(nfr * nup, ninp)
        a_ = (X.real**2 + X.imag**2).mean(0)
        auto[c] = a_.get() if xp is not np else a_
        if nup > 1:
            Xf = xp.fft.fft(X.reshape(nfr, nup, ninp), axis=1).transpose(1, 0, 2)  # (N, nfr, ninp)
        else:
            Xf = X.reshape(1, nfr, ninp)
        acc = xp.zeros((nup, 2, len(iu)), xp.complex64)
        n_k = np.zeros(nup)
        for k in range(nup):
            sel = np.zeros(nfr, bool)
            for s0, s1 in ranges:
                m0 = int(np.rint((arr[c, k] + s0 / ts) / nup))
                L = max(1, int(np.rint((s1 - s0) / ts / nup)))
                sel[max(m0, 0) : max(min(m0 + L, nfr), 0)] = True
            idx = np.nonzero(sel)[0]
            if len(idx) == 0:
                continue
            Xs = Xf[k, xp.asarray(idx)].reshape(len(idx), nst, npol)
            for p in range(2):
                x = Xs[:, :, p]
                V = x.T @ x.conj()  # V_ij = sum_t x_i conj(x_j)
                acc[k, p] = V[iu_d, ju_d]
            n_k[k] = len(idx)
        accn = acc.get() if xp is not np else acc
        if keep_fine:
            vis[c * nup : (c + 1) * nup] = accn / nup / np.maximum(n_k, 1)[:, None, None]
            cnt[c * nup : (c + 1) * nup] = n_k
        else:
            vis[c] = accn.sum(0) / nup / max(n_k.sum(), 1)
            cnt[c] = n_k.sum()
    freqs = ffine.reshape(-1) if keep_fine else header.coarse_freqs
    return Visibilities(np.asarray(freqs, np.float64), vis, cnt, iu.astype(np.int64), ju.astype(np.int64), auto)


def correlate_onoff(
    raw: Any,
    header: TBFHeader,
    first_sample: int,
    dm: float,
    t_ref_unix: float,
    f_ref_mhz: float,
    width_s: float,
    off_ranges: Sequence[tuple[float, float]],
    *,
    nup: int = 1,
    xp: Any = None,
) -> tuple[Visibilities, Visibilities, Visibilities]:
    """ON (``[-width/2, width/2)`` around the arrival), OFF (union of ``off_ranges``) and ``ON - OFF``."""
    on = correlate(raw, header, first_sample, dm, t_ref_unix, f_ref_mhz, [(-width_s / 2, width_s / 2)], nup=nup, xp=xp)
    off = correlate(raw, header, first_sample, dm, t_ref_unix, f_ref_mhz, off_ranges, nup=nup, xp=xp)
    return on, off, on - off


def flag_channels(vis: Visibilities, nsigma: float = 6.0) -> NDArray[np.bool_]:
    """Channels whose median cross-power is a robust outlier (RFI); returns the good-channel mask."""
    cross = vis.bl_i != vis.bl_j
    cp_ = np.median(np.abs(vis.vis[:, 0, cross]), axis=1)
    med = np.median(cp_)
    mad = 1.4826 * np.median(np.abs(cp_ - med)) + 1e-30
    return np.abs(cp_ - med) < nsigma * mad
