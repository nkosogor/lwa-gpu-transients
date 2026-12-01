"""Frequency-channel helpers: the global fine-channel grid and the FFT-order fix.

Up-channelised OVRO-LWA beams split every coarse channel (``LWA_COARSE_BW_MHZ`` wide) into ``nfine``
fine channels with an FFT. Some products label the fine channels in FFT output order, i.e. fine
bin ``k`` of a coarse channel is really at offset ``(k + nfine/2) % nfine`` from the coarse channel's
first fine bin. The wrong labels are harmless for flagging, but they scramble the dispersion delays
(about half of the S/N is lost at high DM), so they must be fixed before dedispersion.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constants import LWA_COARSE_BW_MHZ, LWA_FINE_F0_MHZ, LWA_NFINE_DEFAULT

__all__ = ["fft_relabel", "fine_channel_width", "global_fine_bin", "sort_descending"]


def fine_channel_width(nfine: int = LWA_NFINE_DEFAULT) -> float:
    """Fine-channel width (MHz) for ``nfine`` fine channels per coarse channel."""
    return LWA_COARSE_BW_MHZ / nfine


def global_fine_bin(
    freqs_mhz: ArrayLike,
    nfine: int = LWA_NFINE_DEFAULT,
    f0_mhz: float = LWA_FINE_F0_MHZ,
    atol_bins: float = 0.05,
) -> NDArray[np.int64]:
    """Index of every frequency on the global fine-channel grid.

    Parameters
    ----------
    freqs_mhz
        Channel frequencies (MHz).
    nfine
        Fine channels per coarse channel.
    f0_mhz
        Frequency of global fine bin 0.
    atol_bins
        Largest allowed distance from the grid (in fine bins); larger offsets raise ``ValueError``.
    """
    f = np.asarray(freqs_mhz, np.float64)
    df = fine_channel_width(nfine)
    x = (f - f0_mhz) / df
    g = np.rint(x).astype(np.int64)
    if f.size and np.max(np.abs(x - g)) > atol_bins:
        raise ValueError("frequency labels are not on the global fine-channel grid")
    return g


def fft_relabel(
    freqs_mhz: ArrayLike, nfine: int = LWA_NFINE_DEFAULT, f0_mhz: float = LWA_FINE_F0_MHZ
) -> NDArray[np.float64]:
    """Physical frequencies of FFT-ordered fine-channel labels.

    Fine bin ``k`` of each coarse channel is moved to offset ``(k + nfine // 2) % nfine``. The map is
    an involution for even ``nfine`` (applying it twice returns the input labels).

    Parameters
    ----------
    freqs_mhz
        Labelled frequencies (MHz) of the rows, any order.
    nfine
        Fine channels per coarse channel (even).
    f0_mhz
        Frequency of global fine bin 0.

    Returns
    -------
    numpy.ndarray
        Corrected frequencies (MHz), same order as the input.
    """
    if nfine % 2:
        raise ValueError("nfine must be even")
    g = global_fine_bin(freqs_mhz, nfine, f0_mhz)
    fixed = (g // nfine) * nfine + (g % nfine + nfine // 2) % nfine
    return np.asarray(f0_mhz + fixed * fine_channel_width(nfine), np.float64)


def sort_descending(freqs_mhz: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return (frequencies sorted by descending value, permutation) with a stable sort."""
    f = np.asarray(freqs_mhz, np.float64)
    perm = np.argsort(-f, kind="stable")
    return f[perm], perm
