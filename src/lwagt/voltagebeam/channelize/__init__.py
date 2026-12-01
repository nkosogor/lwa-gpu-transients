"""Channelisation of raw DRX voltage beams (CuPy / cuFFT on the GPU, or NumPy).

:func:`channelize_drx` turns a DRX file into fp16 filterbanks in the core raw format (input of
:mod:`lwagt.voltagebeam.search`) and/or 8-bit PSRFITS search-mode files.
"""

from __future__ import annotations

from .drx import ChannelizeConfig, ChannelizeResult, channel_freqs, channelize_drx, stokes_i_spectra
from .fftlen import is_smooth, nchan_for_dm, smooth_fft_length

__all__ = [
    "ChannelizeConfig",
    "ChannelizeResult",
    "channel_freqs",
    "channelize_drx",
    "is_smooth",
    "nchan_for_dm",
    "smooth_fft_length",
    "stokes_i_spectra",
]
