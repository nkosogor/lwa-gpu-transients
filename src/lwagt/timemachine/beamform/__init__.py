"""Beamforming of TBF voltages on coarse channels, up-channelisation and detection.

* :mod:`~lwagt.timemachine.beamform.geometry`: directions, geometric delays, optional sky coordinates.
* :mod:`~lwagt.timemachine.beamform.grid`: all-sky hexagonal beam grid in direction cosines.
* :mod:`~lwagt.timemachine.beamform.weights`: weights from user-supplied antenna positions and
  calibration gains, int8 / int4 tensor-core layouts.
* :mod:`~lwagt.timemachine.beamform.engine`: GPU engines (fused tensor-core int8 / int4 with
  N = 32 or 128 point up-channelisation; generic cuBLAS + cuFFT) behind one interface and a registry.
* :mod:`~lwagt.timemachine.beamform.ktiled`: k-tiled int4 engine ``"int4kt"`` (faster main loop, dual
  N = 32 / 128, RFI / int8 epilogue).
* :mod:`~lwagt.timemachine.beamform.levels`: epilogue output -> int8 levels of the core dedispersion engine.
* :mod:`~lwagt.timemachine.beamform.reference`: NumPy reference.
* :mod:`~lwagt.timemachine.beamform.run`: TBF file -> beams in the core raw format.
"""

from __future__ import annotations

from .engine import ENGINES, Beamformer, make_beamformer, register_engine
from .geometry import (
    C_LIGHT,
    StationLocation,
    azel_to_enu,
    enu_to_azel,
    enu_to_radec,
    geometric_delays,
    lm_to_enu,
    radec_to_enu,
)
from .grid import allsky_grid, beam_fwhm, hex_grid
from .ktiled import KTiledBeamformer, to_ktiled
from .levels import LEVELS, LevelQuantizer, levels_reference
from .reference import beamform_reference
from .run import beamform_tbf
from .weights import beam_weights, dequantize, quantize_i8, quantize_s4

__all__ = [
    "C_LIGHT",
    "ENGINES",
    "LEVELS",
    "Beamformer",
    "KTiledBeamformer",
    "LevelQuantizer",
    "StationLocation",
    "allsky_grid",
    "azel_to_enu",
    "beam_fwhm",
    "beam_weights",
    "beamform_reference",
    "beamform_tbf",
    "dequantize",
    "enu_to_azel",
    "enu_to_radec",
    "geometric_delays",
    "hex_grid",
    "levels_reference",
    "lm_to_enu",
    "make_beamformer",
    "quantize_i8",
    "quantize_s4",
    "radec_to_enu",
    "register_engine",
    "to_ktiled",
]
