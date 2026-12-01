"""Dedispersion and single-pulse search.

Public API
----------
:func:`search`
    One call from a (nchan, nt) dynamic spectrum to candidates and clusters (GPU or NumPy backend).
:func:`make_plan`, :class:`DMPlan`, :class:`Segment`
    Smearing-aware DM / decimation / width plans.
:func:`reference_search`
    Pure-NumPy implementation of the full search (tests, small data, GPU cross-checks).
:class:`GpuEngine`, :class:`EngineConfig`, :class:`ArraySource`
    The GPU engine (needs CuPy), imported lazily.
:func:`dm_delay`, :func:`delay_samples_per_dm`, :func:`intra_channel_smearing`
    Dispersion formulas.
"""

from __future__ import annotations

from typing import Any

from .api import SearchResult, search
from .physics import band_delay_per_dm, delay_samples_per_dm, dm_delay, intra_channel_smearing
from .plan import RECOMMENDED_PRESET, DMPlan, Segment, log_widths, make_plan, parse_preset
from .reference import decimate, dedisperse, prep_reference, reference_search
from .subband import SubbandPlan

__all__ = [
    "RECOMMENDED_PRESET",
    "ArraySource",
    "DMPlan",
    "EngineConfig",
    "GpuEngine",
    "SearchResult",
    "Segment",
    "SubbandPlan",
    "band_delay_per_dm",
    "decimate",
    "dedisperse",
    "delay_samples_per_dm",
    "dm_delay",
    "intra_channel_smearing",
    "log_widths",
    "make_plan",
    "parse_preset",
    "prep_reference",
    "reference_search",
    "search",
]


def __getattr__(name: str) -> Any:  # lazy import of the CuPy-dependent engine
    if name in ("GpuEngine", "EngineConfig", "ArraySource"):
        from . import engine

        return getattr(engine, name)
    raise AttributeError(name)
