"""Single-pulse search of channelised voltage beams.

:func:`search_filterbank` / :func:`search_raw_file` run the recommended chain (running-median
high-pass, full RFI chain, core dedispersion over a DM range, per-width S/N, clustering);
:mod:`~lwagt.voltagebeam.search.scattering` fits scattered pulse profiles and the scattering spectrum
of stacked pulses; :mod:`~lwagt.voltagebeam.search.plots` draws giant-pulse panels and search summaries.
"""

from __future__ import annotations

from .pipeline import VBSearchConfig, search_filterbank, search_raw_file
from .plots import gp_panel, gp_panel_data, plot_search_summary
from .scattering import fit_scattered_profile, scattered_profile, stack_and_fit, subband_series

__all__ = [
    "VBSearchConfig",
    "fit_scattered_profile",
    "gp_panel",
    "gp_panel_data",
    "plot_search_summary",
    "scattered_profile",
    "search_filterbank",
    "search_raw_file",
    "stack_and_fit",
    "subband_series",
]
