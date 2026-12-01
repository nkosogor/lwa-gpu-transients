"""Shared components of the single-pulse searches.

Subpackages
-----------
dedisp
    DM plans, the GPU dedispersion + search engine and its NumPy reference; :func:`lwagt.core.dedisp.search`.
rfi
    Per-channel high-pass, GPU RFI flagging chain, candidate vetoes, multi-beam coincidence.
candidates
    Candidate / cluster tables, per-width S/N normalisation, friends-of-friends clustering.
io
    Channel-major raw + JSON format, beam HDF5 reader.
plotting
    Single-pulse diagnostic panel (matplotlib optional).

Modules
-------
constants, channels (FFT-order fix), synth (synthetic data), gpu (CuPy helpers), utils (``disable_thp``).
"""

from __future__ import annotations
