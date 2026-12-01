"""Voltage beams: raw DRX files -> GPU channelisation -> single-pulse search.

Subpackages
-----------
io
    Raw DRX reader (read-only, frames placed by time tag, both tunings), PSRFITS search-mode reader /
    8-bit writer, PSRFITS -> raw filterbank conversion.
channelize
    Non-overlapping N-point FFT channeliser (Stokes I), fp16 filterbank and PSRFITS outputs,
    FFT-length helpers.
search
    Recommended search chain on the core engine, scattered-profile fits, giant-pulse panels.
"""
