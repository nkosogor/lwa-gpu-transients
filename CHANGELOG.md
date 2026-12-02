# Changelog

All notable changes are listed here (format: [Keep a Changelog](https://keepachangelog.com/)).

## [0.1.0] - 2026-12-02

First release.

### Added
- `lwagt.core`: smearing-aware DM plans and a GPU dedispersion + single-pulse search engine (int8
  storage, 3-stage subband dedispersion, per-width robust S/N, boxcar detection, clustering) with a
  NumPy reference implementation; GPU RFI chain; candidate tables; raw/HDF5 I/O; plotting; synthetic
  pulses.
- `lwagt.voltagebeam`: DRX reader, GPU/NumPy channeliser (fp16 filterbank or 8-bit PSRFITS), PSRFITS
  reader and converter, end-to-end search with scattering fits and giant-pulse panels.
- `lwagt.timemachine`: TBF reader, int4/int8 tensor-core beamformers (`int4`, `int4kt` with
  N = 32 / 128 output from one pass and an int8 RFI epilogue), all-sky beam grid, correlator with
  dispersion-delayed ON/OFF windows, calibration helpers, DFT imager, localisation.
- Command line: `search`, `convert`, `synth`, `panel`, `info`, `vb-channelize`, `vb-search`.
