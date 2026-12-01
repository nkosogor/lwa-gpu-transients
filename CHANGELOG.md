# Changelog

All notable changes are listed here (format: [Keep a Changelog](https://keepachangelog.com/)).

## [Unreleased]

### Added
- Repository scaffolding: `src/lwagt` package (`core`, `timemachine` and `voltagebeam` stubs, `cli`),
  pyproject with extras (`gpu`, `hdf5`, `plot`, `imaging`, `dev`), CI (ruff, mypy, CPU tests on
  Python 3.10-3.12, docs), pre-commit, mkdocs site, example site configuration.
- `lwagt.core.dedisp`: smearing-aware DM plans (`sm_b1.2_g1_w1_e0.4`), 3-stage subband plan, GPU
  engine (int8 storage at decimations 1-16, shared shift-and-sum kernel with `cp.async` double
  buffering, int8 intermediates with scale 8, fused baseline sums, per-width robust statistics,
  prefix-sum boxcar detection), pure-NumPy reference implementation, `search()` API.
- `lwagt.core.rfi`: GPU RFI chain (SK, IQRM, block statistics, SumThreshold, dispersion-aware DM-0
  clipping, re-centring), per-channel running-median high-pass, candidate vetoes, multi-beam coincidence.
- `lwagt.core.candidates`: candidate / cluster tables, per-width S/N, friends-of-friends clustering.
- `lwagt.core.io`: raw + JSON format (fp16 with per-channel scale), beam HDF5 reader / converter.
- `lwagt.core.plotting`: single-pulse panel. `lwagt.core.channels`: FFT-order fix.
  `lwagt.core.synth`: synthetic dispersed, scattered pulses. `lwagt.core.utils.disable_thp()`.
- `lwagt` command line: `search`, `convert`, `synth`, `panel`, `info`.
- Design hook for two up-channelisation branches (`UpchannelBranch`, `DEFAULT_TM_BRANCHES`).
