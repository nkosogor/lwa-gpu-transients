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
- `lwagt.voltagebeam`: read-only DRX reader (frames placed by time tag, both tunings), GPU / NumPy
  channeliser (N-point C2C FFT, Stokes I, 2,3,5,7-smooth FFT lengths) writing fp16 filterbanks and
  8-bit PSRFITS, PSRFITS reader and converter, recommended search chain, scattered-profile fits,
  giant-pulse panels; CLI `vb-channelize`, `vb-search`.
- `lwagt.timemachine`: TBF reader (timing from `seq`, fine-channel labels), int4 / int8 tensor-core
  beamformer with fused N = 32 / 128 up-channelisation (engine registry, generic and NumPy engines),
  all-sky hexagonal beam grid, correlator with dispersion-delayed ON / OFF windows, gain application,
  frame tie, StEFCal gain solver, DFT imager, 2-D Gaussian fit, `localize()`.
- `lwagt.core.dedisp.search_levels` / `GpuEngine.load_levels` / `reference_search_levels`: search
  pre-quantised int8 levels without the prep pass; `dm0_mask` shared by the prep pass and its users.
- `lwagt.timemachine.beamform`: engine `int4kt` (k-tiled int4 operands, persistent 2 x 2 k-tile
  pipeline; ~2x faster than `int4`, bit-identical N = 32 fp32 output), dual N = 32 / 128 output
  from one pass (`form_dual`), RFI / int8 epilogue writing the core engine's int8 levels
  (`form_levels`, `LevelQuantizer`, `levels_reference`), per-device kernels for several GPUs.
