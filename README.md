# lwa-gpu-transients (`lwagt`)

GPU-accelerated single-pulse / fast-transient searches for the OVRO-LWA.

- **core/**: shared components. Multi-resolution 3-stage subband dedispersion engine (CuPy + CUDA
  kernels compiled at run time, int8 storage, smearing-aware DM plan) with a pure-NumPy reference
  implementation, GPU RFI excision chain, per-width S/N normalisation, friends-of-friends candidate
  clustering, raw/HDF5 I/O and a single-pulse diagnostic panel.
- **voltagebeam/**: raw DRX voltage beams -> GPU channeliser (fp16 filterbank and/or 8-bit
  PSRFITS) -> high-pass + RFI chain + dedispersion -> clustered candidates, giant-pulse panels and
  scattering fits; PSRFITS reader / converter.
- **timemachine/**: TBF reader and timing, int4 / int8 tensor-core beamformer with fused N = 32 / 128
  up-channelisation, all-sky hexagonal beam grid, correlator with dispersion-delayed ON / OFF
  windows, calibration helpers, GPU DFT imaging and localisation. The fused end-to-end search is not
  included yet.

## Install

```bash
pip install -e ".[dev]"        # CPU (NumPy backend), tests, lint, docs
pip install -e ".[gpu]"        # + CuPy (CUDA 12.x) for the GPU engine
```

## Use

```python
from lwagt.core.dedisp import make_plan, search

plan = make_plan(freqs_mhz, tsamp, dm_max=1000)       # preset "sm_b1.2_g1_w1_e0.4"
res = search(data, freqs_mhz, tsamp, plan)            # data: (nchan, nt); GPU if available
print(res.clusters[:10])                              # one row per event, sorted by S/N
```

```bash
lwagt search beam.f16 out/beam --dm-max 1000          # raw + JSON beam -> candidates, clusters
lwagt panel beam.f16 --t 76.95 --dm 4.84 --out pulse.png
lwagt vb-channelize beam.drx fb --dm 57                 # DRX voltage beam -> fb_t1.f16, fb_t2.f16
lwagt vb-search fb_t2.f16 out/t2 --dm-max 120 --plots   # -> candidates, clusters, panels
```

Site-specific settings (data roots, calibration tables, scratch) go into a YAML file, see
`configs/example.yaml`; nothing site-specific is hard-coded.

Documentation: `mkdocs serve` (sources in `docs/`). Tests: `pytest` (GPU tests are marked `gpu` and
skipped without a CUDA device).

## Status

Version 0.1.0: `core/` and `voltagebeam/` are complete; `timemachine/` provides the TBF reader,
beamformers, all-sky beam grid, correlator and localisation.

## Acknowledgements

Developed with assistance from Claude (Anthropic).

## License

BSD-3-Clause — see [LICENSE](LICENSE).
