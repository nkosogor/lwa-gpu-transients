# lwa-gpu-transients (`lwagt`)

GPU-accelerated single-pulse / fast-transient searches for the OVRO-LWA.

- **core/**: shared components. Multi-resolution 3-stage subband dedispersion engine (CuPy + CUDA
  kernels compiled at run time, int8 storage, smearing-aware DM plan) with a pure-NumPy reference
  implementation, GPU RFI excision chain, per-width S/N normalisation, friends-of-friends candidate
  clustering, raw/HDF5 I/O and a single-pulse diagnostic panel.
- **timemachine/** (planned): raw TBF voltage dumps (time machine), tensor-core beamforming,
  all-sky beam grids, cross-correlation imaging and localisation.
- **voltagebeam/** (planned): real-time voltage-beam products, GPU channelisation and single-pulse
  search (e.g. Crab giant pulses).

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
```

Site-specific settings (data roots, calibration tables, scratch) go into a YAML file, see
`configs/example.yaml`; nothing site-specific is hard-coded.

Documentation: `mkdocs serve` (sources in `docs/`). Tests: `pytest` (GPU tests are marked `gpu` and
skipped without a CUDA device).

## Status

Early development: `core/` is implemented; `timemachine/` and `voltagebeam/` are in progress.

## License

BSD-3-Clause — see [LICENSE](LICENSE).
