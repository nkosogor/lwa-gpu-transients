# lwagt

GPU-accelerated single-pulse / fast-transient searches for the OVRO-LWA.

* **`lwagt.core`**: shared components. A multi-resolution, 3-stage subband dedispersion engine
  (CuPy + CUDA kernels compiled at run time) with a pure-NumPy reference implementation, an RFI
  excision chain, per-width S/N normalisation and friends-of-friends clustering of candidates,
  data I/O and a single-pulse diagnostic panel.
* **`lwagt.timemachine`** (planned): raw TBF voltage dumps, beamforming, imaging and localisation.
* **`lwagt.voltagebeam`** (planned): real-time voltage-beam products.

```python
from lwagt.core.dedisp import search
res = search(data, freqs_mhz, tsamp, dm_max=1000)   # GPU if available, else NumPy
res.clusters[:10]                                   # one row per event, sorted by S/N
```

Start with [Installation](install.md) and the [Quick start](quickstart.md).

License: TBD (BSD-3-Clause proposed).
