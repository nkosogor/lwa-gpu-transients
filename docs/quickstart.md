# Quick start (synthetic data)

```python
import numpy as np
from lwagt.core import synth
from lwagt.core.dedisp import make_plan, search

tsamp = 1.3375e-3
freqs = synth.band(256, 70.0, 74.0)                # 256 channels, descending (MHz)
data = synth.make_noise(len(freqs), 1 << 15, seed=1)
pulse = synth.Pulse(t0=5.0, dm=30.0, width=0.008,
                    amp=synth.amplitude_for_snr(30, len(freqs), 0.008, tsamp))
synth.inject_pulse(data, freqs, tsamp, pulse)

plan = make_plan(freqs, tsamp, dm_max=200)          # smearing-aware plan "sm_b1.2_g1_w1_e0.4"
print(plan.describe())
res = search(data, freqs, tsamp, plan)              # backend="auto": GPU if available
print(res.backend, len(res.candidates), "candidates")
print(res.clusters[:5][["snr", "dm", "time", "width", "n"]])
```

`res.candidates` holds every (DM trial, sample) above threshold; `res.clusters` one row per event
(friends-of-friends in time and DM). Times are box centres at the top of the band.

The same from the command line:

```bash
lwagt synth beam.f16 --nchan 256 --f-lo 70 --f-hi 74 --npulse 3 --snr 25
lwagt search beam.f16 out/beam --dm-max 200           # writes out/beam_{cands,clusters}.npy, _info.json
lwagt panel beam.f16 --t 5.0 --dm 30 --out panel.png  # single-pulse diagnostic panel
```

A runnable version is `examples/quickstart.py`.
