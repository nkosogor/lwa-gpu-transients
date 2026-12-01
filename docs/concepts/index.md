# Overview

```
dynamic spectrum (nchan, nt), any channel order
   |  optional: per-channel running-median high-pass, full RFI chain     (lwagt.core.rfi)
   v
prep pass (GPU, once): fast RFI pass, int8 quantisation at d = 1, 2, 4, 8, 16
   v
level passes: 3-stage subband dedispersion of every DM trial at its decimation  (lwagt.core.dedisp)
   v
search: baseline, per-width robust statistics, best-width S/N, threshold
   v
candidates -> friends-of-friends clusters -> vetoes / panels         (lwagt.core.candidates, plotting)
```

| module | what it does |
|---|---|
| `lwagt.core.dedisp` | DM plans, GPU engine, NumPy reference, `search()` |
| `lwagt.core.rfi` | high-pass, RFI chain, candidate vetoes, multi-beam coincidence |
| `lwagt.core.candidates` | candidate / cluster tables, per-width S/N, clustering |
| `lwagt.core.io` | raw + JSON format, beam HDF5 reader |
| `lwagt.core.plotting` | single-pulse panel |
| `lwagt.core.channels` | FFT-order fix of up-channelised channels |
| `lwagt.core.synth` | synthetic dispersed, scattered pulses in Gaussian / chi^2 noise |
| `lwagt.voltagebeam` | DRX reader, GPU channeliser, PSRFITS I/O, voltage-beam search, giant-pulse plots |
| `lwagt.timemachine` | TBF reader, tensor-core beamformer, beam grids, correlator, calibration, imaging |
