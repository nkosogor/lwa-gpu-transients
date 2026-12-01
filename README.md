# lwa-gpu-transients

GPU-accelerated single-pulse / fast-transient search for the OVRO-LWA:

- **timemachine/** — raw TBF voltage dumps (time machine): tensor-core beamforming,
  all-sky beam grids, cross-correlation imaging and localization.
- **voltagebeam/** — real-time voltage-beam products: GPU channelization/conversion
  and single-pulse search (e.g. Crab giant pulses).
- **core/** — shared components: dedispersion engine, RFI flagging, candidate
  clustering and S/N, plotting.

Status: under construction. Proposed structure, docs, tests and CI are
being set up before code is added.
