# timemachine.beamform (planned)

Tensor-core (int8/fp16 GEMM) beamforming of calibrated TBF voltages onto beam grids, followed by
up-channelisation (FFT of N coarse-channel samples) and detection to Stokes I.

Notes for the implementation:

* **FFT order**: the up-channelised fine channels must be labelled in physical order; see
  `lwagt.core.channels.fft_relabel` (fine bin k of a coarse channel sits at offset (k + N/2) % N if the
  FFT output is not shifted). Wrong labels cost ~50 % S/N at high DM.
* **PFB inversion (deferred)**: the F-engine uses a 4-tap Hamming-windowed PFB. Up-channelising without
  inverting it leaves the coarse-channel response (scalloping, leakage between neighbouring coarse
  channels) in the fine channels; for narrow pulses at DM >~ 30 this costs about 8 % S/N. Not
  implemented in this step.
* Calibration tables (bandpass, delays) are read from paths in the site configuration (`cal_tables`).
