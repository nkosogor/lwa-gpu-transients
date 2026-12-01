# timemachine.beamform

Coarse-channel-first beamforming: weights are evaluated at the coarse-channel centres, beams are
formed on tensor cores (int8 or int4 operands) and each beam is up-channelised (N = 32 or 128 point
FFT), detected and averaged in the same kernel (`kernels/bf.cu`).

* **Engines** (`engine.py`): `int4`, `int8` (fused tensor-core), `int4kt` (`ktiled.py`, `kernels/bf_kt.cu`:
  k-tiled int4, bit-identical to `int4`, dual N = 32 / 128, RFI / int8 epilogue finalised by `levels.py`,
  `kernels/levels.cu`), `generic` (complex GEMM + cuFFT, any N), `numpy` (reference). New kernels plug in with `register_engine(name, factory)`; the factory
  returns a `Beamformer` (`set_weights(W)`, `form(raw) -> (nbeam, nout, nchan * N / favg)`).
  Validate a new engine against `beamform_reference` (see `tests/gpu/test_beamform_gpu.py`).
* **FFT order**: output fine channels are fftshifted and labelled with `tbf.fine_freqs(..., "shifted")`.
  Products labelled in FFT order must be fixed with `lwagt.core.channels.fft_relabel` (~50 % S/N at high DM).
* **PFB inversion (deferred)**: the F-engine's 4-tap Hamming PFB is not inverted before
  up-channelisation (about 8 % S/N for narrow pulses at DM >~ 30).
* Antenna positions and calibration gains are inputs (from files named in the site configuration).
