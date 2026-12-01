# Time machine

TBF voltage dumps (coarse channels, 4+4-bit samples per stand and polarisation) are beamformed on
the GPU, searched with the core engine and single pulses are localised by correlating the same
voltages around the pulse.

```
TBF files --(seq alignment)--> int4 / int8 tensor-core beamformer (coarse channels)
   -> fused N = 32 or 128 point FFT + |.|^2 + pol sum -> beams (raw format) -> core search
   -> correlator with dispersion-delayed ON / OFF windows -> Delta V = V_ON - V_OFF
   -> calibration -> DFT image around the beam -> 2-D Gaussian fit -> position
```

## TBF files

`TBFFile.open(path)`: JSON header (`nchan`, `nstand`, `npol`, `bw_hz`, `sfreq`, `seq`), samples
`(time, channel, stand, pol)`. Timing: `tstep = nchan / bw_hz`, `tstart = seq * tstep`; subband files
are aligned on `seq` (`align_files`). `fine_freqs(header, N, "shifted" | "fft")` labels
up-channelised channels; products labelled in FFT order must be fixed with
`lwagt.core.channels.fft_relabel` (about half the S/N is lost at high DM otherwise).

## Beamforming

```python
import numpy as np
from lwagt.timemachine.beamform import allsky_grid, beam_weights, geometric_delays, make_beamformer
from lwagt.timemachine.tbf import TBFFile

enu = np.load("antenna_enu.npy")              # (nstand, 3) m, from your site files
gains = np.load("gains.npy")                  # (nchan, 2 nstand) complex, or None
l, m, dirs = allsky_grid(f_mhz=75, el_min_deg=20, frac=0.9)      # 15,469 beams
with TBFFile.open("dump.tbf") as f:
    W = beam_weights(f.header.coarse_freqs, geometric_delays(enu, dirs[:512]), gains)
    bf = make_beamformer("int4", f.header.nchan, f.header.nstand, nup=32)
    bf.set_weights(W)
    P = bf.form(f.read(0, 4096))              # CuPy (512, 128, nchan * 32) Stokes I
```

* **Weights** are evaluated at the coarse-channel centres (beamforming *before*
  up-channelisation: 32x fewer weights). The geometric phase sign follows the F-engine convention
  (`sign=+1`); antenna positions and gains are inputs, nothing site-specific ships with the package.
* **Engines**: `int4` and `int8` (tensor cores, fused FFT and detection, N = 32 or 128),
  `int4kt` (see below), `generic` (complex GEMM + cuFFT, any N), `numpy` (reference). The
  interface (`Beamformer`) and `register_engine` are the seam for faster kernels: register a
  factory, validate against `beamform_reference`.
* **All-sky grid**: hexagonal in direction cosines (`hex_grid`, `allsky_grid`); the number of rows
  follows the row spacing so the grid reaches the northern edge.
* `beamform_tbf(path, dirs, enu, "beams/b")` writes one raw beam per direction for `lwagt search`
  (any engine, e.g. `engine="int4kt"`).
* **Two up-channelisation branches**: N = 32 for DM < ~200 and N = 128 above (16-55 % S/N gain at
  DM 1000 for narrow pulses); `int4kt` forms both from one pass; plan hook
  `lwagt.core.dedisp.plan.UpchannelBranch`.
* **PFB inversion is deferred**: the F-engine's 4-tap Hamming PFB is not inverted (about 8 % S/N for
  narrow pulses at DM >~ 30).

### k-tiled engine `int4kt`

The int4 engine with the operands stored so that each CTA's 32-byte k-tile is contiguous (voltages
repacked on the GPU, weights converted once per `set_weights`) and a persistent 2-stage x 2-k-tile
pipeline: about 2x faster than `int4` (RTX A4000, 256 beams, voltage repack included: 3.4 instead of
6.7 GPU-s per beam per 30 min of full-band data) with **bit-identical** N = 32 fp32 output. Dual N
costs 4.7, N = 32 levels 4.3 and N = 32 + N = 128 levels 8.7 GPU-s (finalisation included). Constraints: `tavg = 1`, N = 32 with
`favg` 1, 2 or 4, or N = 128 with `favg = 1`; compute capability >= 8.0. Each engine instance
compiles and runs on its own `device` (several GPUs in one process are fine).

```python
bf = make_beamformer("int4kt", nchan, nstand, nup=32)
bf.set_weights(W)
P = bf.form(raw)                   # (nbeam, T / 32, nchan * 32), identical to "int4"
P32, P128 = bf.form_dual(raw)      # N = 32 and N = 128 from one pass
```

**Dual N.** The four 32-sample frames of a CTA form one 128-sample frame; N = 128 is computed from
the same int32 beam voltages (agrees with a float64 FFT to ~1e-7). Both outputs are fftshifted:
channel `j` of a coarse channel holds bin `(j + N/2) % N`, labelled by
`fine_freqs(header, N, "shifted")`.

**RFI / int8 epilogue.** `form_levels` normalises, clips and quantises every output value inside
the kernel, in the core dedispersion engine's int8 level layout, so the core engine skips its own
prep pass:

```python
from lwagt.core.dedisp import search_levels

freqs = fine_freqs(header, 32) / 1e6            # MHz, ascending
r32 = bf.level_quantizer(32, nt=T // 32)        # running statistics, one per beam batch
levels = bf.form_levels(raw, rfi32=r32)[32]     # {d: (nbeam, nchan * 32, T / 32 / d) int8}, d = 1..16
res = search_levels({d: v[0] for d, v in levels.items()}, freqs[::-1], tsamp, plan)   # beam 0
```

For longer data, call `form_levels` block by block and hand each block to
`GpuEngine.load_levels(levels_of_beam, t0)`, then `GpuEngine.run()`.

* Per value: power x `power_scale` (2^-6, keeps real data clear of the fp16 limit; it cancels) ->
  fp16 -> `z = (x - mu) / sd` -> `|z| > 5` -> 0 -> `q = rint(20 z)`, the prep pass's arithmetic.
  Per block (`LevelQuantizer.finalize`): 64-sample block clip, zero-DM subtraction and DM-0 time
  mask from exact integer column sums, levels `Q_d` with rows in descending frequency.
* Statistics are bootstrapped from one fp32 pass (the prep pass's estimator) and then updated from
  each block's int8 output for the next block (factor `alpha = 0.125`); a beam is re-bootstrapped
  when a dead channel comes alive or a channel loses more than half its samples. With the same
  statistics the levels equal the prep pass's to within one step.
* `rfi128=` does the same for the N = 128 branch (`level_quantizer(128, T // 128)`), alone or with
  N = 32 in the same pass. Blocks must be a multiple of 4096 (N = 32) or 16384 (N = 128) samples.
* `levels_reference` is the NumPy definition (tests).

The fused end-to-end search (beamforming straight into dedispersion, no beam files) is not part of
this release (`lwagt.timemachine.pipeline`).

## Localisation

```python
from lwagt.timemachine.localize import localize
from lwagt.timemachine.tbf import TBFFile
from lwagt.timemachine.xcorr import correlate_onoff, sample_span

with TBFFile.open("dump.tbf") as f:
    h = f.header
    offs = [(-0.5, -0.1), (0.1, 0.5)]                             # OFF windows (s from the arrival)
    lo, hi = sample_span(h, dm, t_ref, f_ref_mhz, offs + [(-w, w)], nup=8)
    on, off, diff = correlate_onoff(f.read(lo, hi - lo), h, lo, dm, t_ref, f_ref_mhz, w, offs, nup=8)
res = localize([diff], [gains], enu, beam_direction, half_deg=3)
res["direction"], res["fit"], res["snr"]
```

* **Correlator** (`xcorr`): samples inside windows at the dispersed arrival of each (fine) channel;
  `nup > 1` FFTs N consecutive samples and places windows per fine channel (no intra-channel
  smearing), then sums back to coarse resolution. Pass CuPy arrays to run on the GPU.
* **Imaging** (`Imager`): exact 3-D DFT per pixel with the channel sum via a lag spectrum (GPU or
  CPU); `dft_image` is the exact reference. The radiometer noise follows from the autocorrelations
  (`radiometer_variance`, `image_noise`).
* **Calibration**: `stokes_i` applies a gain table; `frame_tie` removes a direction-independent
  position offset measured from reference sources (`frame_offset`); `solve_gains` solves e.g. the
  outriggers with StEFCal against a user-supplied point-source model while holding a calibrated core,
  then smooths each antenna to delay + phase. On real data (core + ~100 outriggers, self-calibrated
  from the dump) single pulses were localised to ~2' (ionosphere-limited).
* Measurement-set export for external imagers is not included yet.
