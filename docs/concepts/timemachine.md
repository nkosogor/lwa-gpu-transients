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
  `generic` (complex GEMM + cuFFT, any N), `numpy` (reference). The interface (`Beamformer`) and
  `register_engine` are the seam for faster kernels: register a factory, validate against
  `beamform_reference`.
* **All-sky grid**: hexagonal in direction cosines (`hex_grid`, `allsky_grid`); the number of rows
  follows the row spacing so the grid reaches the northern edge.
* `beamform_tbf(path, dirs, enu, "beams/b")` writes one raw beam per direction for `lwagt search`.
* **Two up-channelisation branches** (planned for the fused pipeline): N = 32 for DM < ~200 and
  N = 128 above (16-55 % S/N gain at DM 1000 for narrow pulses); hook
  `lwagt.core.dedisp.plan.UpchannelBranch`.
* **PFB inversion is deferred**: the F-engine's 4-tap Hamming PFB is not inverted (about 8 % S/N for
  narrow pulses at DM >~ 30).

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
