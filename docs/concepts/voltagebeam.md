# Voltage beams

Raw DRX voltage beams (two tunings x two polarisations, 4+4-bit complex samples) are channelised on
the GPU and searched with the core engine.

```
DRX file (read-only) --frames placed by time tag--> per-stream ring (missing frames = 0)
   -> 4+4-bit unpack -> N-point C2C FFT (no window) -> Stokes I = |X|^2 + |Y|^2 -> fftshift
   -> fp16 filterbank (core raw format, fdec x tdec averaged)   and/or   8-bit PSRFITS (search mode)
   -> running-median high-pass -> RFI chain -> dedispersion over a DM range -> per-width S/N -> clusters
```

## Quick start: DRX file -> candidates

```bash
lwagt vb-channelize beam.drx fb --dm 57 --tunings 1,2          # N from the DM, rounded to a 2,3,5,7-smooth length
lwagt vb-search fb_t2.f16 out/t2 --dm-max 120 --plots --dm-mark 56.7
```

`vb-channelize` writes `fb_t<tuning>.f16` + `.json` (channel-major fp16, descending frequency) and,
with `--psrfits PREFIX`, `PREFIX_t<tuning>.fits`. `vb-search` writes `_cands.npy`, `_clusters.npy`,
`_info.json` and, with `--plots`, a DM-time summary and giant-pulse panels (light curve with a
scattered-profile fit, dedispersed dynamic spectrum, DM-time bowtie, dispersed sweep).

The same in Python:

```python
from lwagt.voltagebeam.channelize import ChannelizeConfig, channelize_drx, smooth_fft_length
from lwagt.voltagebeam.search import VBSearchConfig, search_raw_file

cfg = ChannelizeConfig(nfft=smooth_fft_length(26768), nsblk=4096, fdec=8, tdec=4)
channelize_drx("beam.drx", cfg, fb_prefix="fb", backend="gpu")
res, info = search_raw_file("fb_t2.f16", "out/t2", VBSearchConfig(dm_max=120, wmax=1.0))
res.clusters[:10]
```

## Channelisation

* **Channels**: channel `k` of a tuning with centre `f_c` and sample rate `B` is at
  `f_c + (k - N/2) B / N` (fftshifted, ascending); no FFT-order relabelling is needed.
* **FFT length**: `nchan_for_dm(dm, bw, f_lo)` balances intra-channel smearing and sampling time
  (`N^2 = 8.3 DM B^2 f_lo^-3`, `B` in MHz, `f` in GHz). Lengths with large prime factors
  (26768 = 2^4 7 239) are 3-10x slower in cuFFT and NumPy; `smooth_fft_length` rounds up to a
  2,3,5,7-smooth length (26880). `N * nsblk` must be a multiple of 4096 (one frame).
* **Timing**: sample 0 is the first complete frame set (latest first time tag of the four
  streams); missing frames are zeros and their fraction is reported per sub-integration; late
  frames are dropped and counted.
* **Outputs**: the filterbank is divided by `N` (fp16-safe). The PSRFITS output uses per
  sub-integration, per channel min/max 8-bit scaling (`DAT_OFFS` = minimum, `DAT_SCL` = step).
* PSRFITS files from other channelisers can be converted with `psrfits_to_raw` (fine-channel
  flagging, bandpass normalisation, decimation).

## Search

`VBSearchConfig` defaults: DM 0-120, boxcars up to 1 s (scattered giant pulses at low frequency),
11 s running-median high-pass (removes scintillating or variable sources in the beam), RFI preset
`frb` with the power data model, threshold 6, friends-of-friends clustering.

!!! note
    With few channels and very bright pulses, SumThreshold in the RFI chain can clip parts of the
    dispersed track (10-35 % S/N loss for the brightest injected giant pulses on real data, none for
    S/N <~ 20). Run with `--rfi none` to check.

Scattering: `fit_scattered_profile` (Gaussian convolved with a one-sided exponential),
`subband_series` + `stack_and_fit` (stack of pulses per band, `tau(nu)` and its index).

## Validation

Tests (`tests/unit/test_vb_*.py`, `tests/gpu/test_vb_gpu.py`): synthetic DRX frames (missing and
shuffled frames) against a NumPy FFT reference (exact channel frequencies and order, PSRFITS codes
within half a step); a dispersed, scattered pulse injected into channelised voltages is recovered
through the whole chain (DM, time, S/N); GPU and NumPy channelisers agree.

Real-data check (opt-in, run on a GPU node; paths from your site configuration):

```bash
lwagt vb-channelize <drx file> fb --nfft 26880 --tunings 2 --backend gpu
lwagt vb-search fb_t2.f16 s_t2 --dm-max 30 --backend gpu --plots --dm-mark <catalogue DM>
```

Result on a scheduled 10-min recording containing PSR B0943+10 (DM 15.32, tuning at 48-68 MHz):
channelisation with N = 26880 took 263 s on one RTX A4000 (I/O-bound: 206 s waiting for reads), the
search of DM 0-30 (1631 trials) 6 s; the brightest clusters are single pulses at DM 15.29-15.35 with
S/N up to 8.9, whose arrival times agree with the 1.0977 s period to within 0.013 turns.
