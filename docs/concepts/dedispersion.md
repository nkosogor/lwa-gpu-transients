# Dedispersion and search

## Dispersion delay and smearing

The delay of frequency \(f\) relative to a reference \(f_\mathrm{ref}\) is

$$\Delta t = K_\mathrm{DM}\,\mathrm{DM}\,\left(f^{-2} - f_\mathrm{ref}^{-2}\right),\qquad
K_\mathrm{DM} = 4148.808\ \mathrm{s\,MHz^2\,pc^{-1}\,cm^3}.$$

All times in `lwagt` are referenced to the **highest frequency** of the band. Within one channel
of width \(\delta f\) the pulse is smeared by

$$t_\mathrm{chan} \approx 8.3\,\mu\mathrm{s}\;\mathrm{DM}\;\delta f_\mathrm{MHz}\;f_\mathrm{GHz}^{-3}.$$

## Smearing-aware plan

`make_plan(freqs, tsamp, dm_max, preset="sm_b1.2_g1_w1_e0.4")`:

* DM step \(\Delta\mathrm{DM} = 2\beta\,\sqrt{(d\,t_s)^2 + t_\mathrm{chan}^2 + w_\mathrm{min}^2}\,/\,k_\mathrm{band}\),
  with \(k_\mathrm{band} = K_\mathrm{DM}(f_\mathrm{min}^{-2} - f_\mathrm{max}^{-2})\): the residual delay across the
  band is at most \(\beta\) effective widths (\(\beta = 1.2\), \(w_\mathrm{min} = 1\) ms);
* decimation \(d\): the largest power of two with \(2 d t_s \le \gamma\sqrt{t_\mathrm{chan}^2 + w_\mathrm{min}^2}\)
  (\(\gamma = 1\)), up to 16;
* log-spaced boxcars 1, 2, 3, 4, 6, 8, 11, 16, ... up to \(w_\mathrm{max} = 0.1\) s at every decimation;
* \(\epsilon = 0.4\): subband tolerance (samples) of the 3-stage scheme.

For 55-85 MHz, 40,000 x 747.7 Hz channels, 1.3375 ms and DM 0-1000 this gives ~50.5k trials
(vs ~75k for the classical DDplan) at 0.94-1.00 of its S/N (largest loss for 1-2 ms pulses).

## 3-stage subband dedispersion

`SubbandPlan`: channels -> ~1.5-2.6k subbands at ~20 coarse DMs (A) -> ~50 sub-subbands at ~600
medium DMs (B) -> every trial DM (C). Each stage is an integer shift-and-sum; the summed delay
reproduces \(\mathrm{rint}(k_c\,\mathrm{DM})\) to within the rounding of three stages plus \(2\epsilon\). Additions
per DM-sample drop from ~400 (2 stages) to ~130.

GPU details: int8 input (scale 20, i.e. clip at 6.35 sigma after the fast RFI pass), int8 stage-A/B
intermediates (scale 8), packed half2 accumulation, fp16 output, double-buffered `cp.async` staging
for stages A/B, and the 64-sample block sums of the baseline fused into stage C.

## Search and S/N

Per chunk of 65,536 level samples and DM trial: a running-mean baseline (64-sample block sums,
4096-sample window, linear interpolation) is subtracted; for every width \(w\) the boxcar mean
\(B_w(t)\) is formed from a prefix sum and normalised with **its own** statistics:

$$\mathrm{S/N}_w(t) = \frac{B_w(t) - \mu_w}{\sigma_w},$$

where \(\mu_w, \sigma_w\) come from every 4th 2048-sample tile: a plain pass, then a pass over values
within 3 sigma (std corrected by 0.98657 for the truncation). Because \(\sigma_w\) is measured per width,
red noise does not inflate the S/N of wide boxcars (for white noise \(\sigma_w = \sigma_1/\sqrt{w}\)).
The best width per sample is kept if it exceeds the threshold (default 6).

!!! note "DM ~ 0"
    The fast RFI pass subtracts the band average (zero-DM filter) and masks broadband DM-0 bursts,
    so trials at DM ~ 0 hold residuals only, and pulses that are barely dispersed across the band
    (sweep shorter than a few widths) are attenuated. Use `rfi=False` with pre-cleaned data if that matters.

## Backends

* `backend="gpu"`: `GpuEngine` (CuPy). Reproduces an independent earlier implementation bit for bit
  (B1133+16 beam: 1,810,441 identical candidates).
* `backend="numpy"`: `reference_search`, same steps with exact per-channel delays and float
  arithmetic (int8 input quantisation emulated). Use it for tests and to check GPU results; on
  synthetic data the GPU / reference S/N ratio of identical candidates has median 0.995, and narrow
  pulses (2-4 decimated samples) lose up to ~10 % to the subband approximation.

## Pre-quantised input

`search_levels(levels, freqs, tsamp, plan)` skips the prep pass and searches int8 levels
`{d: (nchan, nt / d)}`, `rint(20 z_d)` of cleaned, unit-variance data decimated by `d` (sum of `d`
samples / sqrt(d)), for every decimation of the plan. This is the hand-off from the time-machine
beamformer's RFI / int8 epilogue; `GpuEngine.load_levels(levels, t0)` fills the engine in units and
`GpuEngine.run()` searches them. `reference_search_levels` is the NumPy counterpart.

::: lwagt.core.dedisp.search
    options:
      show_root_heading: false
