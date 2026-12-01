# RFI excision

**Fast pass** (inside the engine's prep pass, per 65,536-sample block): robust per-channel mean and
std (3-sigma clipped), \(|z| > 5\) -> 0, 64-sample blocks with \(|\bar z\,\sqrt{64}| > 5\) -> 0, a DM-0 time
mask (samples or 64-sample blocks of the band average beyond 5 robust sigma) and zero-DM subtraction.

**Full chain** `lwagt.core.rfi.clean` (GPU), preset `"frb"`:

1. block statistics (count, mean, central moments 2-4) per channel and 1024-sample block;
2. generalised spectral kurtosis (Nita & Gary 2010; data model Gamma(d) power or chi_2d amplitude,
   d measured), per-channel log-mean / log(std/mean) / SK against a smoothed bandpass with the
   periodic fine-channel response removed, IQRM (Morello et al. 2022) on the log std, block
   mean / std outliers against a bandpass x broadband-gain model, broadband blocks and mostly-flagged
   channels dropped;
3. normalisation and a distribution-aware per-sample clip (false-clip probability 1e-9);
4. SumThreshold (Offringa et al. 2010) on 1 ch x 128 samples and 32 ch x 8 samples grids;
5. multi-scale (1-256 samples) DM-0 clipping with dispersion-aware protection of bright low-DM pulses;
6. re-centring so flagged samples (0) equal the local mean.

**High-pass** `highpass(X, window)`: subtract a long per-channel running median *before* the chain
when bright variable sources (a scintillating nebula, the Sun) are in the beam. On Crab voltage-beam
data an 11-s window reduced the flagged fraction from 33-52 % to 18-25 %.

Plug both into the engine:

```python
from lwagt.core.rfi import make_preprocessor, preset
pre = make_preprocessor(freqs_sorted, tsamp, preset("frb"), highpass_s=11.0)
res = search(data, freqs, tsamp, plan, backend="gpu", preprocess=pre)
```

**Candidate level**: `cand_diagnostics` (S/N at DM 0, at DM offsets and per sub-band, on the cleaned
data), `cand_classify` (DM-0 ratio, single-sub-band dominance, DM extent), `multibeam_coincidence`
(events in more than 3 beams within 0.5 s are terrestrial).
