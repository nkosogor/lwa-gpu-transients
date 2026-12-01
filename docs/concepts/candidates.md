# Candidates

**Table** (`CANDIDATE_DTYPE`): `snr`, `dm`, `sample` (native sample of the box centre at the top of
the band), `time = (sample + 0.5) tsamp`, `width` (native samples), `d` (decimation).

**Clusters** (`cluster_candidates`): friends-of-friends in (time, DM[, log2 width]) on a grid of
linking lengths (default 0.1 s, 1 pc cm^-3; width linking off). One cluster per event, represented by
its highest-S/N member, with its extent (`n`, `dm_min/max`, `t_min/max`, `w_min/max`). **No top-N cut**:
every cluster is returned, sorted by S/N.

**Per-width noise** (`boxcar_snr`): for a single series, the noise of every boxcar width is measured
from that boxcar series itself (median / 1.4826 MAD). With the white-noise assumption
\(\sigma_w = \sigma_1\sqrt{w}\) red noise inflates wide-boxcar S/N and false alarms pile up at the widest
widths. The GPU engine applies the same principle per chunk and DM trial.

**FFT-order fix** (`lwagt.core.channels.fft_relabel`): up-channelised products with fine channels in
FFT order are relabelled, fine bin \(k\) of each coarse channel moving to offset \((k + N/2) \bmod N\),
with fine bin \(g\) at \(F_0 + g\,\Delta f\), \(F_0 = 50.148436\) MHz, \(\Delta f = 196/8192/N\) MHz. Without the fix
about half of the S/N is lost at high DM.
