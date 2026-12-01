# Time machine (planned)

Not implemented in this release; the package layout and design notes exist
(`src/lwagt/timemachine/*/README.md`).

* **Two up-channelisation branches** from the same coarse-channel beam voltages: N = 32 fine
  channels per coarse channel for DM < ~200 and N = 128 for DM >= ~200 (N = 128 gains 16-55 % S/N at
  DM 1000 for narrow pulses). Hook: `lwagt.core.dedisp.plan.UpchannelBranch` and
  `DEFAULT_TM_BRANCHES`; each branch gets its own `make_plan(..., dm_min, dm_max)` and the candidate
  tables are concatenated before clustering.
* **PFB inversion is deferred.** The F-engine's 4-tap Hamming-windowed PFB is not inverted before
  up-channelisation; this costs about 8 % S/N for narrow pulses at DM >~ 30.
* Fine channels must be in physical order (`fft_relabel`), see [Candidates](candidates.md).
