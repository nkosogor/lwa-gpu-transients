# timemachine.pipeline (planned)

TBF -> calibrated beams -> `lwagt.core.dedisp` search -> candidates -> imaging / localisation.

**Two up-channelisation branches** (design decision, not implemented yet): beams are formed from the
same coarse-channel voltages twice,

| branch | fine channels per coarse channel | DM range |
|---|---|---|
| A | N = 32 | DM < ~200 |
| B | N = 128 | DM >= ~200 |

N = 128 reduces intra-channel smearing and gains 16-55 % S/N at DM 1000 for narrow pulses; N = 32 keeps
the better time resolution where smearing is small. Each branch gets its own plan
(`make_plan(freqs_branch, tsamp_branch, dm_min=lo, dm_max=hi)`); the hook is
`lwagt.core.dedisp.plan.UpchannelBranch` / `DEFAULT_TM_BRANCHES`. Candidate tables of both branches are
concatenated before clustering.

PFB inversion is deferred (about 8 % S/N for narrow pulses at DM >~ 30).
