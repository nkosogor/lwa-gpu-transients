# timemachine.pipeline (not included yet)

Fused search: TBF -> tensor-core beamformer (`timemachine.beamform`) -> per-beam normalisation ->
per-subband dedispersion stage -> `lwagt.core.dedisp` search -> candidates, without writing beams.
The driver is still being finalised and will be added in a later release.

**Two up-channelisation branches** (design decision): beams are formed from the same coarse-channel
voltages twice,

| branch | fine channels per coarse channel | DM range |
|---|---|---|
| A | N = 32 | DM < ~200 |
| B | N = 128 | DM >= ~200 |

N = 128 reduces intra-channel smearing and gains 16-55 % S/N at DM 1000 for narrow pulses; N = 32 keeps
the better time resolution where smearing is small. Both are supported by the tensor-core engines;
`int4kt` forms both from one pass and can hand int8 levels straight to the core engine
(`form_levels` -> `lwagt.core.dedisp.search_levels`).
Each branch gets its own plan (`make_plan(freqs_branch, tsamp_branch, dm_min=lo, dm_max=hi)`); the
hook is `lwagt.core.dedisp.plan.UpchannelBranch` / `DEFAULT_TM_BRANCHES`. Candidate tables of both
branches are concatenated before clustering.

PFB inversion is deferred (about 8 % S/N for narrow pulses at DM >~ 30).
