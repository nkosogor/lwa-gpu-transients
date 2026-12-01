# GPU nodes

## CUDA / CuPy environment

* CuPy for CUDA 12.x (`pip install "lwagt[gpu]"` or an existing environment with `cupy-cuda12x`).
* NVRTC needs the CUDA headers (`cuda_fp16.h`): set `CUDA_PATH` (or `CUDA_HOME`) to the toolkit root
  if CuPy cannot find it.
* Kernels are compiled on first use (~10-20 s) and cached as cubins in `$LWAGT_KERNEL_CACHE`
  (default `~/.cache/lwagt/kernels`); the key includes the source, options, device compute
  capability and CuPy version, so caches can be shared between nodes of the same GPU type. Put the
  cache on a shared or local disk you own; it is safe to delete. Cached kernels are loaded and run
  without verification, so the cache directory must not be writable by other users (e.g. `chmod 700`).
* Choose the GPU with `CUDA_VISIBLE_DEVICES` or `device=` / `--gpu`.
* Host memory: the engine keeps the int8 data of every decimation level in pinned memory
  (~1.9 x nchan x nt bytes). A 12,288-channel x 250k-sample beam needs ~6 GB pinned and ~13 GB RSS.

## Transparent huge pages

On nodes where `/sys/kernel/mm/transparent_hugepage/enabled` is `always` with aggressive compaction,
every fresh page fault (large NumPy allocations, memmap reads, pinned-buffer fills) can stall in
compaction (100 MB took 22 s on one node, 1 GB takes 0.3 s with THP disabled). Opt the process out
at start-up:

```python
from lwagt.core.utils import disable_thp
disable_thp()          # prctl(PR_SET_THP_DISABLE); no-op on non-Linux systems
```

The `lwagt search` and `lwagt convert` commands do this automatically.

## Running the GPU tests

```bash
pytest -m gpu -q                # needs CuPy and a CUDA device; skipped automatically otherwise
```

On a shared node without installing:

```bash
cd <checkout>
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m pytest -q tests/gpu
```

## Regression on a real beam

`tests/regression/test_real_beam.py` re-runs a validated search and compares candidate tables
(opt-in, never in CI, no data in the repository):

```bash
export LWAGT_REGRESSION_RAW=<beam.raw>              # raw beam with .json sidecar
export LWAGT_REGRESSION_REF=<reference_cands.npy>   # candidates of a validated run, same plan
export LWAGT_REGRESSION_DMMAX=74
export LWAGT_REGRESSION_SMEAR_REF=70 LWAGT_REGRESSION_CHAN_BW=0.0007477   # plan of the reference
PYTHONPATH=src python -m pytest -q -m regression tests/regression
```

or with the CLI:

```bash
lwagt search <beam.raw> out/psr --dm-max 74 --chan-bw 0.0007477 --smear-ref 70 --backend gpu
```

Result for the B1133+16 wideband beam (12,288 channels, 250k x 1.34 ms, DM 0-74, 10,638 trials)
against the development engine (`development engine`, QM 8): all 1,810,441 candidates identical
(DM, sample, width, S/N); brightest pulse S/N 53.94 in both; 0.68 kernel GPU-s on an RTX A4000 (reading the 6 GB file dominates the wall time).
