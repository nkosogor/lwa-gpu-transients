# Installation

Python >= 3.10 is tested (3.9 is kept importable for older GPU-node environments).

```bash
git clone https://github.com/nkosogor/lwa-gpu-transients.git
cd lwa-gpu-transients
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # CPU: NumPy reference backend, tests, lint, docs
pip install -e ".[gpu]"            # + CuPy for CUDA 12.x (GPU engine and RFI chain)
```

Extras: `gpu` (CuPy, `cupy-cuda12x`), `hdf5` (h5py), `plot` (matplotlib), `imaging` (astropy,
matplotlib; time-machine imaging), `dev` (pytest, ruff, mypy, pre-commit, mkdocs and the optional
dependencies needed by the tests).

There is no compile step: the CUDA kernels are `.cu` files inside the package, compiled with NVRTC
the first time they are used and cached on disk (see [GPU nodes](gpu_nodes.md)).

Without installing, a source checkout also works with `PYTHONPATH=src` (useful on shared GPU nodes
with an existing CuPy environment).

Check the installation:

```bash
lwagt info          # versions, GPU availability, kernel cache location
pytest -q           # CPU tests; GPU tests are skipped without a GPU
```
