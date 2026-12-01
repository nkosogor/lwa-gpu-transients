# Development

```bash
pip install -e ".[dev]"
pre-commit install
ruff check src tests && ruff format --check src tests
mypy                      # lenient settings in pyproject.toml
pytest -q                 # CPU; GPU tests (-m gpu) need CuPy + CUDA
mkdocs serve
```

Rules: no hard-coded hosts, users or site paths (use the site configuration); no data files in the
repository (tests generate synthetic data); NumPy-style docstrings; `logging` instead of `print`
in library code; every GPU feature has a NumPy reference or a CPU-testable core.

CI (`.github/workflows/ci.yml`): ruff, mypy, CPU tests on Python 3.10-3.12, docs build. GPU tests are
marked `gpu` and skipped in CI.
