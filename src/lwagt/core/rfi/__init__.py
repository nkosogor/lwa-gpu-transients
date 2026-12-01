"""RFI excision: per-channel high-pass, the GPU flagging chain and candidate-level vetoes.

Two levels of RFI handling exist:

* the **fast pass** built into the dedispersion engine's prep pass (robust per-channel normalisation,
  sample and 64-sample block clipping, DM-0 time mask, zero-DM subtraction); always on unless
  ``rfi=False``;
* the **full chain** :func:`clean` (spectral kurtosis, IQRM, block statistics, SumThreshold, dispersion-aware
  DM-0 clipping, re-centring), optionally preceded by :func:`highpass`; plug it into the engine with
  ``search(..., preprocess=...)`` or run it on any GPU block.

:func:`highpass`, :func:`iqrm`, :func:`sumthreshold`, :func:`sk_sigma`, :func:`clip_threshold` and the
candidate-level tests work on CPU (NumPy) as well; :func:`clean` and :func:`cand_diagnostics` need CuPy.
"""

from __future__ import annotations

from typing import Any

from .config import PRESETS, RFIConfig, preset
from .highpass import highpass
from .stats import clip_threshold, dilate, iqrm, robust_z, sk_sigma, sumthreshold
from .vetoes import DM_OFFSETS, cand_classify, cand_diagnostics, expected_dm_curve, multibeam_coincidence

__all__ = [
    "DM_OFFSETS",
    "PRESETS",
    "RFIConfig",
    "RFIMask",
    "cand_classify",
    "cand_diagnostics",
    "clean",
    "clip_threshold",
    "dilate",
    "expected_dm_curve",
    "highpass",
    "iqrm",
    "make_preprocessor",
    "multibeam_coincidence",
    "preset",
    "robust_z",
    "sk_sigma",
    "sumthreshold",
]


def __getattr__(name: str) -> Any:
    if name in ("clean", "RFIMask", "block_stats"):
        from . import chain as _chain

        return getattr(_chain, name)
    raise AttributeError(name)


def make_preprocessor(freqs_mhz: Any, tsamp: float, cfg: RFIConfig | None = None, highpass_s: float = 0.0) -> Any:
    """Return ``f(X)`` for :func:`lwagt.core.dedisp.search` ``preprocess=``: optional high-pass, then :func:`clean`.

    Parameters
    ----------
    freqs_mhz
        Row frequencies in the engine's row order (descending).
    tsamp
        Sampling time (s).
    cfg
        RFI chain configuration (default ``"frb"``).
    highpass_s
        Running-median high-pass window (s); 0 disables (e.g. 11 s for bright variable sources).
    """
    from .chain import clean as _clean_fn

    win = int(round(highpass_s / tsamp)) if highpass_s > 0 else 0
    stats: list[dict] = []

    def pre(X: Any) -> None:
        if win:
            highpass(X, win)
        mask, _ = _clean_fn(X, freqs_mhz, tsamp, cfg)
        stats.append(mask.stats)

    pre.stats = stats  # type: ignore[attr-defined]
    return pre
