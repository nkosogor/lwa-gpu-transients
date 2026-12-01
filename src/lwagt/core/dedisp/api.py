"""High-level search entry point: one call from a dynamic spectrum to candidates and clusters."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..candidates.cluster import cluster_candidates
from ..gpu import gpu_available
from .plan import RECOMMENDED_PRESET, DMPlan, make_plan
from .reference import reference_search

log = logging.getLogger(__name__)

__all__ = ["SearchResult", "search"]


@dataclass
class SearchResult:
    """Output of :func:`search`.

    Attributes
    ----------
    candidates
        Every (DM trial, sample) above threshold (:data:`~lwagt.core.candidates.table.CANDIDATE_DTYPE`).
    clusters
        One row per event (:data:`~lwagt.core.candidates.table.CLUSTER_DTYPE`), sorted by S/N.
    plan
        The DM plan that was searched.
    backend
        ``"gpu"`` or ``"numpy"``.
    timers
        GPU time per stage (s, GPU backend) and wall times.
    """

    candidates: NDArray
    clusters: NDArray
    plan: DMPlan
    backend: str
    timers: dict[str, float] = field(default_factory=dict)


def _fp16_scale(data: Any, perm: NDArray, block: int) -> NDArray[np.float32]:
    """Per-row factor bringing the first block to O(1) (fp16 has a max of 65504)."""
    blk = np.asarray(data[:, : min(block, data.shape[1])], np.float64)[perm]
    med = np.median(blk, 1)
    mad = 1.4826 * np.median(np.abs(blk - med[:, None]), 1)
    ref = np.abs(med) + mad
    sc = np.where(np.isfinite(ref) & (ref > 0), 1.0 / np.where(ref > 0, ref, 1.0), 1.0)
    return sc.astype(np.float32)


def search(
    data: ArrayLike,
    freqs_mhz: ArrayLike,
    tsamp: float,
    plan: Optional[DMPlan] = None,
    *,
    dm_max: float = 1000.0,
    dm_min: float = 0.0,
    preset: str = RECOMMENDED_PRESET,
    threshold: float = 6.0,
    rfi: bool = True,
    backend: str = "auto",
    chunk: int = 65536,
    prep_block: int = 65536,
    stats_stride: int = 4,
    detrend: int = 4096,
    cluster: bool = True,
    cluster_dt: float = 0.1,
    cluster_ddm: float = 1.0,
    cluster_dlog2w: float = 0.0,
    device: int = 0,
    preprocess: Optional[Callable[[Any], None]] = None,
    engine_kwargs: Optional[dict] = None,
) -> SearchResult:
    """Dedisperse and search a dynamic spectrum for single pulses.

    Parameters
    ----------
    data
        (nchan, nt) dynamic spectrum (channel-major; NumPy array or memmap), any channel order.
        Only the first ``nt // 16 * 16`` samples are searched.
    freqs_mhz
        Frequency of every row (MHz).
    tsamp
        Sampling time (s).
    plan
        DM plan; default ``make_plan(freqs, tsamp, dm_max, dm_min, preset)``.
    dm_max, dm_min, preset
        Used when ``plan`` is None.
    threshold
        Detection threshold (S/N).
    rfi
        Run the engine's fast RFI pass (robust per-channel normalisation, sample/block clipping, DM-0
        time mask, zero-DM). If False the data must already be normalised.
    backend
        ``"gpu"``, ``"numpy"`` (reference implementation) or ``"auto"`` (GPU if available).
    chunk, prep_block, stats_stride, detrend
        Engine parameters (see :class:`~lwagt.core.dedisp.engine.EngineConfig`).
    cluster, cluster_dt, cluster_ddm, cluster_dlog2w
        Friends-of-friends clustering of the candidates (linking lengths in s, DM, log2 width).
    device
        CUDA device index (GPU backend).
    preprocess
        GPU backend only: in-place preprocessing of every prep block (e.g. high-pass + RFI chain).
    engine_kwargs
        Extra :class:`~lwagt.core.dedisp.engine.EngineConfig` fields (GPU backend).

    Returns
    -------
    SearchResult
    """
    x: Any = data if hasattr(data, "shape") else np.asarray(data)
    f = np.asarray(freqs_mhz, np.float64)
    if x.ndim != 2 or x.shape[0] != len(f):
        raise ValueError("data must be (nchan, nt) with one frequency per row")
    nt = x.shape[1] // 16 * 16
    perm = np.argsort(-f, kind="stable")
    fs = f[perm]
    if plan is None:
        plan = make_plan(fs, tsamp, dm_max=dm_max, dm_min=dm_min, preset=preset)
    if backend == "auto":
        backend = "gpu" if gpu_available() else "numpy"
    t0 = time.time()
    timers: dict[str, float] = {}
    if backend == "gpu":
        from .engine import ArraySource, EngineConfig, GpuEngine

        cfg = EngineConfig(
            chunk=chunk, prep_block=prep_block, threshold=threshold, stats_stride=stats_stride,
            detrend=detrend, rfi=rfi, device=device, **(engine_kwargs or {}),
        )  # fmt: skip
        eng = GpuEngine(fs, nt, tsamp, plan, cfg)
        scale = _fp16_scale(x, perm, prep_block) if (rfi and x.dtype != np.float16) else None
        src = ArraySource(x, prep_block, perm=perm, scale=scale)
        cands = eng.run(src, preprocess=preprocess)
        timers.update(eng.timers)
        timers["read"] = src.read_s
        eng.release()
    elif backend == "numpy":
        if preprocess is not None:
            raise ValueError("preprocess is only supported by the GPU backend")
        xs = np.asarray(x[:, :nt])[perm]
        cands = reference_search(
            xs, fs, tsamp, plan, threshold=threshold, rfi=rfi, chunk=chunk, stats_stride=stats_stride,
            detrend=detrend, prep_block=prep_block,
        )  # fmt: skip
    else:
        raise ValueError(f"unknown backend {backend!r}")
    timers["wall"] = time.time() - t0
    cl = cluster_candidates(cands, cluster_dt, cluster_ddm, cluster_dlog2w) if cluster else None
    from ..candidates.table import empty_clusters

    log.info("%s search: %d trials, %d candidates, %.1f s", backend, plan.ntrials, len(cands), timers["wall"])
    return SearchResult(
        candidates=cands, clusters=cl if cl is not None else empty_clusters(), plan=plan, backend=backend, timers=timers
    )
