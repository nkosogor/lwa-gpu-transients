"""High-level search entry point: one call from a dynamic spectrum to candidates and clusters."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..candidates.cluster import cluster_candidates
from ..gpu import gpu_available
from .plan import RECOMMENDED_PRESET, DMPlan, make_plan
from .reference import reference_search, reference_search_levels

log = logging.getLogger(__name__)

__all__ = ["SearchResult", "search", "search_levels"]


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
    return _result(cands, plan, backend, timers, cluster, cluster_dt, cluster_ddm, cluster_dlog2w)


def _result(
    cands: NDArray, plan: DMPlan, backend: str, timers: dict, cluster: bool, dt: float, ddm: float, dlog2w: float
) -> SearchResult:
    from ..candidates.table import empty_clusters

    cl = cluster_candidates(cands, dt, ddm, dlog2w) if cluster else None
    log.info("%s search: %d trials, %d candidates, %.1f s", backend, plan.ntrials, len(cands), timers["wall"])
    return SearchResult(
        candidates=cands, clusters=cl if cl is not None else empty_clusters(), plan=plan, backend=backend, timers=timers
    )


def search_levels(
    levels: Mapping[int, Any],
    freqs_mhz: ArrayLike,
    tsamp: float,
    plan: Optional[DMPlan] = None,
    *,
    dm_max: float = 1000.0,
    dm_min: float = 0.0,
    preset: str = RECOMMENDED_PRESET,
    threshold: float = 6.0,
    qscale: float = 20.0,
    backend: str = "auto",
    chunk: int = 65536,
    stats_stride: int = 4,
    detrend: int = 4096,
    cluster: bool = True,
    cluster_dt: float = 0.1,
    cluster_ddm: float = 1.0,
    cluster_dlog2w: float = 0.0,
    device: int = 0,
    engine_kwargs: Optional[dict] = None,
) -> SearchResult:
    """Search pre-quantised int8 levels (input already cleaned and quantised, no prep pass).

    The levels are what the engine's prep pass would produce: ``rint(qscale * z_d)`` of the cleaned,
    unit-variance data decimated by ``d`` (sum of ``d`` samples / sqrt(d)), e.g. from the
    beamformer's RFI / int8 epilogue (:class:`lwagt.timemachine.beamform.LevelQuantizer`).

    Parameters
    ----------
    levels
        ``{d: (nchan, nt / d) int8}`` (NumPy or CuPy) for every decimation of the plan (``1, 2, 4, 8, 16``
        covers every plan); rows in the order of ``freqs_mhz``.
    freqs_mhz
        Frequency of every row (MHz).
    tsamp
        Sampling time of level 1 (s).
    qscale
        Quantisation scale of the levels (the engine's ``qscale``).
    plan, dm_max, dm_min, preset, threshold, backend, chunk, stats_stride, detrend, cluster, cluster_dt, cluster_ddm, cluster_dlog2w, device, engine_kwargs
        As in :func:`search`.

    Returns
    -------
    SearchResult
    """
    f = np.asarray(freqs_mhz, np.float64)
    if 1 not in levels:
        raise ValueError("levels must contain decimation 1")
    if levels[1].ndim != 2 or levels[1].shape[0] != len(f):
        raise ValueError("levels must be (nchan, nt / d) with one frequency per row")
    perm = np.argsort(-f, kind="stable")
    fs = f[perm]
    if plan is None:
        plan = make_plan(fs, tsamp, dm_max=dm_max, dm_min=dm_min, preset=preset)
    missing = [d for d in plan.levels if d not in levels]
    if missing:
        raise ValueError(f"levels missing for decimations {missing}")
    for d in plan.levels:
        if levels[d].ndim != 2 or levels[d].shape[0] != len(f):
            raise ValueError(f"levels[{d}] must be (nchan, nt / {d})")
    nt = min(levels[d].shape[1] * d for d in plan.levels) // 16 * 16
    if backend == "auto":
        backend = "gpu" if gpu_available() else "numpy"
    t0 = time.time()
    timers: dict[str, float] = {}
    ordered = bool(np.all(perm == np.arange(len(f))))
    if backend == "gpu":
        from .engine import EngineConfig, GpuEngine

        cfg = EngineConfig(
            chunk=chunk, threshold=threshold, stats_stride=stats_stride, detrend=detrend, qscale=qscale,
            device=device, **(engine_kwargs or {}),
        )  # fmt: skip
        eng = GpuEngine(fs, nt, tsamp, plan, cfg)
        eng.load_levels({d: levels[d] if ordered else levels[d][perm] for d in plan.levels})
        cands = eng.run()
        timers.update(eng.timers)
        eng.release()
    elif backend == "numpy":
        lv = {d: (np.asarray(_host(levels[d]))[:, : nt // d])[perm] for d in plan.levels}
        cands = reference_search_levels(
            lv, fs, tsamp, plan, threshold=threshold, chunk=chunk, stats_stride=stats_stride, detrend=detrend,
            qscale=qscale,
        )  # fmt: skip
    else:
        raise ValueError(f"unknown backend {backend!r}")
    timers["wall"] = time.time() - t0
    return _result(cands, plan, backend, timers, cluster, cluster_dt, cluster_ddm, cluster_dlog2w)


def _host(x: Any) -> Any:
    return x.get() if hasattr(x, "get") and not isinstance(x, np.ndarray) else x
