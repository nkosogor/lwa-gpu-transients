"""Single-pulse search of channelised voltage beams with the core engine.

Recommended chain (validated on Crab-like giant pulses injected into real voltage beams and on
single pulses of a pulsar):

1. per-channel running-median high-pass (default 11 s, much longer than the widest pulse) to remove
   slow structure from bright, variable sources in the beam (``lwagt.core.rfi.highpass``);
2. the full RFI chain (``lwagt.core.rfi.clean``, preset ``"frb"`` with the power data model);
3. smearing-aware dedispersion over a DM range and per-width robust S/N (``lwagt.core.dedisp``);
4. friends-of-friends clustering of the candidates (one row per event).

Steps 1-2 run inside the GPU engine (``preprocess`` hook). The NumPy backend (tests, small data)
applies the high-pass to the whole array and then the engine's built-in fast RFI pass only.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import ArrayLike

from ...core.candidates.cluster import cluster_candidates
from ...core.dedisp import SearchResult, make_plan, search
from ...core.gpu import gpu_available
from ...core.io.raw import read_raw

log = logging.getLogger(__name__)

__all__ = ["VBSearchConfig", "search_filterbank", "search_raw_file"]


@dataclass
class VBSearchConfig:
    """Parameters of :func:`search_filterbank`.

    Attributes
    ----------
    dm_min, dm_max
        DM range (pc cm^-3).
    preset
        DM-plan preset (:func:`lwagt.core.dedisp.make_plan`).
    wmax
        Widest boxcar (s); scattered giant pulses at low frequencies need ~1 s.
    threshold
        Detection threshold (S/N).
    highpass_s
        Running-median high-pass window (s); 0 disables.
    rfi_preset
        Full RFI-chain preset (GPU backend); None runs only the engine's fast RFI pass.
    rfi_kind
        Data model of the RFI chain (``"power"`` for Stokes I filterbanks).
    cluster_dt, cluster_ddm, cluster_dlog2w
        Friends-of-friends linking lengths (s, DM, log2 width).
    chan_bw_mhz
        Channel width for the smearing term of the plan (default: from the sidecar or the channel spacing).
    backend
        ``"gpu"``, ``"numpy"`` or ``"auto"``.
    device
        CUDA device.
    chunk, prep_block
        Engine block sizes (samples).
    """

    dm_min: float = 0.0
    dm_max: float = 120.0
    preset: str = "sm_b1.2_g1_w1_e0.4"
    wmax: float = 1.0
    threshold: float = 6.0
    highpass_s: float = 11.0
    rfi_preset: Optional[str] = "frb"
    rfi_kind: str = "power"
    cluster_dt: float = 0.1
    cluster_ddm: float = 1.0
    cluster_dlog2w: float = 0.0
    chan_bw_mhz: Optional[float] = None
    backend: str = "auto"
    device: int = 0
    chunk: int = 65536
    prep_block: int = 65536


def search_filterbank(
    data: Any, freqs_mhz: ArrayLike, tsamp: float, cfg: Optional[VBSearchConfig] = None
) -> SearchResult:
    """Search a (nchan, nt) filterbank (any channel order) with the recommended voltage-beam chain.

    Returns
    -------
    lwagt.core.dedisp.SearchResult
        Candidates, clusters (linking lengths from ``cfg``), the plan and timers.
    """
    from ...core.rfi import highpass, preset

    cfg = cfg or VBSearchConfig()
    f = np.asarray(freqs_mhz, np.float64)
    order = np.argsort(-f, kind="stable")
    fs = f[order]
    plan = make_plan(
        fs, tsamp, dm_max=cfg.dm_max, dm_min=cfg.dm_min, preset=cfg.preset, wmax=cfg.wmax, chan_bw_mhz=cfg.chan_bw_mhz
    )
    backend = cfg.backend
    if backend == "auto":
        backend = "gpu" if gpu_available() else "numpy"
    log.info("voltage-beam search (%s): %s", backend, plan.describe())
    if backend == "gpu":
        pre = None
        if cfg.rfi_preset or cfg.highpass_s > 0:
            rcfg = preset(cfg.rfi_preset or "none", kind=cfg.rfi_kind)
            pre = _preprocessor(fs, tsamp, rcfg, cfg.highpass_s, run_chain=cfg.rfi_preset is not None)
        res = search(
            data, f, tsamp, plan, threshold=cfg.threshold, backend="gpu", device=cfg.device, chunk=cfg.chunk,
            prep_block=cfg.prep_block, cluster=False, preprocess=pre,
        )  # fmt: skip
    else:
        x = np.asarray(data, np.float32)[order]
        if cfg.highpass_s > 0:
            x = highpass(x.copy(), int(round(cfg.highpass_s / tsamp)))
        res = search(
            x, fs, tsamp, plan, threshold=cfg.threshold, backend="numpy", chunk=cfg.chunk, prep_block=cfg.prep_block,
            cluster=False,
        )  # fmt: skip
    res.clusters = cluster_candidates(res.candidates, cfg.cluster_dt, cfg.cluster_ddm, cfg.cluster_dlog2w)
    return res


def _preprocessor(freqs_desc: Any, tsamp: float, rcfg: Any, highpass_s: float, run_chain: bool) -> Any:
    from ...core.rfi import highpass
    from ...core.rfi.chain import clean

    win = int(round(highpass_s / tsamp)) if highpass_s > 0 else 0
    stats: list[dict] = []

    def pre(X: Any) -> None:
        if win:
            highpass(X, win)
        if run_chain:
            mask, _ = clean(X, freqs_desc, tsamp, rcfg)
            stats.append(mask.stats)

    pre.stats = stats  # type: ignore[attr-defined]
    return pre


def search_raw_file(
    raw: Union[str, os.PathLike], out_prefix: Union[str, os.PathLike], cfg: Optional[VBSearchConfig] = None
) -> tuple[SearchResult, dict[str, Any]]:
    """Search a raw filterbank file and write ``<out>_cands.npy``, ``<out>_clusters.npy``, ``<out>_info.json``.

    The channel width for the smearing term is taken from the sidecar (``chan_bw_mhz``) if present.
    """
    cfg = cfg or VBSearchConfig()
    beam = read_raw(raw)
    if cfg.chan_bw_mhz is None and beam.meta.get("chan_bw_mhz"):
        cfg = VBSearchConfig(**{**asdict(cfg), "chan_bw_mhz": float(beam.meta["chan_bw_mhz"])})
    nt = beam.nt // 16 * 16
    res = search_filterbank(beam.data[:, :nt], beam.freqs, beam.tsamp, cfg)
    out = Path(out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out) + "_cands.npy", res.candidates)
    np.save(str(out) + "_clusters.npy", res.clusters)
    info = dict(
        raw=Path(raw).name, backend=res.backend, config=asdict(cfg), ntrials=res.plan.ntrials, nt=int(nt),
        tsamp=beam.tsamp, nchan=beam.nchan, ncand=len(res.candidates), nclusters=len(res.clusters), timers=res.timers,
        tstart_mjd=beam.meta.get("tstart_mjd"),
    )  # fmt: skip
    Path(str(out) + "_info.json").write_text(json.dumps(info, indent=1, default=float))
    return res, info
