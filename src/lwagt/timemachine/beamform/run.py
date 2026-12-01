"""Beamform a TBF file into beams in the core raw format (one fp16 file per beam).

Synchronous driver (read a block, beamform it, write it): simple and adequate for a modest number of
beams. The fused all-sky pipeline (beamforming straight into dedispersion, no beam files) lives in
:mod:`lwagt.timemachine.pipeline`.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import ArrayLike

from ...core.io.raw import RawWriter
from ..tbf.reader import TBFFile, fine_freqs
from .engine import make_beamformer
from .geometry import geometric_delays
from .weights import beam_weights

log = logging.getLogger(__name__)

__all__ = ["beamform_tbf"]


def beamform_tbf(
    path: Union[str, os.PathLike],
    directions: ArrayLike,
    enu: ArrayLike,
    out_prefix: Union[str, os.PathLike],
    *,
    gains: Optional[ArrayLike] = None,
    nup: int = 32,
    tavg: int = 1,
    favg: int = 1,
    engine: str = "int4",
    block: int = 4096,
    start: int = 0,
    nsamp: int = 0,
    names: Optional[Sequence[str]] = None,
    sign: float = 1.0,
    device: int = 0,
) -> list[Path]:
    """Form beams towards ``directions`` and write ``<out_prefix>_<name>.f16`` (+ ``.json``) per beam.

    Parameters
    ----------
    path
        TBF file (read-only).
    directions
        (nbeam, 3) ENU unit vectors of the beams (fixed in the local frame; see
        :func:`~lwagt.timemachine.beamform.geometry.radec_to_enu` for sky positions).
    enu
        (nstand, 3) antenna positions (m, ENU).
    gains
        Calibration gains (nchan, nstand, 2) or (nchan, 2 nstand); default ones.
    nup, tavg, favg
        Up-channelisation FFT length and output averaging.
    engine
        Beamformer engine name (:func:`~lwagt.timemachine.beamform.engine.make_beamformer`).
    block
        Samples per block (rounded down to the engine's multiple).
    start, nsamp
        First sample and number of samples (0 = to the end).
    names
        Beam names (default ``b000``, ``b001``, ...).
    sign
        Sign of the geometric phase.
    device
        CUDA device.

    Returns
    -------
    list of pathlib.Path
        Output files.
    """
    dirs = np.atleast_2d(np.asarray(directions, np.float64))
    names = list(names) if names is not None else [f"b{i:03d}" for i in range(len(dirs))]
    T0 = time.time()
    with TBFFile.open(path) as f:
        h = f.header
        bf = make_beamformer(engine, h.nchan, h.nstand, nup=nup, tavg=tavg, favg=favg, device=device)
        W = beam_weights(h.coarse_freqs, geometric_delays(enu, dirs), gains, sign=sign)
        bf.set_weights(W)
        n = (f.nsamp - start) if nsamp <= 0 else min(nsamp, f.nsamp - start)
        m = bf.block_multiple
        block = max(m, block // m * m)
        n = n // m * m
        nout = n // (nup * tavg)
        ff = fine_freqs(h, nup, "shifted").reshape(-1, favg).mean(1) / 1e6
        tsamp = nup * tavg * h.tstep
        outs = []
        writers = []
        for b, name in enumerate(names):
            p = Path(f"{out_prefix}_{name}.f16")
            meta = dict(
                source_file=Path(path).name, beam=name, direction_enu=[float(v) for v in dirs[b]], nup=nup, tavg=tavg,
                favg=favg, engine=bf.name, tstart_unix=h.tstart + (start + (nup * tavg - 1) / 2.0) * h.tstep,
                chan_bw_mhz=h.chan_bw / nup * favg / 1e6,
            )  # fmt: skip
            writers.append(RawWriter(p, ff, nout, tsamp, meta=meta))
            outs.append(p)
        buf = np.empty(block * h.sample_bytes, np.uint8)
        k = 0
        for t0 in range(start, start + n, block):
            nb = min(block, start + n - t0)
            raw = f.read(t0, nb, buf)
            P: Any = bf.form(raw)
            P = P.get() if hasattr(P, "get") else P
            for b, w in enumerate(writers):
                w.write(k, P[b].T)
            k += P.shape[1]
        for w in writers:
            w.close()
    log.info("beamformed %d beams x %.2f s in %.1f s (%s)", len(names), n * h.tstep, time.time() - T0, bf.name)
    return outs
