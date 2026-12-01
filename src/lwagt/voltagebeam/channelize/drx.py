"""Channelise raw DRX voltage beams into total-intensity filterbanks (GPU with CuPy, or NumPy).

Per tuning, both polarisations are cut into non-overlapping blocks of ``N`` complex samples and
Fourier transformed (complex-to-complex, no window), and Stokes I = |X|^2 + |Y|^2 is formed. Channels
are fftshifted, so channel ``k`` of a tuning with centre frequency ``f_c`` sits at
``f_c + (k - N // 2) * srate / N`` (ascending). Work is done per sub-integration of ``nsblk`` spectra.

Outputs (any combination):

* a decimated fp16 filterbank in the core raw format (``<prefix>_t<tuning>.f16`` + ``.json``),
  averaged over ``fdec`` channels and ``tdec`` spectra and divided by ``N`` (fp16-safe values);
* an 8-bit PSRFITS search-mode file per tuning (per sub-integration and channel min/max
  quantisation, :func:`lwagt.voltagebeam.io.psrfits.quantise_8bit`).

Frames are placed by time tag into a ring of sub-integrations per stream (missing frames stay 0,
late frames are counted and dropped), so out-of-order and missing packets are handled.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ...core.io.raw import RawWriter
from ..io.drx import DRX_PAYLOAD, DRX_SYNC, DRXFile, parse_drx_headers, stream_index, unpack_ci4_lut
from ..io.psrfits import PsrfitsWriter, quantise_8bit

log = logging.getLogger(__name__)

__all__ = ["ChannelizeConfig", "ChannelizeResult", "channel_freqs", "channelize_drx", "stokes_i_spectra"]


def channel_freqs(nfft: int, srate_hz: float, fctr_hz: float) -> NDArray[np.float64]:
    """Centre frequencies (MHz, ascending) of the fftshifted channels of one tuning."""
    return np.asarray((fctr_hz + (np.arange(nfft) - nfft // 2) * (srate_hz / nfft)) / 1e6, np.float64)


def stokes_i_spectra(x: Any, y: Any, nfft: int) -> Any:
    """Reference channeliser: Stokes I (nspec, nfft) float32 of two complex streams, fftshifted.

    ``x`` and ``y`` are NumPy or CuPy complex arrays of equal length (a multiple of ``nfft``).
    """
    xp = np if isinstance(x, np.ndarray) else __import__("cupy")
    X = xp.fft.fft(xp.asarray(x).reshape(-1, nfft), axis=1)
    Y = xp.fft.fft(xp.asarray(y).reshape(-1, nfft), axis=1)
    p = (X.real**2 + X.imag**2 + Y.real**2 + Y.imag**2).astype(xp.float32)
    return xp.roll(p, nfft // 2, axis=1)


@dataclass
class ChannelizeConfig:
    """Parameters of :func:`channelize_drx`.

    Attributes
    ----------
    nfft
        FFT length N (channels per tuning). ``N * nsblk`` must be a multiple of 4096 (one DRX frame).
        Prefer 2,3,5,7-smooth lengths (:func:`~lwagt.voltagebeam.channelize.fftlen.smooth_fft_length`).
    nsblk
        Spectra per sub-integration.
    tunings
        Tunings to process.
    fdec, tdec
        Channel and time decimation of the filterbank output.
    batch
        Spectra per FFT batch (bounds the temporary memory).
    chunk_frames
        Frames per file read (default ``max(256, 4 * frames per stream per sub-integration)`` capped at 16384).
    margin
        Frames per stream that must have arrived beyond a sub-integration before it is processed
        (tolerance for out-of-order frames).
    partial
        ``"drop"`` (default) or ``"pad"`` (zero-pad) the final incomplete sub-integration.
    max_subints
        Stop after this many sub-integrations (0 = all).
    """

    nfft: int
    nsblk: int = 4096
    tunings: tuple[int, ...] = (1, 2)
    fdec: int = 8
    tdec: int = 4
    batch: int = 512
    chunk_frames: int = 0
    margin: int = 64
    partial: str = "drop"
    max_subints: int = 0


@dataclass
class ChannelizeResult:
    """Summary of a :func:`channelize_drx` run."""

    nsub: int
    tbin: float
    srate: float
    freqs_mhz: dict[int, NDArray[np.float64]]
    start_unix: float
    outputs: list[Path] = field(default_factory=list)
    late_frames: int = 0
    bad_frames: int = 0
    missing_frac: list[list[float]] = field(default_factory=list)
    timers: dict[str, float] = field(default_factory=dict)


def _xp(backend: str) -> Any:
    if backend == "auto":
        from ...core.gpu import gpu_available

        backend = "gpu" if gpu_available() else "numpy"
    if backend == "gpu":
        import cupy

        return cupy
    if backend == "numpy":
        return np
    raise ValueError(f"unknown backend {backend!r}")


class _Ring:
    """Frame slots of ``nring`` sub-integrations for the four streams (on the device of ``xp``)."""

    def __init__(self, xp: Any, fps: int, nring: int) -> None:
        self.xp, self.fps, self.nslot = xp, fps, fps * nring
        self.data = xp.zeros((4, self.nslot, DRX_PAYLOAD), xp.uint8)
        self.filled = xp.zeros((4, self.nslot), xp.bool_)
        self.base = 0  # absolute frame slot of slot 0
        self.hi = -1  # highest slot written (relative to base)
        self.late = 0
        self.bad = 0
        self.ahead = 0

    def place(self, frames: NDArray[np.uint8], t0: int, tstep: int) -> None:
        h = parse_drx_headers(frames)
        rel = h["rel"] - t0
        good = (h["sync"] == DRX_SYNC) & (h["tuning"] >= 1) & (h["tuning"] <= 2) & (rel >= 0) & (rel % tstep == 0)
        self.bad += int((~good).sum())
        sl = np.where(good, rel // max(tstep, 1) - self.base, -1)
        late = good & (sl < 0)
        ahead = good & (sl >= self.nslot)
        self.late += int(late.sum())
        self.ahead += int(ahead.sum())
        ok = good & ~late & ~ahead
        if not ok.any():
            return
        s = stream_index(h["tuning"][ok], h["pol"][ok])
        sl = sl[ok]
        xp = self.xp
        payload = xp.asarray(np.ascontiguousarray(frames[ok, 32:]))
        si, li = xp.asarray(s), xp.asarray(sl)
        self.data[si, li] = payload
        self.filled[si, li] = True
        self.hi = max(self.hi, int(sl.max()))

    def shift(self) -> None:
        f = self.fps
        self.data[:, :-f] = self.data[:, f:].copy()
        self.data[:, -f:] = 0
        self.filled[:, :-f] = self.filled[:, f:].copy()
        self.filled[:, -f:] = False
        self.base += f
        self.hi -= f


def _reader(drx: DRXFile, chunk: int, q: queue.Queue, stop: threading.Event) -> None:
    try:
        for c in drx.iter_chunks(chunk):
            if stop.is_set():
                break
            q.put(c)
    finally:
        q.put(None)


def channelize_drx(
    path: Union[str, os.PathLike],
    cfg: ChannelizeConfig,
    fb_prefix: Optional[Union[str, os.PathLike]] = None,
    psrfits_prefix: Optional[Union[str, os.PathLike]] = None,
    *,
    ra_deg: float = 0.0,
    dec_deg: float = 0.0,
    source: str = "unknown",
    backend: str = "auto",
    device: int = 0,
) -> ChannelizeResult:
    """Channelise a raw DRX file.

    Parameters
    ----------
    path
        DRX file (opened read-only).
    cfg
        :class:`ChannelizeConfig`.
    fb_prefix
        Write ``<fb_prefix>_t<tuning>.f16`` filterbanks (core raw format, rows in descending frequency).
    psrfits_prefix
        Write ``<psrfits_prefix>_t<tuning>.fits`` (8-bit PSRFITS search mode).
    ra_deg, dec_deg, source
        Pointing and source name for the PSRFITS header and the raw-format sidecar.
    backend
        ``"gpu"`` (CuPy + cuFFT), ``"numpy"`` or ``"auto"``.
    device
        CUDA device (GPU backend).

    Returns
    -------
    ChannelizeResult
    """
    xp = _xp(backend)
    if xp is not np:
        xp.cuda.Device(device).use()
    N, NS = int(cfg.nfft), int(cfg.nsblk)
    if (N * NS) % DRX_PAYLOAD:
        raise ValueError("nfft * nsblk must be a multiple of 4096 (one DRX frame)")
    if NS % cfg.tdec or cfg.batch % cfg.tdec:
        raise ValueError("nsblk and batch must be multiples of tdec")
    T0 = time.time()
    drx = DRXFile.open(path)
    try:
        tunings = [t for t in cfg.tunings if t in drx.tunings]
        if not tunings:
            raise ValueError(f"{path}: none of the tunings {cfg.tunings} present")
        fps = N * NS // DRX_PAYLOAD  # frames per stream per sub-integration
        nfr = drx.frames_per_stream
        nsub = nfr // fps if cfg.partial == "drop" else -(-nfr // fps)
        if cfg.max_subints > 0:
            nsub = min(nsub, cfg.max_subints)
        if nsub <= 0:
            raise ValueError(f"{path}: shorter than one sub-integration ({nfr} frames per stream, need {fps})")
        tbin = N / drx.srate
        freqs = {t: channel_freqs(N, drx.srate, drx.freq_hz[t]) for t in tunings}
        res = ChannelizeResult(nsub=nsub, tbin=tbin, srate=drx.srate, freqs_mhz=freqs, start_unix=drx.start_unix)
        chunk = cfg.chunk_frames or int(min(16384, max(256, 4 * fps)))
        per_stream = -(-chunk // max(len(drx.streams), 1))
        nring = 2 + -(-(per_stream + cfg.margin) // fps)
        ring = _Ring(xp, fps, nring)
        lut = xp.asarray(unpack_ci4_lut())
        nco, nto = N // cfg.fdec, NS // cfg.tdec
        fbw: dict[int, RawWriter] = {}
        pfw: dict[int, PsrfitsWriter] = {}
        for t in tunings:
            if fb_prefix is not None:
                fd = freqs[t][: nco * cfg.fdec].reshape(nco, cfg.fdec).mean(1)
                p = Path(f"{fb_prefix}_t{t}.f16")
                meta = dict(
                    source_file=Path(path).name, nfft=N, fdec=cfg.fdec, tdec=cfg.tdec, tuning=t, source=source,
                    ra_deg=ra_deg, dec_deg=dec_deg, tstart_unix=drx.start_unix,
                    tstart_mjd=40587.0 + drx.start_unix / 86400.0, chan_bw_mhz=drx.srate / N * cfg.fdec / 1e6,
                )  # fmt: skip
                fbw[t] = RawWriter(p, fd, nsub * nto, tbin * cfg.tdec, scale=None, meta=meta)
                res.outputs.append(p)
            if psrfits_prefix is not None:
                p = Path(f"{psrfits_prefix}_t{t}.fits")
                pfw[t] = PsrfitsWriter(p, freqs[t], NS, tbin, drx.start_unix, ra_deg, dec_deg, source, nrows=nsub)
                res.outputs.append(p)
        tim = dict(read_wait=0.0, place=0.0, fft=0.0, post=0.0)
        norm = 1.0 / (cfg.fdec * cfg.tdec * N)

        def process(k: int) -> None:
            ta = time.time()
            miss = 1.0 - ring.filled[:, :fps].mean(axis=1)
            res.missing_frac.append([float(v) for v in (miss.get() if xp is not np else miss)])
            for t in tunings:
                sx, sy = stream_index(t, 0), stream_index(t, 1)
                S = xp.empty((NS, N), xp.float32)
                for j in range(0, NS, cfg.batch):
                    b = min(cfg.batch, NS - j)
                    zx = lut[ring.data[sx, :fps].reshape(-1)[j * N : (j + b) * N]]
                    zy = lut[ring.data[sy, :fps].reshape(-1)[j * N : (j + b) * N]]
                    S[j : j + b] = stokes_i_spectra(zx, zy, N)
                if xp is not np:
                    xp.cuda.Device().synchronize()
                tb = time.time()
                tim["fft"] += tb - ta
                if t in pfw:
                    codes, offs, scl = quantise_8bit(S)
                    if xp is not np:
                        codes, offs, scl = codes.get(), offs.get(), scl.get()
                    pfw[t].write(codes, offs, scl)
                if t in fbw:
                    x = S[:, : nco * cfg.fdec].reshape(NS, nco, cfg.fdec).sum(2).reshape(nto, cfg.tdec, nco).sum(1)
                    blk = (x.T * norm).astype(xp.float32)
                    fbw[t].write(k * nto, blk.get() if xp is not np else blk)
                tim["post"] += time.time() - tb
                ta = time.time()

        rq: queue.Queue = queue.Queue(maxsize=3)
        stop = threading.Event()
        th = threading.Thread(target=_reader, args=(drx, chunk, rq, stop), daemon=True)
        th.start()
        k, eof = 0, False
        while k < nsub:
            tw = time.time()
            item = rq.get() if not eof else None
            tim["read_wait"] += time.time() - tw
            if item is None:
                eof = True
            else:
                tp = time.time()
                ring.place(item, drx.t0, drx.tstep)
                tim["place"] += time.time() - tp
            while k < nsub and (eof or ring.hi >= fps + cfg.margin):
                process(k)
                k += 1
                ring.shift()
                if k % 50 == 0:
                    log.info("sub-integration %d/%d (%.1f s)", k, nsub, time.time() - T0)
        stop.set()
        while not eof and rq.get() is not None:  # let the reader finish before the file is closed
            pass
        th.join()
        res.late_frames, res.bad_frames = ring.late, ring.bad
        for w in fbw.values():
            w.close()
        for pw in pfw.values():
            pw.close()
    finally:
        drx.close()
    tim["wall"] = time.time() - T0
    res.timers = tim
    log.info(
        "channelised %d sub-integrations (%.1f s of data) in %.1f s; late %d, bad %d frames",
        res.nsub, res.nsub * NS * tbin, tim["wall"], res.late_frames, res.bad_frames,
    )  # fmt: skip
    return res
