"""Raw DRX voltage-beam files (read-only).

A DRX file is a sequence of 4128-byte frames: a 32-byte big-endian header and 4096 complex samples of
4+4 bits (two's complement, I in the high nibble, Q in the low nibble). Each frame belongs to one
*stream* = (tuning 1 or 2, polarisation X or Y), identified by the ID byte. Header fields used here:

======  =====  ==============================================================
bytes   type   meaning
======  =====  ==============================================================
0-3     u32    sync word ``0xDEC0DE5C``
4       u8     ID: bits 0-2 beam, bits 3-5 tuning, bit 7 polarisation
12-13   u16    decimation factor (sample rate = 196 MHz / decimation)
14-15   u16    time offset (ticks)
16-23   u64    time tag (ticks of 196 MHz)
24-27   u32    tuning word (centre frequency = word / 2**32 * 196 MHz)
======  =====  ==============================================================

Frames are placed by their time tag (``timetag - time_offset``), so missing frames become zeros and
the four streams stay sample-aligned. The data start at the first *complete* frame set (the latest
first time tag of all streams).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "DRX_FRAME_BYTES",
    "DRX_FS_HZ",
    "DRX_HEADER_BYTES",
    "DRX_PAYLOAD",
    "DRX_SYNC",
    "DRXFile",
    "encode_drx_frames",
    "parse_drx_headers",
    "stream_index",
    "unpack_ci4_lut",
]

DRX_FRAME_BYTES = 4128
DRX_HEADER_BYTES = 32
DRX_PAYLOAD = 4096
DRX_SYNC = 0xDEC0DE5C
#: Master clock of the time tags (Hz).
DRX_FS_HZ = 196e6


def stream_index(tuning: Any, pol: Any) -> Any:
    """Stream number ``2 (tuning - 1) + pol`` (0: T1X, 1: T1Y, 2: T2X, 3: T2Y)."""
    return 2 * (tuning - 1) + pol


def parse_drx_headers(frames: NDArray[np.uint8]) -> dict[str, NDArray]:
    """Decode the headers of ``frames`` (n, 4128) uint8 (vectorised, NumPy).

    Returns
    -------
    dict
        ``sync`` (u32), ``beam``, ``tuning``, ``pol`` (int), ``decim``, ``toff`` (int64), ``timetag``
        (int64, raw), ``rel`` (``timetag - toff``), ``tuning_word`` (u32), ``freq_hz`` (float64).
    """
    f = np.asarray(frames, np.uint8).reshape(-1, DRX_FRAME_BYTES)
    h = np.ascontiguousarray(f[:, :DRX_HEADER_BYTES])
    sync = h[:, 0:4].copy().view(">u4").ravel()
    idb = h[:, 4].astype(np.int64)
    dec = h[:, 12:14].copy().view(">u2").ravel().astype(np.int64)
    toff = h[:, 14:16].copy().view(">u2").ravel().astype(np.int64)
    tt = h[:, 16:24].copy().view(">u8").ravel().astype(np.int64)
    tw = h[:, 24:28].copy().view(">u4").ravel()
    return dict(
        sync=sync, beam=idb & 7, tuning=(idb >> 3) & 7, pol=(idb >> 7) & 1, decim=dec, toff=toff,
        timetag=tt, rel=tt - toff, tuning_word=tw, freq_hz=tw.astype(np.float64) / 2.0**32 * DRX_FS_HZ,
    )  # fmt: skip


def unpack_ci4_lut(scale: float = 1.0) -> NDArray[np.complex64]:
    """Look-up table byte -> complex64 for 4+4-bit samples (I in the high nibble, two's complement)."""
    b = np.arange(256, dtype=np.int64)
    re = ((b >> 4) ^ 8) - 8
    im = ((b & 15) ^ 8) - 8
    return ((re + 1j * im) * scale).astype(np.complex64)


@dataclass
class DRXFile:
    """A DRX file opened read-only, described from the headers of its first frames.

    Attributes
    ----------
    path
        File name.
    nframe
        Number of complete frames in the file.
    decim
        Decimation factor; ``srate = 196 MHz / decim``.
    freq_hz
        Centre frequency per tuning ``{1: f1, 2: f2}`` (Hz).
    t0
        Time tag (ticks) of the first complete frame set (sample 0 of every stream).
    t_last
        Time tag of the last complete frame set (from the headers of the last frames).
    streams
        Stream numbers present (see :func:`stream_index`).
    beam
        Beam number.
    """

    path: Path
    nframe: int
    decim: int
    freq_hz: dict[int, float]
    t0: int
    t_last: int
    streams: list[int]
    beam: int
    _fd: int = field(default=-1, repr=False)

    @classmethod
    def open(cls, path: Union[str, os.PathLike], nscan: int = 256) -> DRXFile:
        """Open ``path`` read-only and scan the headers of the first ``nscan`` frames."""
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            nframe = size // DRX_FRAME_BYTES
            n = min(nscan, nframe)
            if n == 0:
                raise ValueError(f"{path}: no complete DRX frame")
            raw = np.frombuffer(os.pread(fd, n * DRX_FRAME_BYTES, 0), np.uint8)
            h = parse_drx_headers(raw)
            if not np.all(h["sync"] == DRX_SYNC):
                raise ValueError(f"{path}: not a frame-aligned DRX file (bad sync word)")
            sid = stream_index(h["tuning"], h["pol"])
            streams = sorted(int(s) for s in np.unique(sid))
            freq = {int(t): float(h["freq_hz"][h["tuning"] == t][0]) for t in np.unique(h["tuning"])}
            t0 = int(max(h["rel"][sid == s].min() for s in streams))
            tail = np.frombuffer(os.pread(fd, n * DRX_FRAME_BYTES, (nframe - n) * DRX_FRAME_BYTES), np.uint8)
            ht = parse_drx_headers(tail)
            ok = ht["sync"] == DRX_SYNC
            sidt = stream_index(ht["tuning"], ht["pol"])
            last = [ht["rel"][ok & (sidt == s)].max() for s in streams if np.any(ok & (sidt == s))]
            t_last = int(min(last)) if len(last) == len(streams) else t0
        except Exception:
            os.close(fd)
            raise
        return cls(Path(path), int(nframe), int(h["decim"][0]), freq, t0, t_last, streams, int(h["beam"][0]), fd)

    @property
    def srate(self) -> float:
        """Complex sample rate per stream (Hz)."""
        return DRX_FS_HZ / self.decim

    @property
    def tstep(self) -> int:
        """Time-tag ticks per frame."""
        return DRX_PAYLOAD * self.decim

    @property
    def tunings(self) -> list[int]:
        """Tunings present (1 and/or 2)."""
        return sorted({s // 2 + 1 for s in self.streams})

    @property
    def start_unix(self) -> float:
        """Unix time of sample 0 (time tags count 196 MHz ticks since the Unix epoch)."""
        return self.t0 / DRX_FS_HZ

    @property
    def frames_per_stream(self) -> int:
        """Frame slots per stream between the first and the last complete frame set."""
        return max(0, (self.t_last - self.t0) // self.tstep + 1)

    def iter_chunks(self, nframes: int = 4096) -> Iterator[NDArray[np.uint8]]:
        """Yield the file sequentially as (n, 4128) uint8 arrays of up to ``nframes`` frames."""
        off = 0
        total = self.nframe * DRX_FRAME_BYTES
        while off < total:
            nb = min(nframes * DRX_FRAME_BYTES, total - off)
            buf = np.empty(nb, np.uint8)
            got = 0
            while got < nb:
                r = os.preadv(self._fd, [memoryview(buf)[got:]], off + got)
                if r <= 0:
                    raise OSError(f"{self.path}: short read at byte {off + got}")
                got += r
            yield buf.reshape(-1, DRX_FRAME_BYTES)
            off += nb

    def close(self) -> None:
        """Close the file descriptor."""
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> DRXFile:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def encode_drx_frames(
    samples: dict[int, ArrayLike],
    freq_hz: dict[int, float],
    decim: int = 10,
    t0: int = 0,
    beam: int = 1,
    drop: ArrayLike = (),
    shuffle_seed: Union[int, None] = None,
) -> NDArray[np.uint8]:
    """Build DRX frames from integer samples (synthetic files for tests and examples).

    Parameters
    ----------
    samples
        ``{stream: complex array}`` with integer real / imaginary parts in [-8, 7]; all streams have the
        same length, a multiple of 4096.
    freq_hz
        Centre frequency per tuning.
    decim
        Decimation factor.
    t0
        Time tag of sample 0.
    beam
        Beam number in the ID byte.
    drop
        Indices (in output order before shuffling) of frames to leave out (missing packets).
    shuffle_seed
        If given, the frame order is randomly permuted within groups of 16 frames (out-of-order arrival).

    Returns
    -------
    numpy.ndarray
        (nframe, 4128) uint8; write with ``frames.tofile(path)``.
    """
    streams = sorted(samples)
    n = len(np.asarray(samples[streams[0]]))
    if n % DRX_PAYLOAD:
        raise ValueError("stream length must be a multiple of 4096")
    nfr = n // DRX_PAYLOAD
    out = np.zeros((nfr, len(streams), DRX_FRAME_BYTES), np.uint8)
    for j, s in enumerate(streams):
        z = np.asarray(samples[s]).reshape(nfr, DRX_PAYLOAD)
        re = np.rint(z.real).astype(np.int64)
        im = np.rint(z.imag).astype(np.int64)
        if re.min() < -8 or re.max() > 7 or im.min() < -8 or im.max() > 7:
            raise ValueError("samples must be integers in [-8, 7]")
        out[:, j, 32:] = ((re & 15) << 4) | (im & 15)
        tun, pol = s // 2 + 1, s % 2
        out[:, j, 0:4] = np.frombuffer(np.array([DRX_SYNC], ">u4").tobytes(), np.uint8)
        out[:, j, 4] = (beam & 7) | (tun << 3) | (pol << 7)
        out[:, j, 12:14] = np.frombuffer(np.array([decim], ">u2").tobytes(), np.uint8)
        tt = t0 + np.arange(nfr, dtype=np.int64) * DRX_PAYLOAD * decim
        out[:, j, 16:24] = tt.astype(">u8").view(np.uint8).reshape(nfr, 8)
        word = int(round(freq_hz[tun] / DRX_FS_HZ * 2.0**32))
        out[:, j, 24:28] = np.frombuffer(np.array([word], ">u4").tobytes(), np.uint8)
    frames = out.reshape(-1, DRX_FRAME_BYTES)
    keep = np.ones(len(frames), bool)
    keep[np.asarray(drop, np.int64)] = False
    frames = frames[keep]
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        perm = np.arange(len(frames))
        for g in range(0, len(frames), 16):
            rng.shuffle(perm[g : g + 16])
        frames = frames[perm]
    return frames
