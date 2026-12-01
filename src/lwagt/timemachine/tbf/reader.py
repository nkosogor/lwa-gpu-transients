"""TBF voltage dumps (time machine): header, read-only block reads, 4-bit unpacking and channel labels.

File layout: ``<u4 hsize> <u4 hblock>`` (little-endian), a JSON header of ``hsize`` bytes, and from
byte ``hblock`` the samples as ``(time, coarse channel, stand, polarisation)`` bytes. Each byte is one
complex sample of 4+4 bits, real part in the high nibble, two's complement.

Header keys used: ``nchan``, ``nstand``, ``npol``, ``bw_hz`` (bandwidth of the ``nchan`` coarse
channels), ``sfreq`` (centre of coarse channel 0, Hz), ``seq`` (index of the first sample) and, if
present, ``chan0`` (index of coarse channel 0 in the F-engine).

Timing: the coarse sampling time is ``tstep = nchan / bw_hz`` and the first sample is at
``tstart = seq * tstep`` (Unix seconds). Subbands of one dump are aligned on ``seq``.
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "TBFFile",
    "TBFHeader",
    "align_files",
    "fine_freqs",
    "unpack_ci4",
    "write_tbf",
]


@dataclass
class TBFHeader:
    """Parsed TBF header.

    Attributes
    ----------
    nchan, nstand, npol
        Coarse channels, stands and polarisations per sample.
    bw_hz
        Bandwidth of the ``nchan`` coarse channels (Hz).
    sfreq
        Centre frequency of coarse channel 0 (Hz).
    seq
        Sequence number of the first sample.
    hblock
        Byte offset of the first sample.
    raw
        The full JSON header.
    """

    nchan: int
    nstand: int
    npol: int
    bw_hz: float
    sfreq: float
    seq: int
    hblock: int
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def tstep(self) -> float:
        """Coarse sampling time (s)."""
        return self.nchan / self.bw_hz

    @property
    def tstart(self) -> float:
        """Unix time of the first sample (``seq * tstep``)."""
        return self.seq * self.tstep

    @property
    def chan_bw(self) -> float:
        """Coarse-channel width (Hz)."""
        return self.bw_hz / self.nchan

    @property
    def sample_bytes(self) -> int:
        """Bytes per time sample (all channels, stands, polarisations)."""
        return self.nchan * self.nstand * self.npol

    @property
    def coarse_freqs(self) -> NDArray[np.float64]:
        """Centre frequencies (Hz) of the coarse channels."""
        return np.asarray(self.sfreq + np.arange(self.nchan) * self.chan_bw, np.float64)


@dataclass
class TBFFile:
    """A TBF file opened read-only."""

    path: Path
    header: TBFHeader
    nsamp: int
    _fd: int = field(default=-1, repr=False)

    @classmethod
    def open(cls, path: Union[str, os.PathLike]) -> TBFFile:
        """Open ``path`` read-only and parse its header."""
        fd = os.open(path, os.O_RDONLY)
        try:
            hsize, hblock = struct.unpack("<II", os.pread(fd, 8, 0))
            fsize = os.fstat(fd).st_size
            if not 0 < hsize <= min(hblock, fsize) - 8:
                raise ValueError(f"{path}: invalid TBF header size")
            d = json.loads(os.pread(fd, hsize, 8))
            h = TBFHeader(
                nchan=int(d["nchan"]), nstand=int(d["nstand"]), npol=int(d["npol"]), bw_hz=float(d["bw_hz"]),
                sfreq=float(d["sfreq"]), seq=int(d["seq"]), hblock=int(hblock), raw=d,
            )  # fmt: skip
            if h.nchan <= 0 or h.nstand <= 0 or h.npol <= 0:
                raise ValueError(f"{path}: invalid TBF dimensions")
            nsamp = (fsize - hblock) // h.sample_bytes
        except Exception:
            os.close(fd)
            raise
        return cls(Path(path), h, int(nsamp), fd)

    @property
    def tend(self) -> float:
        """Unix time just after the last sample."""
        return self.header.tstart + self.nsamp * self.header.tstep

    def read(self, t0: int, n: int, out: Union[NDArray[np.uint8], None] = None) -> NDArray[np.uint8]:
        """Samples ``[t0, t0 + n)`` as (n, nchan, nstand, npol) uint8 (packed 4+4 bit)."""
        h = self.header
        if t0 < 0 or t0 + n > self.nsamp:
            raise ValueError(f"samples [{t0}, {t0 + n}) outside the file [0, {self.nsamp})")
        nb = n * h.sample_bytes
        buf = np.empty(nb, np.uint8) if out is None else out.reshape(-1)[:nb]
        mv = memoryview(buf)
        got = 0
        while got < nb:
            r = os.preadv(self._fd, [mv[got:]], h.hblock + t0 * h.sample_bytes + got)
            if r <= 0:
                raise OSError(f"{self.path}: short read")
            got += r
        return buf.reshape(n, h.nchan, h.nstand, h.npol)

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> TBFFile:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def unpack_ci4(raw: Any, scale: float = 1.0, xp: Any = None) -> Any:
    """Unpack 4+4-bit complex samples (real part in the high nibble) to complex64 (NumPy or CuPy).

    ``scale`` multiplies the integer values (e.g. 1/8 to map the 4-bit range to [-1, 1)).
    """
    if xp is None:
        xp = np if isinstance(raw, np.ndarray) else __import__("cupy")
    b = raw.view(xp.int8) if raw.dtype == xp.uint8 else raw
    re = (b >> 4).astype(xp.float32)
    im = ((b << 4).astype(xp.int8) >> 4).astype(xp.float32)
    z = re + 1j * im
    z = z.astype(xp.complex64)
    return z * xp.float32(scale) if scale != 1.0 else z


def fine_freqs(header: TBFHeader, nfine: int, order: str = "shifted") -> NDArray[np.float64]:
    """Frequencies (Hz) of up-channelised fine channels, ``(nchan * nfine,)`` coarse-channel major.

    Fine channel ``k`` of an ``nfine``-point FFT over consecutive coarse samples sits at the coarse
    centre plus ``kk * chan_bw / nfine``.

    Parameters
    ----------
    order
        ``"shifted"`` (fftshifted bins, ``kk = k - nfine // 2``, ascending) or ``"fft"`` (FFT output order,
        ``kk = k`` for ``k < nfine / 2`` else ``k - nfine``).
    """
    k = np.arange(nfine)
    if order == "shifted":
        kk = k - nfine // 2
    elif order == "fft":
        kk = np.where(k < nfine // 2, k, k - nfine) if nfine > 1 else np.zeros(1, np.int64)
    else:
        raise ValueError("order must be 'shifted' or 'fft'")
    return (header.coarse_freqs[:, None] + kk[None, :] * (header.chan_bw / nfine)).reshape(-1)


def align_files(headers: Sequence[TBFHeader], nsamps: Sequence[int]) -> tuple[int, list[int], int]:
    """Common time range of several subband files (aligned on ``seq``).

    Returns
    -------
    (seq0, offsets, n)
        Common first sequence number, the sample offset of ``seq0`` in every file and the number of
        common samples.
    """
    seq0 = max(h.seq for h in headers)
    seq1 = min(h.seq + n for h, n in zip(headers, nsamps))
    return seq0, [seq0 - h.seq for h in headers], max(0, seq1 - seq0)


def write_tbf(
    path: Union[str, os.PathLike], header: dict[str, Any], data: NDArray[np.uint8], hblock: int = 4096
) -> Path:
    """Write a TBF file (synthetic data for tests): JSON ``header`` and packed (t, nchan, nstand, npol) bytes."""
    hj = json.dumps(header).encode()
    if 8 + len(hj) > hblock:
        raise ValueError("header larger than hblock")
    with open(path, "wb") as f:
        f.write(struct.pack("<II", len(hj), hblock))
        f.write(hj)
        f.write(b"\0" * (hblock - 8 - len(hj)))
        f.write(np.ascontiguousarray(data, np.uint8).tobytes())
    return Path(path)
