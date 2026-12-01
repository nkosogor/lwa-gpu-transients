"""Channel-major "raw + JSON" dynamic-spectrum format.

A beam is stored as one flat binary file of shape ``(nchan, nt)`` (row = channel, C order), dtype
float16 (default) or float32, rows sorted by **descending frequency**, plus a JSON sidecar
``<file>.json``. Channel-major storage lets the search read one time block of every channel with a
single strided read, and fp16 halves the I/O.

fp16 has a maximum of 65504, so power data are divided by a per-channel scale (by default the
median of the first block) before storage; ``chan_scale`` and ``offsets`` in the sidecar give the
physical value ``stored * chan_scale + offset``. Searches normalise every channel anyway, so the
scale does not change the result.

JSON keys: ``nchan``, ``nt``, ``dtype``, ``tres`` (s), ``freqs_mhz`` (per row), ``layout``,
``chan_scale``, ``offsets``, optional ``chan_index`` (row -> channel of the source), ``source``,
``freq_start_mhz`` and free-form extras.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["LAYOUT", "RawBeam", "RawWriter", "read_raw", "write_raw"]

LAYOUT = "channel-major (nchan, nt), descending freq"
PathLike = Union[str, os.PathLike]


def _sidecar(path: PathLike) -> Path:
    return Path(str(path) + ".json")


@dataclass
class RawBeam:
    """An opened raw beam (memory-mapped, read-only).

    Attributes
    ----------
    data
        ``numpy.memmap`` of shape (nchan, nt) with the *stored* values.
    meta
        Parsed JSON sidecar.
    """

    data: np.memmap
    meta: dict = field(default_factory=dict)

    @property
    def freqs(self) -> NDArray[np.float64]:
        """Row frequencies (MHz)."""
        return np.asarray(self.meta["freqs_mhz"], np.float64)

    @property
    def tsamp(self) -> float:
        """Sampling time (s)."""
        return float(self.meta["tres"])

    @property
    def nchan(self) -> int:
        return int(self.meta["nchan"])

    @property
    def nt(self) -> int:
        return int(self.meta["nt"])

    def physical(self, t0: int = 0, t1: Optional[int] = None) -> NDArray[np.float32]:
        """Samples ``[t0, t1)`` in physical units (``stored * chan_scale + offset``) as float32."""
        x = np.asarray(self.data[:, t0:t1], np.float32)
        sc = np.asarray(self.meta.get("chan_scale") or np.ones(self.nchan), np.float32)
        off = np.asarray(self.meta.get("offsets") or np.zeros(self.nchan), np.float32)
        return x * sc[:, None] + off[:, None]


def read_raw(path: PathLike) -> RawBeam:
    """Open a raw beam (memory map + sidecar)."""
    meta = json.loads(_sidecar(path).read_text())
    shape = (int(meta["nchan"]), int(meta["nt"]))
    mm = np.memmap(path, dtype=meta.get("dtype", "float16"), mode="r", shape=shape)
    return RawBeam(mm, meta)


def _scale_from(block: NDArray) -> NDArray[np.float32]:
    """Per-row scale keeping fp16 well inside its range: median |x| of the block (1 if 0 / not finite)."""
    s = np.median(np.abs(block.astype(np.float64)), axis=1)
    s[~np.isfinite(s) | (s <= 0)] = 1.0
    return s.astype(np.float32)


class RawWriter:
    """Stream a dynamic spectrum to the raw format in time blocks.

    Parameters
    ----------
    path
        Output file (the sidecar is ``path + ".json"``).
    freqs_mhz
        Frequency of every *input* row (any order; rows are written in descending order).
    nt
        Total number of samples.
    tsamp
        Sampling time (s).
    dtype
        ``"float16"`` or ``"float32"``.
    scale
        ``"auto"`` (per-channel median |x| of the first block written), None (no scaling) or an array.
    meta
        Extra JSON keys.

    Examples
    --------
    >>> with RawWriter("beam.f16", freqs, nt, tsamp) as w:       # doctest: +SKIP
    ...     for t0 in range(0, nt, 4096):
    ...         w.write(t0, block[:, t0:t0 + 4096])
    """

    def __init__(
        self,
        path: PathLike,
        freqs_mhz: ArrayLike,
        nt: int,
        tsamp: float,
        dtype: str = "float16",
        scale: Union[str, ArrayLike, None] = "auto",
        meta: Optional[dict] = None,
    ) -> None:
        if dtype not in ("float16", "float32"):
            raise ValueError("dtype must be float16 or float32")
        f = np.asarray(freqs_mhz, np.float64)
        self.order = np.argsort(-f, kind="stable")
        self.freqs = f[self.order]
        self.path = Path(path)
        self.nt, self.tsamp, self.dtype = int(nt), float(tsamp), dtype
        self.nchan = len(f)
        self._scale_mode = scale
        self.scale: Optional[NDArray[np.float32]] = None
        if scale is not None and not isinstance(scale, str):
            self.scale = np.asarray(scale, np.float32)[self.order]
        self.extra = dict(meta or {})
        self.mm = np.memmap(self.path, dtype=dtype, mode="w+", shape=(self.nchan, self.nt))
        self.sums = np.zeros(self.nchan)

    def write(self, t0: int, block: ArrayLike) -> None:
        """Write samples ``[t0, t0 + block.shape[1])`` of every input row (input row order)."""
        b = np.asarray(block, np.float32)[self.order]
        if self.scale is None and self._scale_mode == "auto":
            self.scale = _scale_from(b)
        if self.scale is not None:
            b = b / self.scale[:, None]
        if self.dtype == "float16":
            b = np.clip(b, -65000, 65000)
        self.sums += b.sum(1, dtype=np.float64)
        self.mm[:, t0 : t0 + b.shape[1]] = b.astype(self.dtype)

    def close(self) -> None:
        """Flush data and write the sidecar."""
        self.mm.flush()
        meta = dict(
            nt=self.nt, nchan=self.nchan, dtype=self.dtype, tres=self.tsamp, layout=LAYOUT,
            freqs_mhz=[float(x) for x in self.freqs], chan_index=[int(x) for x in self.order],
            freq_start_mhz=float(self.freqs.max()) if self.nchan else 0.0,
            chan_scale=[float(x) for x in (self.scale if self.scale is not None else np.ones(self.nchan))],
            offsets=[0.0] * self.nchan, chan_mean=[float(x) for x in self.sums / max(self.nt, 1)],
        )  # fmt: skip
        meta.update(self.extra)
        _sidecar(self.path).write_text(json.dumps(meta))
        del self.mm

    def __enter__(self) -> RawWriter:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def write_raw(
    path: PathLike,
    data: ArrayLike,
    freqs_mhz: ArrayLike,
    tsamp: float,
    dtype: str = "float16",
    scale: Union[str, ArrayLike, None] = "auto",
    meta: Optional[dict] = None,
) -> Path:
    """Write a whole (nchan, nt) array to the raw format; returns the path."""
    x = np.asarray(data)
    with RawWriter(path, freqs_mhz, x.shape[1], tsamp, dtype=dtype, scale=scale, meta=meta) as w:
        w.write(0, x)
    return Path(path)
