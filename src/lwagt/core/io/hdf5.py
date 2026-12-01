"""Reader for OVRO-LWA beam HDF5 files (Stokes-I dynamic spectra) and conversion to the raw format.

Layout read (dataset names are parameters): ``Observation1/Tuning1/I`` of shape (nt, nchan),
``Observation1/Tuning1/freq`` in Hz, and the sampling time in the ``tInt`` attribute of
``Observation1``. Needs ``h5py`` (``pip install lwagt[hdf5]``).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import NDArray

from .raw import RawWriter

log = logging.getLogger(__name__)

__all__ = ["BeamHDF5", "hdf5_to_raw"]

PathLike = Union[str, os.PathLike]


def _h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("reading HDF5 beams needs h5py: pip install 'lwagt[hdf5]'") from exc
    return h5py


class BeamHDF5:
    """Read-only access to a beam HDF5 file, channel-major and sorted by descending frequency.

    Parameters
    ----------
    path
        HDF5 file.
    data_key, freq_key, group, tint_attr
        Dataset / attribute names.

    Examples
    --------
    >>> with BeamHDF5("beam.hdf5") as b:            # doctest: +SKIP
    ...     x = b.read(0, 4096)                      # (nchan, 4096) float32, descending frequency
    """

    def __init__(
        self,
        path: PathLike,
        data_key: str = "Observation1/Tuning1/I",
        freq_key: str = "Observation1/Tuning1/freq",
        group: str = "Observation1",
        tint_attr: str = "tInt",
    ) -> None:
        h5py = _h5py()
        self.path = Path(path)
        self.h = h5py.File(self.path, "r")
        self.dset = self.h[data_key]
        freq_hz = np.asarray(self.h[freq_key][:], np.float64)
        self.order = np.argsort(-freq_hz, kind="stable")
        self.freqs = freq_hz[self.order] / 1e6
        self.tsamp = float(self.h[group].attrs[tint_attr])
        self.nt, self.nchan = (int(x) for x in self.dset.shape)

    def read(self, t0: int, t1: int, chans: Optional[NDArray] = None) -> NDArray[np.float32]:
        """Samples ``[t0, t1)`` as a (nchan, n) float32 array in descending-frequency order.

        ``chans``: optional indices into the sorted channel list.
        """
        t0, t1 = max(0, t0), min(self.nt, t1)
        blk = np.asarray(self.dset[t0:t1, :], np.float32)[:, self.order]
        if chans is not None:
            blk = blk[:, np.asarray(chans)]
        return np.ascontiguousarray(blk.T)

    def close(self) -> None:
        """Close the file."""
        self.h.close()

    def __enter__(self) -> BeamHDF5:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def hdf5_to_raw(src: PathLike, dst: PathLike, dtype: str = "float16", block: int = 16384, **keys: str) -> Path:
    """Convert a beam HDF5 file to the raw format (per-channel scale = median of the first block).

    Reads the file in time order, ``block`` samples at a time (chunked datasets are read sequentially).
    """
    with BeamHDF5(src, **keys) as b:
        first = b.read(0, min(b.nt, block))
        scale = np.median(np.abs(first), axis=1)
        scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
        meta = dict(source=str(Path(src).name))
        # rows are already sorted (descending); RawWriter keeps that order
        with RawWriter(dst, b.freqs, b.nt, b.tsamp, dtype=dtype, scale=scale, meta=meta) as w:
            for t0 in range(0, b.nt, block):
                w.write(t0, b.read(t0, t0 + block))
                log.debug("converted %d / %d samples", min(b.nt, t0 + block), b.nt)
    return Path(dst)
