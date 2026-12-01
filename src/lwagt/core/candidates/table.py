"""Candidate and cluster tables (NumPy structured arrays).

Conventions
-----------
* ``sample``: native sample index of the boxcar *centre*, at the highest frequency of the band
  (top-of-band arrival time).
* ``time``: ``(sample + 0.5) * tsamp`` (s from the start of the data).
* ``width``: boxcar width in native samples (``width_decimated * d``).
* ``d``: decimation factor at which the candidate was found.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["CANDIDATE_DTYPE", "CLUSTER_DTYPE", "empty_candidates", "empty_clusters"]

CANDIDATE_DTYPE = np.dtype(
    [("snr", "f4"), ("dm", "f4"), ("sample", "i8"), ("time", "f8"), ("width", "i4"), ("d", "i2")]
)

CLUSTER_DTYPE = np.dtype(
    [
        ("snr", "f4"),
        ("dm", "f4"),
        ("sample", "i8"),
        ("time", "f8"),
        ("width", "i4"),
        ("d", "i2"),
        ("n", "i8"),
        ("dm_min", "f4"),
        ("dm_max", "f4"),
        ("t_min", "f8"),
        ("t_max", "f8"),
        ("w_min", "i4"),
        ("w_max", "i4"),
    ]
)


def empty_candidates() -> NDArray:
    """Zero-length candidate table."""
    return np.zeros(0, CANDIDATE_DTYPE)


def empty_clusters() -> NDArray:
    """Zero-length cluster table."""
    return np.zeros(0, CLUSTER_DTYPE)
