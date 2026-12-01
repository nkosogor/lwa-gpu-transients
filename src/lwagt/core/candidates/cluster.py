"""Friends-of-friends clustering of candidates in (time, DM, width).

A single pulse produces candidates in many neighbouring DM trials, samples and widths. They are
merged into one *cluster* per event; the cluster is represented by its highest-S/N member and
records its extent. No top-N cut is applied: every cluster is returned (sorted by S/N).

Linking uses a grid of cells of size (``dt``, ``ddm``, ``dlog2w``); two candidates are friends if
their cells touch (including diagonals). This contains every pair within one linking length in each
coordinate (the classical friends-of-friends criterion with a Chebyshev metric) and may also link
pairs up to two linking lengths apart, i.e. it merges conservatively. It runs in
``O(n log n)`` and never builds an ``O(n^2)`` pair list.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .table import CLUSTER_DTYPE, empty_clusters

__all__ = ["cluster_candidates", "cluster_labels"]


def cluster_labels(
    time: NDArray, dm: NDArray, width: NDArray | None, dt: float, ddm: float, dlog2w: float = 0.0
) -> NDArray[np.int64]:
    """Cluster label of every point (0..ncluster-1) for grid friends-of-friends linking.

    Parameters
    ----------
    time, dm
        Coordinates (s, pc cm^-3).
    width
        Widths (any unit, > 0) or None to ignore the width coordinate.
    dt, ddm
        Linking lengths in time and DM.
    dlog2w
        Linking length in log2(width); 0 ignores widths.
    """
    n = len(time)
    if n == 0:
        return np.zeros(0, np.int64)
    coords = [np.floor(np.asarray(time, np.float64) / dt), np.floor(np.asarray(dm, np.float64) / ddm)]
    if width is not None and dlog2w > 0:
        coords.append(np.floor(np.log2(np.maximum(np.asarray(width, np.float64), 1e-30)) / dlog2w))
    cell = np.stack(coords, 1).astype(np.int64)
    cell -= cell.min(0)
    ucell, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    ext = ucell.max(0) + 3
    # encode cells (offset by 1 so neighbours stay non-negative) into scalar keys
    mult = np.cumprod(np.r_[1, ext[::-1][:-1]])[::-1].astype(np.int64)

    def key(c: NDArray) -> NDArray:
        return ((c + 1) * mult).sum(1)

    keys = key(ucell)
    order = np.argsort(keys)
    skeys = keys[order]
    rows, cols = [], []
    ndim = ucell.shape[1]
    for off in itertools.product((-1, 0, 1), repeat=ndim):
        if all(o == 0 for o in off) or next(o for o in off if o != 0) < 0:
            continue  # each unordered neighbour pair once
        nk = key(ucell + np.asarray(off))
        pos = np.searchsorted(skeys, nk)
        pos = np.minimum(pos, len(skeys) - 1)
        hit = skeys[pos] == nk
        rows.append(np.nonzero(hit)[0])
        cols.append(order[pos[hit]])
    nu = len(ucell)
    if rows:
        r = np.concatenate(rows)
        c = np.concatenate(cols)
    else:
        r = c = np.zeros(0, np.int64)
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(nu, nu))
    _, lab = connected_components(g, directed=False)
    return np.asarray(lab, np.int64)[inv]


def cluster_candidates(
    cands: NDArray,
    dt: float = 0.1,
    ddm: float = 1.0,
    dlog2w: float = 0.0,
) -> NDArray:
    """Merge candidates into clusters (one per event).

    Parameters
    ----------
    cands
        Candidate table (:data:`~lwagt.core.candidates.table.CANDIDATE_DTYPE`).
    dt
        Time linking length (s).
    ddm
        DM linking length (pc cm^-3).
    dlog2w
        Width linking length in log2 units (0 = do not split by width; 1 = a factor two).

    Returns
    -------
    numpy.ndarray
        Cluster table (:data:`~lwagt.core.candidates.table.CLUSTER_DTYPE`) sorted by descending S/N;
        the representative member (time, DM, width, d) is the one with the highest S/N.
    """
    if len(cands) == 0:
        return empty_clusters()
    lab = cluster_labels(cands["time"], cands["dm"], cands["width"], dt, ddm, dlog2w)
    nl = int(lab.max()) + 1
    o = np.lexsort((-cands["snr"].astype(np.float64), lab))
    first = np.r_[0, np.nonzero(np.diff(lab[o]))[0] + 1]
    pk = cands[o[first]]
    out = np.zeros(nl, CLUSTER_DTYPE)
    for k in ("snr", "dm", "sample", "time", "width", "d"):
        out[k] = pk[k]
    out["n"] = np.bincount(lab, minlength=nl)
    for name, col, red in (
        ("dm_min", "dm", np.minimum),
        ("dm_max", "dm", np.maximum),
        ("t_min", "time", np.minimum),
        ("t_max", "time", np.maximum),
        ("w_min", "width", np.minimum),
        ("w_max", "width", np.maximum),
    ):
        v = np.full(nl, np.inf if red is np.minimum else -np.inf)
        red.at(v, lab, cands[col].astype(np.float64))
        out[name] = v
    return out[np.argsort(-out["snr"], kind="stable")]
