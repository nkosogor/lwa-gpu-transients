"""Three-stage hierarchical subband dedispersion plan.

Channels are dedispersed in three stages (all integer-sample shift-and-sum):

* **A**: channels -> ``nsub1`` subbands, at ``n1`` *coarse* DMs (group centres ``dmc1``);
* **B**: ``nsub1`` subbands -> ``nsub2`` sub-subbands, at *medium* DMs (groups ``G2`` nested in ``G1``);
* **C**: ``nsub2`` sub-subbands -> every trial DM.

The total delay applied to channel ``c`` for fine DM ``j`` is
``off1[c, g1] + off2[g2][s1(c)] + off3[g2][s2(c), j] == rint(k_c DM_j) - base3[j]`` up to the subband
approximation error, where ``k_c`` is the delay of channel ``c`` per DM unit in samples. Groups are
chosen so that the error of each approximation is at most ``eps`` samples across a subband
(``DM width of a group = 4 eps / k_span``). Output row ``j`` at local index ``t`` is the dedispersed
series at time ``t - base3[j]``.

The number of subbands is chosen by minimising the number of additions per output sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["SubbandPlan"]


def _groups(dms: NDArray[np.float64], width: float, maxn: int = 0) -> tuple[list[NDArray[np.int64]], NDArray]:
    """Greedy windows of sorted ``dms`` with ``max - min <= width`` (and at most ``maxn`` members)."""
    order = np.argsort(dms, kind="stable")
    g: list[NDArray[np.int64]] = []
    i, n = 0, len(dms)
    while i < n:
        j = int(np.searchsorted(dms[order], dms[order[i]] + width, side="right"))
        if maxn > 0:
            j = min(j, i + maxn)
        g.append(order[i:j])
        i = j
    c = np.array([(dms[x].min() + dms[x].max()) / 2 for x in g])
    return g, c


def _subbands(k: NDArray[np.float64], nsub: int) -> tuple[NDArray[np.int64], NDArray[np.float64], float]:
    """Contiguous channel blocks of equal span in ``k``: (boundaries, reference k, max span)."""
    span = k.max() - k.min()
    edges = k.min() + span * np.arange(nsub + 1) / nsub
    sid = np.clip(np.searchsorted(edges, k, side="right") - 1, 0, nsub - 1)
    cnt = np.bincount(sid, minlength=nsub)
    cnt = cnt[cnt > 0]
    seg = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    kmn = np.array([k[seg[i] : seg[i + 1]].min() for i in range(len(cnt))])
    kmx = np.array([k[seg[i] : seg[i + 1]].max() for i in range(len(cnt))])
    return seg, (kmn + kmx) / 2, float((kmx - kmn).max())


@dataclass
class _Choice:
    cost: float
    nsub1: int
    nsub2: int


def choose_nsub(
    nchan: int, ndm: int, dm_range: float, k_span: float, eps1: float, eps2: float, overlap1: float = 0.15
) -> tuple[int, int]:
    """Grid search for (nsub1, nsub2) minimising the additions per output sample.

    ``overlap1`` accounts for stage-A outputs being longer than one chunk (windowed storage).
    """
    best: _Choice | None = None
    for ns2 in range(4, 129):
        for m in range(2, 129):
            ns1 = ns2 * m
            if ns1 > nchan // 4:
                break
            n1 = math.ceil(dm_range / (4 * eps1 * ns1 / k_span)) + 1
            n2 = math.ceil(dm_range / (4 * eps2 * ns2 / k_span)) + n1
            c = nchan * n1 * (1 + overlap1) + ns1 * n2 + ns2 * ndm
            if best is None or c < best.cost:
                best = _Choice(c, ns1, ns2)
    if best is None:
        raise ValueError(f"too few channels ({nchan}) for a 3-stage plan (need >= 32)")
    return best.nsub1, best.nsub2


class SubbandPlan:
    """3-stage subband plan for one DM segment.

    Parameters
    ----------
    k
        Delay per DM unit (samples at the segment's time resolution) of every channel, ascending
        (i.e. channels sorted by descending frequency), ``k[0] == 0``.
    dms
        Trial DMs of the segment.
    eps
        Subband tolerance (samples) for stages A and B.
    nsub1, nsub2
        Number of subbands of stages A and B (0 = choose automatically).
    max_fine
        Cap on the fine DMs per medium group (GPU lane packing; 32 in the recommended setup).
    overlap1
        Relative stage-A output overhead used by the automatic subband choice.
    """

    def __init__(
        self,
        k: ArrayLike,
        dms: ArrayLike,
        eps: float = 0.4,
        nsub1: int = 0,
        nsub2: int = 0,
        max_fine: int = 32,
        overlap1: float = 0.15,
    ) -> None:
        self.k = np.asarray(k, np.float64)
        if np.any(np.diff(self.k) < -1e-9):
            raise ValueError("channels must be sorted by descending frequency (k ascending)")
        self.dms = np.asarray(dms, np.float64)
        self.ndm = len(self.dms)
        self.nchan = len(self.k)
        self.eps = float(eps)
        span = float(self.k.max() - self.k.min())
        dmr = float(self.dms.max() - self.dms.min()) + 1e-9
        if nsub1 <= 0 or nsub2 <= 0:
            nsub1, nsub2 = choose_nsub(self.nchan, self.ndm, dmr, max(span, 1e-12), eps, eps, overlap1)
        seg1, kref1, kspan1 = _subbands(self.k, nsub1)
        self.seg1, self.kref1, self.nsub1 = seg1, kref1, len(seg1) - 1
        sub1_of_chan = np.repeat(np.arange(self.nsub1), np.diff(seg1))
        ddm1 = 4 * eps / max(kspan1, 1e-12)
        G1, dmc1 = _groups(self.dms, ddm1)
        self.G1, self.dmc1, self.ddm1 = G1, dmc1, ddm1
        dc = np.rint(np.outer(self.k, dmc1)).astype(np.int64)  # (nchan, n1)
        base1 = np.stack([dc[seg1[i] : seg1[i + 1]].min(0) for i in range(self.nsub1)])  # (nsub1, n1)
        self.off1 = (dc - base1[sub1_of_chan]).astype(np.int32)
        self.base1 = base1
        # stage B: consecutive blocks of stage-A subbands of equal span in k
        edges = kref1.min() + (kref1.max() - kref1.min() + 1e-9) * np.arange(nsub2 + 1) / nsub2
        sid = np.clip(np.searchsorted(edges, kref1, side="right") - 1, 0, nsub2 - 1)
        cnt = np.bincount(sid, minlength=nsub2)
        cnt = cnt[cnt > 0]
        seg2 = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        self.seg2, self.nsub2 = seg2, len(seg2) - 1
        sub2_of_sub1 = np.repeat(np.arange(self.nsub2), np.diff(seg2))
        self.sub2_of_chan = sub2_of_sub1[sub1_of_chan]
        kmn = np.array([self.k[seg1[seg2[i]] : seg1[seg2[i + 1]]].min() for i in range(self.nsub2)])
        kmx = np.array([self.k[seg1[seg2[i]] : seg1[seg2[i + 1]]].max() for i in range(self.nsub2)])
        kref2 = (kmn + kmx) / 2
        kspan2 = float((kmx - kmn).max())
        self.kref2 = kref2
        self.ddm2 = 4 * eps / max(kspan2, 1e-12)
        self.G2: list[NDArray[np.int64]] = []
        dmc2: list[float] = []
        self.g2_parent: list[int] = []
        self.off2: list[NDArray[np.int32]] = []
        self.off3: list[NDArray[np.int32]] = []
        self.base3 = np.zeros(self.ndm, np.int64)
        self.G2_of_G1: list[list[int]] = []
        for gi, g in enumerate(G1):
            sub, c2 = _groups(self.dms[g], self.ddm2, max_fine)
            ids = []
            for gg, cc in zip(sub, c2):
                fine = g[gg]
                v = base1[:, gi] + np.rint(kref1 * (cc - dmc1[gi])).astype(np.int64)  # (nsub1,)
                b2 = np.array([v[seg2[i] : seg2[i + 1]].min() for i in range(self.nsub2)])
                o2 = (v - b2[sub2_of_sub1]).astype(np.int32)
                u = b2[:, None] + np.rint(np.outer(kref2, self.dms[fine] - cc)).astype(np.int64)  # (nsub2, nf)
                b3 = u.min(0)
                self.base3[fine] = b3
                ids.append(len(self.G2))
                self.G2.append(fine)
                dmc2.append(float(cc))
                self.g2_parent.append(gi)
                self.off2.append(o2)
                self.off3.append((u - b3).astype(np.int32))
            self.G2_of_G1.append(ids)
        self.dmc2 = np.array(dmc2)

    # ---------------------------------------------------------------------------------------- bookkeeping
    def total_delay(self, j_list: ArrayLike, chans: ArrayLike | None = None) -> NDArray[np.int64]:
        """Integer total delay (samples) applied to channel ``c`` for fine DM ``j``, comparable to ``k_c DM_j``."""
        jl = np.atleast_1d(np.asarray(j_list, np.int64))
        ch = np.arange(self.nchan) if chans is None else np.asarray(chans)
        s1 = np.searchsorted(self.seg1, ch, side="right") - 1
        g2_of = np.empty(self.ndm, np.int64)
        pos = np.empty(self.ndm, np.int64)
        for gi, g in enumerate(self.G2):
            g2_of[g] = gi
            pos[g] = np.arange(len(g))
        s2 = self.sub2_of_chan[ch]
        out = np.zeros((len(jl), len(ch)), np.int64)
        for r, j in enumerate(jl):
            g2 = g2_of[j]
            g1 = self.g2_parent[g2]
            out[r] = self.off1[ch, g1] + self.off2[g2][s1] + self.off3[g2][s2, pos[j]] + self.base3[j]
        return out

    def delay_error(self, nsamp: int = 64, seed: int = 0) -> tuple[float, float]:
        """(max, rms) of ``total_delay - k_c DM_j`` over a random subset of DM trials (samples)."""
        rng = np.random.default_rng(seed)
        js = rng.choice(self.ndm, min(nsamp, self.ndm), replace=False)
        e = self.total_delay(js) - np.outer(self.dms[js], self.k)
        return float(np.abs(e).max()), float(np.sqrt(np.mean(e**2)))

    def cost(self) -> dict[str, int]:
        """Additions per output sample of each stage."""
        n1, n2 = len(self.G1), len(self.G2)
        return dict(s1=self.nchan * n1, s2=self.nsub1 * n2, s3=self.nsub2 * self.ndm, n1=n1, n2=n2)

    def describe(self) -> str:
        """One-line summary."""
        c = self.cost()
        tot = c["s1"] + c["s2"] + c["s3"]
        return (
            f"3-stage: ndm={self.ndm} nchan={self.nchan} nsub1={self.nsub1} n1={c['n1']} nsub2={self.nsub2} "
            f"n2={c['n2']} adds/sample={tot:.3g} ({tot / max(self.ndm, 1):.1f} per DM)"
        )
