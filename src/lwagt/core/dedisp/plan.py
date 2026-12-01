"""DM / decimation / boxcar-width plans.

The recommended plan is *smearing-aware* (preset ``"sm_b1.2_g1_w1_e0.4"``):

* DM step: ``step(DM) = 2 beta * hypot(d * tsamp, t_chan(DM), w_min) / k_band`` where ``k_band`` is
  the dispersion sweep across the band per DM unit and ``t_chan`` the intra-channel smearing. The
  delay error across the band caused by the DM grid is then at most ``beta`` times the effective
  (sampled, smeared) pulse width.
* Decimation: ``d`` = largest power of two with ``2 d tsamp <= gamma * hypot(t_chan(DM), w_min)``,
  so the time resolution follows the smearing.
* Widths: log-spaced boxcars ``1, 2, 3, 4, 6, 8, 11, 16, ...`` up to ``ceil(w_max / (d tsamp))``
  decimated samples.
* ``eps``: tolerance of the subband approximation in the 3-stage dedispersion (stages A and B),
  in samples (see :mod:`lwagt.core.dedisp.subband`).

Preset names follow ``sm_b<beta>_g<gamma>_w<w_min in ms>_e<eps>``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .physics import band_delay_per_dm, intra_channel_smearing

__all__ = [
    "DEFAULT_TM_BRANCHES",
    "LOG_WIDTHS",
    "RECOMMENDED_PRESET",
    "DMPlan",
    "Segment",
    "UpchannelBranch",
    "log_widths",
    "make_plan",
    "parse_preset",
]

#: Base sequence of log-spaced boxcar widths (samples).
LOG_WIDTHS: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256)

#: Recommended plan (validated on injections and four pulsars).
RECOMMENDED_PRESET = "sm_b1.2_g1_w1_e0.4"

#: Largest decimation the GPU engine supports.
MAX_DECIMATION = 16


def log_widths(nmax: int, base: Sequence[int] = LOG_WIDTHS) -> list[int]:
    """Log-spaced boxcar widths (samples) below ``nmax``, plus ``nmax`` itself."""
    w = [int(x) for x in base if x < nmax] + [int(nmax)]
    return sorted(set(w))


@dataclass
class Segment:
    """DM trials searched at one decimation.

    Attributes
    ----------
    d
        Decimation factor (power of two) applied to the native time resolution.
    dm_lo, dm_hi
        DM range covered by this segment.
    dms
        Trial DMs (pc cm^-3), ascending.
    widths
        Boxcar widths in decimated samples.
    """

    d: int
    dm_lo: float
    dm_hi: float
    dms: NDArray[np.float64]
    widths: list[int]

    @property
    def ndm(self) -> int:
        """Number of DM trials."""
        return len(self.dms)


@dataclass
class DMPlan:
    """A complete search plan: segments plus the subband tolerance ``eps``.

    Attributes
    ----------
    segments
        One :class:`Segment` per (decimation, DM range); DMs are disjoint and ascending.
    eps
        Subband tolerance (samples) of the 3-stage dedispersion.
    tsamp
        Native sampling time (s).
    preset
        Name of the preset the plan was made from (informational).
    """

    segments: list[Segment]
    eps: float = 0.4
    tsamp: float = 0.0
    preset: str = ""
    params: dict = field(default_factory=dict)

    @property
    def ntrials(self) -> int:
        """Total number of DM trials."""
        return int(sum(s.ndm for s in self.segments))

    @property
    def levels(self) -> list[int]:
        """Sorted decimation factors used by the plan."""
        return sorted({s.d for s in self.segments})

    @property
    def all_dms(self) -> NDArray[np.float64]:
        """All trial DMs (concatenated in segment order)."""
        if not self.segments:
            return np.zeros(0)
        return np.concatenate([s.dms for s in self.segments])

    def dm_samples(self, nt: int) -> float:
        """Number of (DM trial, decimated sample) pairs for ``nt`` native samples (cost proxy)."""
        return float(sum(s.ndm * nt / s.d for s in self.segments))

    def describe(self) -> str:
        """Multi-line human-readable summary."""
        lines = [f"plan {self.preset or '(custom)'}: {self.ntrials} DM trials, eps {self.eps}"]
        for s in self.segments:
            lines.append(f"  d={s.d:<3d} DM {s.dm_lo:9.3f} - {s.dm_hi:9.3f}  ndm={s.ndm:6d}  widths={s.widths}")
        return "\n".join(lines)


_PRESET_RE = re.compile(r"^sm(_[bgwer][0-9.eE+-]+)*$")


def parse_preset(name: str) -> dict[str, float]:
    """Parse ``sm_b<beta>_g<gamma>_w<wmin_ms>_e<eps>`` into keyword arguments of :func:`make_plan`."""
    if not _PRESET_RE.match(name):
        raise ValueError(f"unknown plan preset {name!r} (expected e.g. {RECOMMENDED_PRESET!r})")
    parts = {p[0]: float(p[1:]) for p in name.split("_")[1:]}
    out = dict(
        beta=parts.get("b", 1.0),
        gamma=parts.get("g", 1.0),
        wmin=parts.get("w", 1.0) * 1e-3,
        eps=parts.get("e", 0.35),
    )
    if "r" in parts:
        out["wratio"] = parts["r"]
    return out


def _widths(nw: int, wratio: Optional[float]) -> list[int]:
    if not wratio:
        return log_widths(nw)
    w = [1]
    while w[-1] < nw:
        w.append(max(w[-1] + 1, int(round(w[-1] * wratio))))
    w[-1] = min(w[-1], nw)
    return sorted(set(w))


def make_plan(
    freqs_mhz: ArrayLike,
    tsamp: float,
    dm_max: float = 1000.0,
    dm_min: float = 0.0,
    preset: str = RECOMMENDED_PRESET,
    *,
    wmax: float = 0.1,
    chan_bw_mhz: Optional[float] = None,
    smear_ref_mhz: Optional[float] = None,
    max_decimation: int = MAX_DECIMATION,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    wmin: Optional[float] = None,
    eps: Optional[float] = None,
    wratio: Optional[float] = None,
) -> DMPlan:
    """Build a smearing-aware DM plan for a band.

    Parameters
    ----------
    freqs_mhz
        Channel frequencies (MHz), any order.
    tsamp
        Native sampling time (s).
    dm_max, dm_min
        DM range (pc cm^-3). Trials below ``dm_min`` are dropped.
    preset
        Preset name (``sm_b<beta>_g<gamma>_w<wmin_ms>_e<eps>``); explicit keyword arguments override it.
    wmax
        Largest boxcar width (s).
    chan_bw_mhz
        Channel width used for the smearing term; default: median spacing of ``freqs_mhz``.
    smear_ref_mhz
        Frequency at which the smearing is evaluated; default: band centre.
    max_decimation
        Upper limit on the decimation factor (the GPU engine supports up to 16).
    beta, gamma, wmin, eps, wratio
        Override the preset parameters (``wmin`` in s; ``wratio``: geometric width ratio instead of
        the default log-width table).

    Returns
    -------
    DMPlan
    """
    p: dict = parse_preset(preset)
    for k, v in dict(beta=beta, gamma=gamma, wmin=wmin, eps=eps, wratio=wratio).items():
        if v is not None:
            p[k] = v
    f = np.asarray(freqs_mhz, np.float64)
    if f.size < 2:
        raise ValueError("need at least two channels")
    if chan_bw_mhz is None:
        chan_bw_mhz = float(np.median(np.abs(np.diff(np.sort(f)))))
    if smear_ref_mhz is None:
        smear_ref_mhz = 0.5 * float(f.min() + f.max())
    if max_decimation > MAX_DECIMATION or max_decimation < 1 or (max_decimation & (max_decimation - 1)):
        raise ValueError(f"max_decimation must be a power of two <= {MAX_DECIMATION}")
    kb = band_delay_per_dm(f)
    beta_, gamma_, wmin_ = float(p["beta"]), float(p["gamma"]), float(p["wmin"])

    def tchan(dm: float) -> float:
        return intra_channel_smearing(dm, chan_bw_mhz, smear_ref_mhz)

    raw: list[dict] = []
    dm = 0.0
    while dm < dm_max:
        d = 1
        while d * 2 <= max_decimation and 2 * d * tsamp <= gamma_ * math.hypot(tchan(dm), wmin_):
            d *= 2
        if not raw or raw[-1]["d"] != d:
            raw.append(dict(d=d, dm_lo=dm, dms=[]))
        raw[-1]["dms"].append(dm)
        dm += 2 * beta_ * math.hypot(d * tsamp, tchan(dm), wmin_) / kb
    segs: list[Segment] = []
    for i, s in enumerate(raw):
        dm_hi = raw[i + 1]["dm_lo"] if i + 1 < len(raw) else dm_max
        nw = int(math.ceil(wmax / (s["d"] * tsamp)))
        dms = np.asarray(s["dms"], np.float64)
        if dm_min > 0:
            dms = dms[dms >= dm_min - 1e-9]
            if dm_hi <= dm_min or len(dms) < 2:
                continue
        segs.append(
            Segment(d=s["d"], dm_lo=float(s["dm_lo"]), dm_hi=float(dm_hi), dms=dms, widths=_widths(nw, p.get("wratio")))
        )
    return DMPlan(
        segments=segs,
        eps=float(p["eps"]),
        tsamp=float(tsamp),
        preset=preset,
        params=dict(p, chan_bw_mhz=chan_bw_mhz, smear_ref_mhz=smear_ref_mhz, dm_max=dm_max, dm_min=dm_min, wmax=wmax),
    )


@dataclass(frozen=True)
class UpchannelBranch:
    """One up-channelisation branch of a multi-branch search (design hook, not used by the engine yet).

    The time-machine search will form beams from the same coarse-channel voltages twice, with
    different numbers of fine channels per coarse channel, and search each branch over its own DM
    range: finer channels reduce intra-channel smearing at high DM (at the cost of time resolution).
    Each branch gets an ordinary plan, ``make_plan(branch_freqs, branch_tsamp, dm_max=b.dm_hi,
    dm_min=b.dm_lo)``, and the candidate tables are concatenated before clustering.

    Attributes
    ----------
    nfine
        Fine channels per coarse channel.
    dm_lo, dm_hi
        DM range searched with this branch.
    """

    nfine: int
    dm_lo: float
    dm_hi: float


#: Planned time-machine branches: N = 32 below DM ~200 and N = 128 above (N = 128 gains 16-55 % S/N at
#: DM 1000 for narrow pulses). The split DM is a tunable, not a validated constant.
DEFAULT_TM_BRANCHES: tuple[UpchannelBranch, ...] = (
    UpchannelBranch(nfine=32, dm_lo=0.0, dm_hi=200.0),
    UpchannelBranch(nfine=128, dm_lo=200.0, dm_hi=1000.0),
)
