"""Configuration of the RFI excision chain (:func:`lwagt.core.rfi.clean`)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

__all__ = ["PRESETS", "RFIConfig", "preset"]


@dataclass(frozen=True)
class RFIConfig:
    """Parameters of the RFI chain (defaults = recommended ``"frb"`` preset).

    Attributes
    ----------
    kind
        Data model: ``"power"`` (Gamma(d) distributed, e.g. Stokes I), ``"amplitude"`` (chi_2d, |V|),
        ``"gauss"`` or ``"auto"`` (decided per window from the skewness of the block statistics).
    block
        Samples per statistics block (multiple of 256, <= 4096).
    min_valid
        Blocks with fewer valid (non-zero) samples than this fraction are flagged.
    chan, chan_thr, chan_mean_min, bp_width
        Static channel flags: robust-z of log-mean / log(std/mean) / spectral-kurtosis residuals against a
        running median across ``bp_width`` channels (and the mod-``fine_period`` scalloping pattern) above
        ``chan_thr``; the log-mean residual must also exceed ``chan_mean_min``.
    fine_period
        Period (channels) of the channel-response pattern removed from the per-channel statistics
        (fine channels per coarse channel; 0 disables).
    iqrm, iqrm_radius, iqrm_thr
        IQRM (Morello et al. 2022) on the per-channel log std, lag radius as a fraction of nchan.
    chan_frac
        A channel is dropped when more than this fraction of its blocks is flagged.
    tv, sk_thr, blk_thr, bb_frac, bb_gain_thr
        Time-variable (channel x block) flags: generalised spectral kurtosis (Nita & Gary 2010) beyond
        ``sk_thr`` theoretical sigma; block mean / std robust-z beyond ``blk_thr``; blocks flagged in more
        than ``bb_frac`` of the channels or with a broadband gain jump beyond ``bb_gain_thr`` are dropped.
    samp_p
        Per-sample false-clip probability of the distribution-aware sample clip (0 = off).
    sumthr, st_res, st_chi1, st_rho, st_mmax, st_dilate
        SumThreshold (Offringa et al. 2010) on down-sampled z grids of (channels, samples) cells.
    dm0, dm0_thr, dm0_scales, dm0_dilate
        Multi-scale robust-z clipping of the DM-0 series (broadband bursts) and mask dilation.
    dm0_protect, dm0_protect_dm, dm0_protect_ratio
        Dispersion-aware DM-0 clipping: un-flag DM-0 hits that are brighter when dedispersed to a small
        trial DM (<= ``dm0_protect_dm``) by more than ``dm0_protect_ratio`` (bright low-DM pulsars).
    zerodm
        Subtract the channel mean of every sample (Eatough et al. 2009).
    recenter, recenter_block
        Re-centre the unflagged normalised samples per (channel, block) so flagged samples (0) sit at the
        local mean (otherwise mask patterns x small offsets create dispersed false candidates).
    """

    kind: str = "auto"
    block: int = 1024
    min_valid: float = 0.5
    chan: bool = True
    chan_thr: float = 6.0
    chan_mean_min: float = 0.05
    bp_width: int = 97
    fine_period: int = 32
    iqrm: bool = True
    iqrm_radius: float = 0.1
    iqrm_thr: float = 3.0
    chan_frac: float = 0.3
    tv: bool = True
    sk_thr: float = 6.0
    blk_thr: float = 8.0
    bb_frac: float = 0.25
    bb_gain_thr: float = 8.0
    samp_p: float = 1e-9
    sumthr: bool = True
    st_res: tuple = ((1, 128), (32, 8))
    st_chi1: float = 7.0
    st_rho: float = 1.5
    st_mmax: int = 64
    st_dilate: int = 1
    dm0: bool = True
    dm0_thr: float = 6.0
    dm0_scales: tuple = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    dm0_dilate: int = 4
    dm0_protect: bool = True
    dm0_protect_dm: float = 40.0
    dm0_protect_ratio: float = 1.15
    zerodm: bool = False
    recenter: bool = True
    recenter_block: int = 1024

    def with_(self, **kw: Any) -> RFIConfig:
        """Copy with some fields replaced."""
        return replace(self, **kw)


PRESETS: dict[str, dict[str, Any]] = {
    "frb": {},
    "frb_zdm": dict(zerodm=True),
    "chan": dict(sumthr=False, dm0=False),
    "chan_dm0": dict(sumthr=False),
    "pulsar": dict(dm0_thr=8.0),
    "none": dict(chan=False, iqrm=False, tv=False, samp_p=0.0, sumthr=False, dm0=False, zerodm=False),
}


def preset(name: str, **kw: Any) -> RFIConfig:
    """Configuration of a named preset (``frb``, ``frb_zdm``, ``chan``, ``chan_dm0``, ``pulsar``, ``none``)."""
    if name not in PRESETS:
        raise ValueError(f"unknown RFI preset {name!r}; choose from {sorted(PRESETS)}")
    d = dict(PRESETS[name])
    d.update(kw)
    return RFIConfig(**d)
