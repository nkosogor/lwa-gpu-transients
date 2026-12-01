"""Test helpers (importable because pytest puts tests/ on sys.path via conftest.py)."""

from __future__ import annotations

import numpy as np


def match(clusters, pulse, tol_t=0.15, tol_dm_frac=0.1):
    """Highest-S/N cluster consistent with an injected pulse (box centre vs pulse centre)."""
    tc = pulse.t0 + pulse.width / 2
    ok = (np.abs(clusters["time"] - tc) < tol_t) & (np.abs(clusters["dm"] - pulse.dm) < tol_dm_frac * pulse.dm + 1.0)
    return clusters[ok][0] if ok.any() else None


# ---------------------------------------------------------------------------------------------- voltage beams
VB_DECIM = 1960  # 100 kHz complex sample rate: small synthetic DRX files with a long dispersion sweep
VB_NFFT = 64


def make_vb_drx(path, seed=3, amp=2.0, dm=40.0, t0=2.0, nspec=1024 * 12):
    """Write a synthetic DRX file (tuning 1 at 30 MHz, tuning 2 at 40 MHz) with one scattered pulse."""
    from lwagt.core.synth import Pulse
    from lwagt.voltagebeam.io import encode_drx_frames
    from lwagt.voltagebeam.synth import synth_drx_streams

    srate = 196e6 / VB_DECIM
    pulse = Pulse(t0=t0, dm=dm, width=0.01, amp=amp, tau_ref=0.01, f_ref=30.0)
    fc = {1: 30e6, 2: 40e6}
    S = synth_drx_streams(VB_NFFT, nspec, srate, fc, pulse, seed=seed)
    encode_drx_frames(S, fc, decim=VB_DECIM, t0=5 * 10**15).tofile(path)
    return pulse


# ---------------------------------------------------------------------------------------------- time machine
def small_array(nst=24, seed=1, extent=60.0):
    """Random ENU positions (m) of a small array."""
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(-extent, extent, (nst, 2)), rng.uniform(-1, 1, nst)]
