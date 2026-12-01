"""Test helpers (importable because pytest puts tests/ on sys.path via conftest.py)."""

from __future__ import annotations

import numpy as np


def match(clusters, pulse, tol_t=0.15, tol_dm_frac=0.1):
    """Highest-S/N cluster consistent with an injected pulse (box centre vs pulse centre)."""
    tc = pulse.t0 + pulse.width / 2
    ok = (np.abs(clusters["time"] - tc) < tol_t) & (np.abs(clusters["dm"] - pulse.dm) < tol_dm_frac * pulse.dm + 1.0)
    return clusters[ok][0] if ok.any() else None
