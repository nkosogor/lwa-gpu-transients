"""Beamformer epilogue levels (NumPy reference) against the core prep pass; k-tiled operand layout."""

import numpy as np
import pytest

from lwagt.core.dedisp import decimate, prep_reference
from lwagt.core.dedisp.reference import _rowstats
from lwagt.timemachine.beamform import LEVELS, levels_reference, to_ktiled


def _power(nbeam=2, nt=2048, nfreq=64, seed=0):
    """Beam-like power: chi^2 (4 dof) noise with channel-dependent gain, a broadband burst and spikes in one channel."""
    rng = np.random.default_rng(seed)
    gain = rng.uniform(0.5, 3.0, (nbeam, 1, nfreq))
    P = rng.chisquare(4, (nbeam, nt, nfreq)) * gain * 5.0
    P[:, 700:704] *= 4.0
    P[:, ::97, 5] += 300.0 * gain[:, :, 5]
    return P.astype(np.float32)


def test_to_ktiled_layout():
    X = np.arange(2 * 2 * 3 * 64, dtype=np.int64).reshape(2, 2, 3, 64)
    K = to_ktiled(X)
    assert K.shape == (2, 2, 2, 3, 32)
    c, p, r, k = 1, 0, 2, 45
    assert K[c, p, k // 32, r, k % 32] == X[c, p, r, k]
    with pytest.raises(ValueError):
        to_ktiled(X[..., :40])


@pytest.mark.parametrize("zero_dm", [True, False])
def test_levels_reference_matches_prep_pass(zero_dm):
    P = _power()
    nb, nt, F = P.shape
    x16 = P.astype(np.float16).astype(np.float32)
    stats = [_rowstats(x16[b].T) for b in range(nb)]
    mu = np.array([s[0] for s in stats], np.float32)
    sd = np.array([s[1] for s in stats], np.float32)
    lv = levels_reference(P, mu, sd, zero_dm=zero_dm)
    assert set(lv) == set(LEVELS) and lv[4].shape == (nb, F, nt // 4) and lv[1].dtype == np.int8
    for b in range(nb):
        xb = x16[b].T[::-1]  # (F, nt), descending frequency: the engine's row order
        if zero_dm:
            z, _ = prep_reference(xb, block=nt)
        else:  # normalise and clip only (no block clip in this data, no zero-DM / time mask)
            m, s = _rowstats(xb)
            z = ((xb - m[:, None]) / s[:, None]).astype(np.float32)
            z[np.abs(z) > 5.0] = 0.0
        for d in LEVELS:
            ref = np.rint(decimate(z, d, 20.0) * 20.0)
            diff = np.abs(lv[d][b].astype(np.int64) - ref)
            assert (diff <= 1).mean() > 0.999, (b, d)
            assert (diff == 0).mean() > 0.6, (b, d)
    # the spikes are clipped, the broadband burst masked (zero-DM)
    lv1 = lv[1][0][::-1]  # ascending again
    assert np.abs(lv1[5, ::97]).max() <= (5 if zero_dm else 0)  # clipped (minus the zero-DM term)
    if zero_dm:
        assert np.all(lv1[:, 700:704] == 0)
