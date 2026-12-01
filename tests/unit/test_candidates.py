import numpy as np
import pytest

from lwagt.core.candidates import (
    CANDIDATE_DTYPE,
    boxcar_snr,
    boxcar_sums,
    cluster_candidates,
    running_median_detrend,
    white_noise_snr,
)


def _cands(rows):
    a = np.zeros(len(rows), CANDIDATE_DTYPE)
    for i, (snr, dm, t, w) in enumerate(rows):
        a[i] = (snr, dm, int(t / 1e-3), t, w, 1)
    return a


def test_cluster_merges_one_event():
    rng = np.random.default_rng(0)
    n = 500
    rows = [
        (6 + 10 * np.exp(-((dm - 50) ** 2) / 4), dm, 10.0 + rng.normal(0, 0.01), int(rng.choice([4, 8, 16])))
        for dm in rng.uniform(46, 54, n)
    ]
    cl = cluster_candidates(_cands(rows), dt=0.1, ddm=1.0)
    assert len(cl) == 1
    assert cl[0]["n"] == n
    assert cl[0]["snr"] == pytest.approx(max(r[0] for r in rows))
    assert cl[0]["dm_min"] < 47 and cl[0]["dm_max"] > 53


def test_cluster_separates_and_keeps_all():
    rows = [(7.0, 10.0, 1.0, 4), (8.0, 10.2, 1.02, 4), (9.0, 300.0, 1.0, 4), (6.5, 10.0, 50.0, 4)]
    rows += [(6.1, 500.0 + 3 * i, 100.0 + i, 4) for i in range(200)]  # many isolated events: no top-N cut
    cl = cluster_candidates(_cands(rows), dt=0.1, ddm=1.0)
    assert len(cl) == 3 + 200
    assert cl[0]["snr"] == 9.0 and np.all(np.diff(cl["snr"]) <= 0)
    pair = cl[cl["n"] == 2][0]
    assert pair["snr"] == 8.0 and pair["dm"] == pytest.approx(10.2)


def test_cluster_width_linking():
    rows = [(7.0, 10.0, 1.0, 2), (8.0, 10.0, 1.0, 64)]
    assert len(cluster_candidates(_cands(rows), dlog2w=0.0)) == 1
    assert len(cluster_candidates(_cands(rows), dlog2w=1.0)) == 2


def test_cluster_empty():
    assert len(cluster_candidates(np.zeros(0, CANDIDATE_DTYPE))) == 0


def test_boxcar_sums_centred():
    x = np.zeros(20)
    x[10] = 1
    for w in (1, 2, 3, 4, 7):
        s = boxcar_sums(x, w)
        assert s.sum() == w and s[10] == 1


def test_width_dependent_normalisation_red_noise():
    rng = np.random.default_rng(1)
    n = 1 << 17
    white = rng.standard_normal(n)
    red = np.cumsum(rng.standard_normal(n)) * 0.05  # random walk
    red -= np.convolve(red, np.ones(2049) / 2049, mode="same")  # partly detrended, as a real baseline
    x = white + red
    widths = [1, 4, 16, 64, 256]
    pw = boxcar_snr(x, widths)
    wn = white_noise_snr(x, widths)
    for w in widths:
        s = pw[w][1000:-1000]
        assert 1.4826 * np.median(np.abs(s - np.median(s))) == pytest.approx(1.0, abs=0.03)
    # white-noise normalisation inflates the wide-boxcar noise (false alarms at wide widths)
    s256 = wn[256][1000:-1000]
    assert np.std(s256) > 1.5
    # a pulse is measured at its true S/N with per-width normalisation
    y = x.copy()
    y[50000:50064] += 3.0
    snr = boxcar_snr(y, [64])[64][50032]
    sig64 = np.std(boxcar_sums(x, 64)[1000:-1000])
    assert snr == pytest.approx(3.0 * 64 / sig64, rel=0.15)


def test_running_median_detrend_removes_slow_trend():
    t = np.arange(100000)
    x = 5 * np.sin(t / 8000.0) + np.random.default_rng(2).standard_normal(len(t))
    y = running_median_detrend(x, 2001)
    assert abs(np.median(y)) < 0.05 and np.std(y) < 1.1
