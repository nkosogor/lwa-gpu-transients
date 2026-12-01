import numpy as np
import pytest

from _helpers import match
from lwagt.core.dedisp import decimate, dedisperse, make_plan, reference_search, search
from lwagt.core.dedisp.reference import search_series


def test_dedisperse_aligns_pulse(narrow_band):
    f = narrow_band
    ts = 1e-3
    z = np.zeros((len(f), 6000), np.float32)
    k = 4148.808 * (f**-2 - f.max() ** -2) / ts
    d = np.rint(k * 50.0).astype(int)
    z[np.arange(len(f)), 100 + d] = 1.0
    s = dedisperse(z, f, ts, [0.0, 50.0])
    assert s[1].argmax() == 100
    assert s[1, 100] == pytest.approx(np.sqrt(len(f)))
    assert s[0].max() < s[1].max()


def test_decimate_unit_variance():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((4, 1 << 16)).astype(np.float32)
    for d in (2, 4, 8):
        assert decimate(z, d).std() == pytest.approx(1.0, abs=0.02)
    q = decimate(z, 1, qscale=20.0)
    assert np.allclose(q * 20, np.rint(q * 20))


def test_search_series_white_noise_false_alarms():
    rng = np.random.default_rng(3)
    ser = rng.standard_normal((4, 3 + 40000 + 70000)).astype(np.float32)
    out = search_series(ser, [1, 2, 4, 8], chunk=20000, threshold=5.0, pre=3, ntd=40000)
    n = sum(len(o[0]) for o in out)
    # 4 rows x 40000 samples, 4 correlated widths: a handful of > 5 sigma excursions at most
    assert n < 60


def test_reference_recovers_injected_pulses(pulse_data):
    x, f, ts, pulses = pulse_data
    plan = make_plan(f, ts, dm_max=200)
    res = search(x, f, ts, plan, backend="numpy", chunk=16384)
    assert res.backend == "numpy"
    for p in pulses:
        c = match(res.clusters, p)
        assert c is not None, p
        assert c["snr"] > 12
        assert abs(c["dm"] - p.dm) < 0.05 * p.dm
        # boxcar width within a factor ~2 of the (smeared) pulse
        assert 0.3 * p.width < c["width"] * ts < 4 * p.width + 0.01
    # no strong false clusters away from the pulses (DM > 2; DM ~ 0 holds zero-DM residuals)
    far = res.clusters[(res.clusters["dm"] > 2)]
    for c in far:
        if all(abs(c["time"] - (p.t0 + p.width / 2)) > 0.5 for p in pulses):
            assert c["snr"] < 8


def test_reference_rejects_unsorted(pulse_data):
    x, f, ts, _ = pulse_data
    plan = make_plan(f, ts, dm_max=10)
    with pytest.raises(ValueError):
        reference_search(x[::-1], f[::-1], ts, plan)


def test_search_sorts_rows(pulse_data):
    x, f, ts, pulses = pulse_data
    perm = np.random.default_rng(0).permutation(len(f))
    plan = make_plan(f, ts, dm_max=40)
    a = search(x, f, ts, plan, backend="numpy", chunk=16384)
    b = search(x[perm], f[perm], ts, plan, backend="numpy", chunk=16384)
    assert match(a.clusters, pulses[0])["snr"] == pytest.approx(match(b.clusters, pulses[0])["snr"], rel=1e-4)
