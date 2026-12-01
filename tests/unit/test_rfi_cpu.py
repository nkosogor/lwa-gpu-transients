import math

import numpy as np
import pytest

from lwagt.core.rfi import RFIConfig, clip_threshold, highpass, iqrm, preset, sk_sigma, sumthreshold


def test_iqrm_flags_outlier_channels():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.05, 512)
    bad = [40, 41, 300]
    x[bad] += 1.0
    m = iqrm(x, radius=0.1 * 512, thr=3.0)
    assert set(np.nonzero(m)[0]) >= set(bad)
    assert m.sum() <= len(bad) + 3


def test_sk_sigma_large_m():
    # large M: var(SK) -> 2 (d+1) / (M d)
    for d in (1.0, 2.0):
        assert sk_sigma(10000, d) == pytest.approx(math.sqrt(2 * (d + 1) / (10000 * d)), rel=1e-3)


def test_clip_threshold_models():
    hi, lo = clip_threshold("gauss", 1e-9)
    assert hi == pytest.approx(6.109, abs=1e-2) and lo == -hi
    hi_p, lo_p = clip_threshold("power", 1e-9, 1.0)  # exponential: (-ln p - 1) / 1
    assert hi_p == pytest.approx(-math.log(1e-9) - 1, rel=1e-6) and lo_p == -math.inf
    assert clip_threshold("power", 0.0) == (math.inf, -math.inf)


def test_sumthreshold_finds_weak_extended_rfi():
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((64, 512)).astype(np.float32)
    Z[20, 100:164] += 2.0  # 64 cells at 2 sigma: invisible per cell, obvious summed
    m = sumthreshold(Z, np.zeros_like(Z, bool))
    assert m[20, 100:164].mean() > 0.9  # flagged cells are excluded from later sums (AOFlagger behaviour)
    assert m.mean() < 0.01


def test_highpass_numpy_removes_slow_structure():
    rng = np.random.default_rng(2)
    nt = 1 << 15
    t = np.arange(nt)
    X = (10 + 3 * np.sin(t / 3000.0))[None, :] * np.ones((4, 1)) + rng.standard_normal((4, nt))
    X[:, 5000:5010] += 8.0  # short pulse survives
    X[1, 7000:7100] = 0.0  # missing samples stay 0
    Y = highpass(X.astype(np.float32).copy(), window=2048, sub=64)
    trend = np.median(Y[0, : nt // 2].reshape(-1, 1024), 1)
    assert np.ptp(trend) < 0.3
    assert Y[0, 5000:5010].mean() - np.median(Y[0]) > 6
    assert np.all(Y[1, 7000:7100] == 0)


def test_rfi_presets():
    assert preset("frb") == RFIConfig()
    assert preset("pulsar").dm0_thr == 8.0
    assert not preset("none").sumthr
    with pytest.raises(ValueError):
        preset("nope")
