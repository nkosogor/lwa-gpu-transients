"""GPU RFI chain and high-pass (auto-skipped without a GPU)."""

import numpy as np
import pytest

from _helpers import match
from lwagt.core import synth
from lwagt.core.dedisp import make_plan, search
from lwagt.core.rfi import highpass, make_preprocessor, preset

pytestmark = pytest.mark.gpu
TS = 1.3375e-3


def test_highpass_gpu_matches_numpy():
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(0)
    X = (5 + np.sin(np.arange(1 << 15) / 2000.0))[None, :] + rng.standard_normal((16, 1 << 15))
    X = X.astype(np.float32)
    a = highpass(X.copy(), 2048)
    b = cp.asnumpy(highpass(cp.asarray(X), 2048))
    assert np.allclose(a, b, atol=1e-4)


def test_clean_flags_rfi_and_keeps_pulse():
    from lwagt.core.rfi import clean

    f = synth.band(512, 70.0, 74.0)
    nt = 1 << 16
    x = synth.make_noise(len(f), nt, kind="chi2", dof=4, seed=2)
    x[100] *= 5.0  # hot channel
    x[200:203, 20000:21000] += 30.0  # narrowband burst
    x[:, 40000:40020] += 3.0  # broadband DM-0 burst
    p = synth.Pulse(t0=10.0, dm=60.0, width=0.016, amp=synth.amplitude_for_snr(40, 512, 0.016, TS) * np.sqrt(8))
    synth.inject_pulse(x, f, TS, p)
    mask, y = clean(x.copy(), f, TS, preset("frb"))
    assert mask.chan[100]
    assert mask.dense(200, 203, 20000, 21000).mean() > 0.8
    assert mask.tmask[40000:40020].all()
    assert mask.frac < 0.1
    assert abs(np.nanmean(y[~mask.chan])) < 0.05
    # the pulse survives the chain + search
    res = search(y, f, TS, make_plan(f, TS, dm_max=100), backend="gpu")
    c = match(res.clusters, p)
    assert c is not None and c["snr"] > 15


def test_preprocess_hook_in_engine():
    f = synth.band(256, 70.0, 74.0)
    nt = 1 << 16
    x = synth.make_noise(len(f), nt, seed=3) + 10.0
    x += (3 * np.sin(np.arange(nt) / 5000.0))[None, :] * np.linspace(0.5, 1.5, len(f))[:, None]
    p = synth.Pulse(t0=20.0, dm=40.0, width=0.008, amp=synth.amplitude_for_snr(30, 256, 0.008, TS))
    synth.inject_pulse(x, f, TS, p)
    pre = make_preprocessor(f, TS, preset("frb"), highpass_s=3.0)
    res = search(x, f, TS, make_plan(f, TS, dm_max=60), backend="gpu", preprocess=pre)
    assert len(pre.stats) > 0
    c = match(res.clusters, p)
    assert c is not None and c["snr"] > 15
