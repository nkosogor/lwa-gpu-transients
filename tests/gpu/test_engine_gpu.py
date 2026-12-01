"""GPU engine against the NumPy reference (run on a CUDA node; auto-skipped elsewhere)."""

import numpy as np
import pytest

from _helpers import match
from lwagt.core import synth
from lwagt.core.dedisp import make_plan, search

pytestmark = pytest.mark.gpu
TS = 1.3375e-3


def _beam(seed, nchan=512, nt=1 << 17, pulses=()):
    f = synth.band(nchan, 70.0, 74.0)
    x = synth.make_noise(nchan, nt, seed=seed)
    for p in pulses:
        synth.inject_pulse(x, f, TS, p)
    return x, f


def _pulse(t0, dm, w, snr, nchan=512, tau=0.0):
    return synth.Pulse(t0=t0, dm=dm, width=w, amp=synth.amplitude_for_snr(snr, nchan, w, TS), tau_ref=tau)


def test_gpu_matches_reference():
    pulses = [_pulse(10.0, 15.0, 0.004, 30), _pulse(40.0, 75.0, 0.016, 30), _pulse(90.0, 160.0, 0.05, 30, tau=0.01)]
    x, f = _beam(7, pulses=pulses)
    plan = make_plan(f, TS, dm_max=200)
    g = search(x, f, TS, plan, backend="gpu")
    r = search(x, f, TS, plan, backend="numpy")
    assert g.backend == "gpu"
    for p in pulses:
        cg, cr = match(g.clusters, p), match(r.clusters, p)
        assert cg is not None and cr is not None, p
        # the subband approximation (delay errors up to ~1 sample) costs up to ~10 % for pulses only 2-4
        # decimated samples wide (cf. the 3-stage plan's measured 4-6 % mean loss at 1-4 ms)
        assert 0.85 < cg["snr"] / cr["snr"] < 1.05
        assert abs(cg["dm"] - cr["dm"]) <= 0.03 * p.dm + 0.5
        assert abs(cg["time"] - cr["time"]) <= 2 * max(cg["width"], cr["width"]) * TS + 0.01
    # identical (DM, sample, width) candidates: same S/N up to int8 / fp16 rounding
    kg = {(round(float(c["dm"]), 4), int(c["sample"]), int(c["width"])): c["snr"] for c in g.candidates}
    kr = {(round(float(c["dm"]), 4), int(c["sample"]), int(c["width"])): c["snr"] for c in r.candidates}
    common = set(kg) & set(kr)
    assert len(common) > 0.6 * len(kr)
    assert np.median([kg[k] / kr[k] for k in common]) == pytest.approx(1.0, abs=0.02)
    # strong clusters agree one to one (DM > 2: DM ~ 0 rows only hold zero-DM residuals)
    sg = g.clusters[(g.clusters["snr"] > 9) & (g.clusters["dm"] > 2)]
    sr = r.clusters[(r.clusters["snr"] > 9) & (r.clusters["dm"] > 2)]
    assert len(sg) == len(sr) == len(pulses)


def test_gpu_noise_only_false_alarms():
    x, f = _beam(11)
    g = search(x, f, TS, make_plan(f, TS, dm_max=200), backend="gpu")
    real = g.clusters[g.clusters["dm"] > 2]
    assert len(real) == 0 or real["snr"].max() < 7.5


def test_gpu_injection_recovery_grid():
    nchan = 512
    dms = [5.0, 30.0, 90.0, 180.0]
    widths = [0.002, 0.008, 0.032, 0.1]
    pulses, t = [], 5.0
    for dm in dms:
        for w in widths:
            pulses.append(_pulse(t, dm, w, 25.0, nchan))
            t += 12.0
    x, f = _beam(3, nchan=nchan, nt=int((t + 10) / TS) // 16 * 16, pulses=pulses)
    plan = make_plan(f, TS, dm_max=200)
    g = search(x, f, TS, plan, backend="gpu")
    rec = []
    for p in pulses:
        c = match(g.clusters, p)
        assert c is not None, p  # every pulse detected at the right DM and time
        rec.append(c["snr"] / 25.0)
    rec = np.array(rec).reshape(len(dms), len(widths))
    # 7.8 kHz channels at 72 MHz smear by 7 ms at DM 40 and 31 ms at DM 180, so narrow pulses lose S/N
    # (physics, the reference loses the same); wide pulses at DM >= 30 are recovered almost fully
    assert rec[1:, -1].min() > 0.85
    assert rec[1:, 2].min() > 0.6
    # a 100-ms pulse at DM 5 is barely dispersed across 4 MHz (0.45 s sweep): the fast RFI pass's DM-0
    # block mask removes most of it; without the fast RFI pass it is recovered
    assert rec[0, -1] < 0.6
    g0 = search(x, f, TS, plan, backend="gpu", rfi=False)
    assert match(g0.clusters, pulses[3])["snr"] / 25.0 > 0.85


def test_engine_timers_and_config():
    from lwagt.core.dedisp import ArraySource, EngineConfig, GpuEngine

    x, f = _beam(5, nchan=256, nt=1 << 16, pulses=[_pulse(20.0, 40.0, 0.008, 30, 256)])
    plan = make_plan(f, TS, dm_max=60)
    eng = GpuEngine(f, x.shape[1], TS, plan, EngineConfig(chunk=32768, prep_block=32768))
    c = eng.run(ArraySource(x, 32768))
    assert len(c) > 0
    for k in ("rfi", "quant", "stageA", "stageB", "stageC", "stats", "detect"):
        assert eng.timers[k] > 0
    with pytest.raises(ValueError):
        EngineConfig(ng1=4).validate()


def test_search_levels_matches_search():
    from lwagt.core.dedisp import ArraySource, EngineConfig, GpuEngine, search_levels
    from lwagt.core.dedisp.api import _fp16_scale

    pulses = [_pulse(20.0, 40.0, 0.008, 30, 256)]
    x, f = _beam(5, nchan=256, nt=1 << 16, pulses=pulses)
    plan = make_plan(f, TS, dm_max=60)
    # the prep pass of search(); its levels searched again without a prep pass
    perm = np.argsort(-f, kind="stable")
    eng = GpuEngine(f[perm], x.shape[1], TS, plan, EngineConfig())
    eng.prep(ArraySource(x, 65536, perm=perm, scale=_fp16_scale(x, perm, 65536)))
    levels = {d: eng.Q[d][1].copy() for d in plan.levels}
    for d in plan.levels:
        eng.run_level(d)
    ref = eng.candidates()
    eng.release()
    h = search_levels(levels, f[perm], TS, plan, backend="gpu")
    key = ["dm", "sample", "width"]
    a, b = np.sort(ref, order=key), np.sort(h.candidates, order=key)
    assert len(a) == len(b) and np.array_equal(a[key], b[key])
    assert np.allclose(a["snr"], b["snr"], rtol=1e-5)
    cg, ch = match(search(x, f, TS, plan, backend="gpu").clusters, pulses[0]), match(h.clusters, pulses[0])
    assert ch is not None and ch["snr"] == pytest.approx(cg["snr"], rel=0.02)
    with pytest.raises(RuntimeError):
        GpuEngine(f[perm], x.shape[1], TS, plan).run()
