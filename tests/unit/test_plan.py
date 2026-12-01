import math

import numpy as np
import pytest

from lwagt.core.dedisp import RECOMMENDED_PRESET, SubbandPlan, delay_samples_per_dm, make_plan, parse_preset
from lwagt.core.dedisp.plan import DEFAULT_TM_BRANCHES, log_widths
from lwagt.core.synth import band

TS = 1.3375e-3


def test_parse_preset():
    p = parse_preset(RECOMMENDED_PRESET)
    assert p == dict(beta=1.2, gamma=1.0, wmin=1e-3, eps=0.4)
    with pytest.raises(ValueError):
        parse_preset("ddplan")


def test_log_widths():
    assert log_widths(75) == [1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 75]
    assert log_widths(1) == [1]


def test_smearing_aware_plan_properties():
    f = band(4096, 55.0, 85.0)
    plan = make_plan(f, TS, dm_max=1000)
    ds = [s.d for s in plan.segments]
    assert ds == sorted(ds) and len(set(ds)) == len(ds)
    dms = plan.all_dms
    assert dms[0] == 0 and np.all(np.diff(dms) > 0) and dms[-1] < 1000
    # DM step grows with DM (smearing) and with decimation
    step = np.diff(dms)
    assert step[-1] > step[0]
    # widths reach wmax = 0.1 s at every decimation
    for s in plan.segments:
        assert s.widths[-1] == math.ceil(0.1 / (s.d * TS))
    # step formula: delay error across the band = 2 beta * effective width
    kb = 4148.808 * (f.min() ** -2 - f.max() ** -2)
    s0 = plan.segments[0]
    assert step[0] * kb == pytest.approx(2 * 1.2 * math.hypot(s0.d * TS, 1e-3), rel=1e-6)


def test_decimation_follows_smearing():
    f = band(256, 70.0, 74.0)
    plan = make_plan(f, TS, dm_max=200)
    assert plan.levels == [1, 2, 4, 8, 16]
    with pytest.raises(ValueError):
        make_plan(f, TS, max_decimation=32)


def test_dm_min_filter():
    f = band(256, 70.0, 74.0)
    plan = make_plan(f, TS, dm_min=50, dm_max=100)
    assert plan.all_dms.min() >= 50 - 1e-9


@pytest.mark.parametrize("eps", [0.25, 0.4])
def test_subband_plan_delay_error_bounded(eps):
    f = band(512, 70.0, 74.0)
    k = delay_samples_per_dm(f, TS)
    dms = np.linspace(0, 150, 300)
    sp = SubbandPlan(k, dms, eps=eps)
    emax, erms = sp.delay_error(nsamp=300)
    # three rounding stages (0.5 each) + two subband approximations (eps each)
    assert emax <= 1.5 + 2 * eps + 1e-9
    assert erms < 1.0
    c = sp.cost()
    assert c["s1"] + c["s2"] + c["s3"] < sp.nchan * len(dms)  # cheaper than brute force


def test_subband_plan_requires_sorted():
    with pytest.raises(ValueError):
        SubbandPlan(np.array([0.0, 2.0, 1.0] * 20), np.linspace(0, 10, 5))


def test_branch_hook():
    assert [b.nfine for b in DEFAULT_TM_BRANCHES] == [32, 128]
    assert DEFAULT_TM_BRANCHES[0].dm_hi == DEFAULT_TM_BRANCHES[1].dm_lo
