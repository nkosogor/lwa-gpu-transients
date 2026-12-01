from pathlib import Path

import numpy as np
import pytest

from lwagt.config import SiteConfig, load_site_config
from lwagt.core import synth
from lwagt.core.rfi import multibeam_coincidence
from lwagt.core.rfi.vetoes import expected_dm_curve
from lwagt.core.utils import disable_thp

ROOT = Path(__file__).resolve().parents[2]


def test_example_site_config_loads():
    cfg = load_site_config(ROOT / "configs" / "example.yaml")
    assert isinstance(cfg, SiteConfig)
    assert "beams" in cfg.data_roots and cfg.scratch is not None
    assert cfg.gpus == [0]


def test_site_config_defaults(monkeypatch):
    monkeypatch.delenv("LWAGT_SITE_CONFIG", raising=False)
    assert load_site_config().name == "example"


def test_disable_thp_never_raises():
    assert disable_thp() in (True, False)


def test_injected_fluence_and_smearing(narrow_band):
    f = narrow_band
    x = np.zeros((len(f), 4000), np.float32)
    p = synth.Pulse(t0=1.0, dm=20.0, width=0.004, amp=2.0, tau_ref=0.002)
    synth.inject_pulse(x, f, 1e-3, p)
    assert x.sum(1) == pytest.approx(np.full(len(f), 2.0 * 4.0), rel=1e-3)
    peaks = x.argmax(1)
    assert peaks[-1] > peaks[0]  # low frequencies arrive later


def test_expected_dm_curve_monotone():
    kd = np.linspace(0, 500, 256)
    c = expected_dm_curve(kd, 50.0, 4, [0.0, 0.01, 0.05, 0.2])
    assert c[0] == pytest.approx(1.0) and np.all(np.diff(c) <= 1e-12)


def test_multibeam_coincidence():
    dt = [("time", "f8"), ("dm", "f4"), ("snr", "f4")]
    common = (10.0, 5.0, 9.0)
    beams = {b: np.array([common, (100.0 + b, 50.0, 8.0)], dt) for b in range(5)}
    out = multibeam_coincidence(beams, nbeam_max=3)
    for b in range(5):
        nseen, rfi = out[b]
        assert nseen[0] == 5 and rfi[0] and not rfi[1]
