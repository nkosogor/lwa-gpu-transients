import json

import numpy as np
import pytest

from _helpers import VB_NFFT, make_vb_drx
from lwagt.core.candidates import CLUSTER_DTYPE
from lwagt.core.io import read_raw
from lwagt.voltagebeam.channelize import ChannelizeConfig, channelize_drx
from lwagt.voltagebeam.search import (
    VBSearchConfig,
    fit_scattered_profile,
    scattered_profile,
    search_raw_file,
    stack_and_fit,
    subband_series,
)


@pytest.fixture(scope="module")
def vb_fb(tmp_path_factory):
    d = tmp_path_factory.mktemp("vb")
    pulse = make_vb_drx(d / "p.drx")
    cfg = ChannelizeConfig(nfft=VB_NFFT, nsblk=1024, fdec=1, tdec=2, tunings=(1,))
    channelize_drx(d / "p.drx", cfg, d / "fb", backend="numpy")
    return d, pulse


def test_vb_chain_recovers_scattered_pulse(vb_fb):
    d, pulse = vb_fb
    cfg = VBSearchConfig(dm_max=100, highpass_s=2.0, wmax=0.3, backend="numpy", cluster_ddm=3.0)
    res, _info = search_raw_file(d / "fb_t1.f16", d / "out" / "s", cfg)
    c = res.clusters[0]
    assert c["snr"] > 15
    assert abs(c["dm"] - pulse.dm) < 3.0
    assert abs(c["time"] - (pulse.t0 + pulse.width / 2)) < 0.05
    assert (d / "out" / "s_clusters.npy").exists()
    meta = json.loads((d / "out" / "s_info.json").read_text())
    assert meta["nclusters"] == len(res.clusters) and meta["config"]["chan_bw_mhz"] == pytest.approx(0.1 / 64)
    far = np.abs(res.clusters["time"] - pulse.t0) > 0.3
    assert np.all(res.clusters["snr"][far] < 8)  # no false event above 8 sigma


def test_scattered_profile_fit():
    t = np.arange(-0.5, 1.5, 1e-3)
    y = scattered_profile(t, 1.0, 0.0, 0.01, 0.1, 0.0)
    assert y.sum() * 1e-3 == pytest.approx(1.0, rel=1e-3)
    assert np.all(np.isfinite(scattered_profile(t, 1.0, 0.0, 1e-3, 1e-3)))  # no overflow for sigma << tau
    rng = np.random.default_rng(0)
    r = fit_scattered_profile(t, 50 * y + rng.normal(0, 1, len(t)))
    assert r is not None
    assert r["tau"] == pytest.approx(0.1, rel=0.1) and r["t0"] == pytest.approx(0.0, abs=0.01)


def test_stack_and_fit_tau_spectrum():
    rng = np.random.default_rng(1)
    ts, nt = 2e-3, 20000
    fsub = np.linspace(30, 60, 8)
    times = np.arange(5.0, 38.0, 3.0)
    sub = rng.normal(0, 0.3, (8, nt))
    tt = np.arange(nt) * ts
    for t0 in times:
        for b, f in enumerate(fsub):
            sub[b] += scattered_profile(tt, 0.5, t0, 0.005, 0.05 * (f / 45.0) ** -4)
    r = stack_and_fit(sub, fsub, ts, times + 0.02, nband=4)
    assert r["n_stacked"] == len(times)
    assert r["alpha"] == pytest.approx(-4.0, abs=0.7)


def test_subband_series(vb_fb):
    d, pulse = vb_fb
    b = read_raw(d / "fb_t1.f16")
    ser, fs = subband_series(b.physical(), b.freqs, b.tsamp, pulse.dm, nsub=4)
    assert ser.shape[0] == 4 and np.all(np.diff(fs) > 0)
    k = np.argmax(np.convolve(ser.sum(0), np.ones(8), "same"))
    assert abs(k * b.tsamp - pulse.t0) < 0.06


def test_gp_panel_and_summary(vb_fb, tmp_path):
    pytest.importorskip("matplotlib")
    from lwagt.voltagebeam.search import gp_panel, plot_search_summary

    d, pulse = vb_fb
    b = read_raw(d / "fb_t1.f16")
    _fig, pd, fit = gp_panel(b, pulse.t0, pulse.dm, out=tmp_path / "p.png", highpass_s=2.0, show_win=0.3)
    assert (tmp_path / "p.png").stat().st_size > 1000
    assert pd.snr > 15 and abs(pd.dm - pulse.dm) < 2.0
    assert fit is not None and 0.0 < fit["tau"] < 0.1
    cl = np.zeros(3, CLUSTER_DTYPE)
    cl["snr"], cl["dm"], cl["time"], cl["width"] = [20, 9, 7], [40, 12, 80], [2.0, 5.0, 8.0], [8, 2, 64]
    plot_search_summary(cl, out=tmp_path / "s.png", dm_mark=pulse.dm)
    assert (tmp_path / "s.png").exists()


def test_cli_vb(tmp_path):
    pytest.importorskip("matplotlib")
    from lwagt.cli.main import main

    make_vb_drx(tmp_path / "p.drx", nspec=1024 * 8)
    assert main(["vb-channelize", str(tmp_path / "p.drx"), str(tmp_path / "fb"), "--nfft", "64", "--nsblk", "1024",
                 "--fdec", "1", "--tdec", "2", "--psrfits", str(tmp_path / "pf"), "--backend", "numpy"]) == 0  # fmt: skip
    assert (tmp_path / "fb_t2.f16").exists() and (tmp_path / "pf_t1.fits").exists()
    assert main(["vb-search", str(tmp_path / "fb_t1.f16"), str(tmp_path / "o"), "--dm-max", "100", "--highpass", "2",
                 "--wmax", "0.3", "--backend", "numpy", "--plots", "--panels", "1"]) == 0  # fmt: skip
    assert (tmp_path / "o_summary.png").exists() and (tmp_path / "o_panel000.png").exists()
