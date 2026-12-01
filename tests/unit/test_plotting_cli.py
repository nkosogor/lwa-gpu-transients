import json
from pathlib import Path

import numpy as np
import pytest

from lwagt.cli.main import main
from lwagt.core import synth
from lwagt.core.plotting import pulse_panel_data


def test_panel_data_refines_pulse(narrow_band):
    f = narrow_band
    ts = 1.3375e-3
    x = synth.make_noise(len(f), 6000, seed=4)
    p = synth.Pulse(t0=2.0, dm=40.0, width=0.008, amp=synth.amplitude_for_snr(25, len(f), 0.008, ts))
    synth.inject_pulse(x, f, ts, p)
    pd = pulse_panel_data(x, f, ts, 2.004, 40.5, ddm=2.0, ndm=41)
    assert abs(pd.dm - 40.0) < 0.5
    assert abs(pd.t_peak - 2.004) < 0.01
    assert pd.snr > 12
    assert pd.dedisp_img.shape[0] == pd.raw_img.shape[0] == 32
    assert pd.bowtie.shape[0] == 41


def test_panel_plot(tmp_path, narrow_band):
    pytest.importorskip("matplotlib")
    from lwagt.core.plotting import plot_pulse_panel

    f = narrow_band
    x = synth.make_noise(len(f), 4000, seed=5)
    synth.inject_pulse(x, f, 1e-3, synth.Pulse(t0=1.0, dm=20.0, width=0.004, amp=1.0))
    pd = pulse_panel_data(x, f, 1e-3, 1.002, 20.0, ddm=1.0, ndm=11, widths=(1, 2, 4, 8))
    out = tmp_path / "p.png"
    plot_pulse_panel(pd, title="test", out=str(out))
    assert out.stat().st_size > 10000


def test_cli_synth_and_search(tmp_path, capsys):
    raw = str(tmp_path / "s.f16")
    assert (
        main(
            [
                "synth",
                raw,
                "--nchan",
                "128",
                "--nt",
                "16384",
                "--f-lo",
                "70",
                "--f-hi",
                "72",
                "--npulse",
                "1",
                "--dm-lo",
                "20",
                "--dm-hi",
                "21",
                "--snr",
                "40",
            ]
        )
        == 0
    )
    pulses = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    out = str(tmp_path / "res")
    assert main(["search", raw, out, "--backend", "numpy", "--dm-max", "40", "--chunk", "8192"]) == 0
    cl = np.load(out + "_clusters.npy")
    info = json.loads(Path(out + "_info.json").read_text())
    assert info["backend"] == "numpy" and info["nclusters"] == len(cl)
    top = cl[cl["dm"] > 2][0]
    assert abs(top["dm"] - pulses[0]["dm"]) < 2 and top["snr"] > 15


def test_cli_info(capsys):
    assert main(["info"]) == 0
    assert "lwagt" in capsys.readouterr().out
