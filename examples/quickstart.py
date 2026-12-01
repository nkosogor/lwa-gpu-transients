"""Quick start: inject pulses into synthetic noise, search, cluster and draw a panel.

Run from a checkout: ``python examples/quickstart.py`` (GPU if available, else the NumPy backend).
"""

from __future__ import annotations

import logging

from lwagt.core import synth
from lwagt.core.dedisp import make_plan, search


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    tsamp = 1.3375e-3
    freqs = synth.band(256, 70.0, 74.0)
    data = synth.make_noise(len(freqs), 1 << 15, seed=1)
    pulses = [
        synth.Pulse(t0=5.0, dm=30.0, width=0.008, amp=synth.amplitude_for_snr(30, len(freqs), 0.008, tsamp)),
        synth.Pulse(t0=25.0, dm=120.0, width=0.032, amp=synth.amplitude_for_snr(30, len(freqs), 0.032, tsamp), tau_ref=0.01),
    ]
    for p in pulses:
        synth.inject_pulse(data, freqs, tsamp, p)
    plan = make_plan(freqs, tsamp, dm_max=200)
    print(plan.describe())
    res = search(data, freqs, tsamp, plan, chunk=16384)
    print(f"backend {res.backend}: {len(res.candidates)} candidates, {len(res.clusters)} clusters")
    for c in res.clusters[res.clusters["dm"] > 2][:5]:
        print(f"  S/N {c['snr']:6.2f}  t {c['time']:8.3f} s  DM {c['dm']:7.2f}  width {c['width']} samples")
    try:
        from lwagt.core.plotting import plot_pulse_panel, pulse_panel_data

        top = res.clusters[res.clusters["dm"] > 2][0]
        pd = pulse_panel_data(data, freqs, tsamp, float(top["time"]), float(top["dm"]), ddm=3.0, ndm=61)
        plot_pulse_panel(pd, title="synthetic", out="quickstart_panel.png")
        print("wrote quickstart_panel.png")
    except ImportError:
        print("matplotlib not installed: no panel")


if __name__ == "__main__":
    main()
