"""Voltage-beam quick start: synthetic DRX file -> channelise -> search -> giant-pulse panel.

Runs on a laptop (NumPy) or a GPU node (CuPy). The synthetic beam has a 100 kHz sample rate so the
file stays small while a DM-40 pulse still sweeps across the band.
"""

from pathlib import Path

from lwagt.core.io import read_raw
from lwagt.core.synth import Pulse
from lwagt.voltagebeam.channelize import ChannelizeConfig, channelize_drx
from lwagt.voltagebeam.io import encode_drx_frames
from lwagt.voltagebeam.search import VBSearchConfig, gp_panel, search_raw_file
from lwagt.voltagebeam.synth import synth_drx_streams

out = Path("vb_example")
out.mkdir(exist_ok=True)
decim, nfft = 1960, 64
srate = 196e6 / decim
fc = {1: 30e6, 2: 40e6}
pulse = Pulse(t0=2.0, dm=40.0, width=0.01, amp=2.0, tau_ref=0.01, f_ref=30.0)
streams = synth_drx_streams(nfft, 1024 * 12, srate, fc, pulse)
encode_drx_frames(streams, fc, decim=decim, t0=5 * 10**15).tofile(out / "beam.drx")

cfg = ChannelizeConfig(nfft=nfft, nsblk=1024, fdec=1, tdec=2, tunings=(1,))
channelize_drx(out / "beam.drx", cfg, fb_prefix=out / "fb")

res, info = search_raw_file(out / "fb_t1.f16", out / "t1", VBSearchConfig(dm_max=100, highpass_s=2.0, wmax=0.3))
print(res.clusters[:5][["snr", "dm", "time", "width"]])

c = res.clusters[0]
_, pd, fit = gp_panel(
    read_raw(out / "fb_t1.f16"), float(c["time"]), float(c["dm"]), out=out / "panel.png", highpass_s=2.0
)
print(f"panel S/N {pd.snr:.1f}, DM {pd.dm:.2f}; scattering tau {fit['tau'] * 1e3:.1f} ms" if fit else "no fit")
