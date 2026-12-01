"""``lwagt`` command-line interface.

Subcommands
-----------
search   Search a raw beam (channel-major fp16 + JSON) for single pulses.
convert  Convert a beam HDF5 file to the raw format.
synth    Write a synthetic raw beam with injected pulses (testing).
panel    Draw a single-pulse panel for a candidate in a raw beam.
info     Show versions and GPU availability.
vb-channelize  Channelise a raw DRX voltage beam (fp16 filterbanks and/or 8-bit PSRFITS).
vb-search      Search a channelised voltage beam (high-pass + RFI chain + dedispersion + clustering).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger("lwagt.cli")


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-v", "--verbose", action="count", default=0, help="more logging (-v info, -vv debug)")
    p.add_argument("--site", default=None, help="site configuration YAML (default: $LWAGT_SITE_CONFIG)")


def _cmd_search(a: argparse.Namespace) -> int:
    from ..core.candidates.cluster import cluster_candidates
    from ..core.channels import fft_relabel
    from ..core.dedisp import make_plan, search
    from ..core.io import read_raw
    from ..core.utils import disable_thp

    disable_thp()
    beam = read_raw(a.raw)
    freqs = beam.freqs
    if a.fftfix:
        freqs = fft_relabel(freqs, nfine=a.nfine)
    data: Any = beam.data
    nt = beam.nt
    if a.trim:  # drop trailing all-zero samples (unrecorded tails)
        cols = np.asarray(data[:: max(1, beam.nchan // 64)])
        nz = np.nonzero(np.any(cols != 0, axis=0))[0]
        nt = int(nz[-1]) + 1 if len(nz) else nt
        data = data[:, :nt]
    plan = make_plan(
        np.sort(freqs)[::-1], beam.tsamp, dm_max=a.dm_max, dm_min=a.dm_min, preset=a.plan, wmax=a.wmax,
        chan_bw_mhz=a.chan_bw, smear_ref_mhz=a.smear_ref,
    )  # fmt: skip
    log.info(plan.describe())
    pre = None
    if a.rfi_chain:
        from ..core.rfi import make_preprocessor, preset

        pre = make_preprocessor(np.sort(freqs)[::-1], beam.tsamp, preset(a.rfi_chain), highpass_s=a.highpass)
    res = search(
        data, freqs, beam.tsamp, plan, threshold=a.threshold, rfi=not a.no_rfi, backend=a.backend, device=a.gpu,
        chunk=a.chunk, prep_block=a.prep_block, cluster=False, preprocess=pre,
    )  # fmt: skip
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cl = cluster_candidates(res.candidates, a.cluster_dt, a.cluster_ddm, a.cluster_dlog2w)
    np.save(str(out) + "_cands.npy", res.candidates)
    np.save(str(out) + "_clusters.npy", cl)
    info = dict(
        raw=Path(a.raw).name, backend=res.backend, plan=plan.preset, ntrials=plan.ntrials, nt=int(nt),
        tsamp=beam.tsamp, ncand=len(res.candidates), nclusters=len(cl), timers=res.timers,
        segments=[dict(d=s.d, dm_lo=s.dm_lo, dm_hi=s.dm_hi, ndm=s.ndm, widths=s.widths) for s in plan.segments],
    )  # fmt: skip
    (Path(str(out) + "_info.json")).write_text(json.dumps(info, indent=1, default=float))
    print(f"{len(res.candidates)} candidates, {len(cl)} clusters ({res.backend}, {res.timers.get('wall', 0):.1f} s)")
    for c in cl[: a.show]:
        print(f"  snr {c['snr']:6.2f}  t {c['time']:10.4f} s  dm {c['dm']:8.3f}  w {c['width']:4d}  n {c['n']}")
    return 0


def _cmd_convert(a: argparse.Namespace) -> int:
    from ..core.io import hdf5_to_raw
    from ..core.utils import disable_thp

    disable_thp()
    p = hdf5_to_raw(a.hdf5, a.out, dtype=a.dtype, block=a.block)
    print(f"wrote {p}")
    return 0


def _cmd_synth(a: argparse.Namespace) -> int:
    from ..core.io import write_raw
    from ..core.synth import Pulse, amplitude_for_snr, band, inject_pulse, make_noise

    f = band(a.nchan, a.f_lo, a.f_hi)
    x = make_noise(a.nchan, a.nt, kind=a.noise, seed=a.seed)
    pulses = []
    rng = np.random.default_rng(a.seed + 1)
    for i in range(a.npulse):
        dm = float(rng.uniform(a.dm_lo, a.dm_hi))
        w = float(a.width)
        t0 = (i + 0.5) * a.nt * a.tsamp / max(a.npulse, 1) * 0.6
        amp = amplitude_for_snr(a.snr, a.nchan, w, a.tsamp, sigma=float(np.std(x[:, :1000])))
        inject_pulse(x, f, a.tsamp, Pulse(t0=t0, dm=dm, width=w, amp=amp, tau_ref=a.tau))
        pulses.append(dict(t0=t0, dm=dm, width=w, snr=a.snr))
    write_raw(a.out, x, f, a.tsamp, meta=dict(synthetic=True, pulses=pulses))
    print(json.dumps(pulses))
    return 0


def _cmd_panel(a: argparse.Namespace) -> int:
    from ..core.constants import K_DM
    from ..core.io import read_raw
    from ..core.plotting import plot_pulse_panel, pulse_panel_data

    beam = read_raw(a.raw)
    f = beam.freqs
    sweep = K_DM * (a.dm + 4) * (f.min() ** -2 - f.max() ** -2)
    i0 = max(0, int((a.t - a.context) / beam.tsamp))
    i1 = min(beam.nt, int((a.t + a.context + sweep) / beam.tsamp))
    pd = pulse_panel_data(beam.physical(i0, i1), f, beam.tsamp, a.t, a.dm, t0=i0 * beam.tsamp, dm_catalog=a.dm)
    plot_pulse_panel(pd, title=a.title, out=a.out)
    print(json.dumps(dict(snr=round(pd.snr, 2), dm=round(pd.dm, 3), width=pd.width, t=round(pd.t_peak, 4), out=a.out)))
    return 0


def _cmd_info(a: argparse.Namespace) -> int:
    import scipy

    from .. import __version__
    from ..core.gpu import cupy_or_none, gpu_available, kernel_cache_dir

    cp = cupy_or_none()
    print(f"lwagt {__version__}; numpy {np.__version__}; scipy {scipy.__version__}")
    print(f"cupy: {cp.__version__ if cp is not None else 'not installed'}; GPU available: {gpu_available()}")
    if cp is not None and gpu_available():
        for i in range(cp.cuda.runtime.getDeviceCount()):
            print(f"  device {i}: {cp.cuda.runtime.getDeviceProperties(i)['name'].decode()}")
    print(f"kernel cache: {kernel_cache_dir()}")
    return 0


def _cmd_vb_channelize(a: argparse.Namespace) -> int:
    from ..core.utils import disable_thp
    from ..voltagebeam.channelize import ChannelizeConfig, channelize_drx, nchan_for_dm, smooth_fft_length
    from ..voltagebeam.io import DRXFile

    disable_thp()
    if a.nfft:
        nfft = smooth_fft_length(a.nfft) if a.smooth else a.nfft
    elif a.dm is not None:
        with DRXFile.open(a.drx) as d:
            bw = d.srate / 1e6
            f_lo = min(d.freq_hz.values()) / 1e6 - bw / 2
        nfft = nchan_for_dm(a.dm, bw, f_lo)
        # N * nsblk must be a multiple of one DRX frame (4096 samples)
        while (nfft * a.nsblk) % 4096:
            nfft = smooth_fft_length(nfft + 1)
    else:
        raise SystemExit("give --nfft or --dm")
    cfg = ChannelizeConfig(
        nfft=nfft, nsblk=a.nsblk, tunings=tuple(int(t) for t in a.tunings.split(",")), fdec=a.fdec, tdec=a.tdec,
        max_subints=a.max_subints, partial="pad" if a.pad else "drop",
    )  # fmt: skip
    res = channelize_drx(
        a.drx, cfg, None if a.no_fb else a.out, a.psrfits, ra_deg=a.ra, dec_deg=a.dec, source=a.source,
        backend=a.backend, device=a.gpu,
    )  # fmt: skip
    info = dict(
        nfft=nfft, nsub=res.nsub, tbin=res.tbin, srate=res.srate, start_unix=res.start_unix,
        outputs=[str(p) for p in res.outputs], late_frames=res.late_frames, bad_frames=res.bad_frames,
        missing_frac=float(np.mean(res.missing_frac)) if res.missing_frac else 0.0, timers=res.timers,
    )  # fmt: skip
    print(json.dumps(info, default=float))
    return 0


def _cmd_vb_search(a: argparse.Namespace) -> int:
    from ..core.io import read_raw
    from ..core.utils import disable_thp
    from ..voltagebeam.search import VBSearchConfig, gp_panel, plot_search_summary, search_raw_file

    disable_thp()
    cfg = VBSearchConfig(
        dm_min=a.dm_min, dm_max=a.dm_max, preset=a.plan, wmax=a.wmax, threshold=a.threshold, highpass_s=a.highpass,
        rfi_preset=None if a.rfi == "none" else a.rfi, chan_bw_mhz=a.chan_bw, backend=a.backend, device=a.gpu,
        cluster_dt=a.cluster_dt, cluster_ddm=a.cluster_ddm,
    )  # fmt: skip
    res, info = search_raw_file(a.raw, a.out, cfg)
    cl = res.clusters
    print(f"{info['ncand']} candidates, {len(cl)} clusters ({res.backend}, {res.timers.get('wall', 0):.1f} s)")
    for c in cl[: a.show]:
        print(f"  snr {c['snr']:6.2f}  t {c['time']:10.4f} s  dm {c['dm']:8.3f}  w {c['width']:4d}  n {c['n']}")
    if a.plots:
        plot_search_summary(cl, out=str(a.out) + "_summary.png", title=Path(a.raw).name, dm_mark=a.dm_mark)
        beam = read_raw(a.raw)
        sel = cl[cl["snr"] >= a.panel_snr][: a.panels]
        for i, c in enumerate(sel):
            gp_panel(
                beam, float(c["time"]), float(c["dm"]), out=f"{a.out}_panel{i:03d}.png", highpass_s=a.highpass,
                dm_catalog=a.dm_mark, title=f"#{i} S/N {c['snr']:.1f}",
            )  # fmt: skip
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the ``lwagt`` command."""
    ap = argparse.ArgumentParser(prog="lwagt", description="GPU single-pulse searches for the OVRO-LWA")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("search", help="search a raw beam for single pulses")
    _add_common(p)
    p.add_argument("raw", help="raw beam file (with .json sidecar)")
    p.add_argument("out", help="output prefix (_cands.npy, _clusters.npy, _info.json)")
    p.add_argument("--plan", default="sm_b1.2_g1_w1_e0.4", help="plan preset")
    p.add_argument("--dm-max", type=float, default=1000.0)
    p.add_argument("--dm-min", type=float, default=0.0)
    p.add_argument("--wmax", type=float, default=0.1, help="largest boxcar (s)")
    p.add_argument("--chan-bw", type=float, default=None, help="channel width for the smearing term (MHz)")
    p.add_argument(
        "--smear-ref", type=float, default=None, help="frequency of the smearing term (MHz; default band centre)"
    )
    p.add_argument("--threshold", type=float, default=6.0)
    p.add_argument("--backend", choices=("auto", "gpu", "numpy"), default="auto")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--chunk", type=int, default=65536)
    p.add_argument("--prep-block", type=int, default=65536)
    p.add_argument("--no-rfi", action="store_true", help="skip the fast RFI pass (data must be normalised)")
    p.add_argument("--rfi-chain", default=None, help="also run the full RFI chain with this preset (GPU), e.g. frb")
    p.add_argument(
        "--highpass", type=float, default=0.0, help="running-median high-pass window (s) before the RFI chain"
    )
    p.add_argument("--fftfix", action="store_true", help="relabel FFT-ordered fine channels")
    p.add_argument("--nfine", type=int, default=32, help="fine channels per coarse channel (--fftfix)")
    p.add_argument("--trim", action="store_true", help="drop trailing all-zero samples")
    p.add_argument("--cluster-dt", type=float, default=0.1)
    p.add_argument("--cluster-ddm", type=float, default=1.0)
    p.add_argument("--cluster-dlog2w", type=float, default=0.0)
    p.add_argument("--show", type=int, default=15, help="clusters printed")
    p.set_defaults(func=_cmd_search)

    p = sub.add_parser("convert", help="convert a beam HDF5 file to the raw format")
    _add_common(p)
    p.add_argument("hdf5")
    p.add_argument("out")
    p.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    p.add_argument("--block", type=int, default=16384)
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser("synth", help="write a synthetic raw beam with injected pulses")
    _add_common(p)
    p.add_argument("out")
    p.add_argument("--nchan", type=int, default=256)
    p.add_argument("--nt", type=int, default=65536)
    p.add_argument("--tsamp", type=float, default=1.3375e-3)
    p.add_argument("--f-lo", type=float, default=55.0)
    p.add_argument("--f-hi", type=float, default=85.0)
    p.add_argument("--noise", choices=("gauss", "chi2"), default="gauss")
    p.add_argument("--npulse", type=int, default=3)
    p.add_argument("--dm-lo", type=float, default=10.0)
    p.add_argument("--dm-hi", type=float, default=100.0)
    p.add_argument("--width", type=float, default=0.008, help="pulse width (s)")
    p.add_argument("--snr", type=float, default=20.0)
    p.add_argument("--tau", type=float, default=0.0, help="scattering time at 70 MHz (s)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_synth)

    p = sub.add_parser("panel", help="single-pulse panel for a candidate")
    _add_common(p)
    p.add_argument("raw")
    p.add_argument("--t", type=float, required=True, help="arrival time at the top of the band (s)")
    p.add_argument("--dm", type=float, required=True)
    p.add_argument("--context", type=float, default=2.0, help="seconds of context on each side")
    p.add_argument("--title", default="")
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_panel)

    p = sub.add_parser("info", help="versions and GPU availability")
    _add_common(p)
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser("vb-channelize", help="channelise a raw DRX voltage beam")
    _add_common(p)
    p.add_argument("drx", help="raw DRX file (opened read-only)")
    p.add_argument("out", help="filterbank prefix: <out>_t<tuning>.f16 (+ .json)")
    p.add_argument("--nfft", type=int, default=0, help="FFT length N (channels per tuning)")
    p.add_argument("--dm", type=float, default=None, help="choose N for this DM (smearing = sampling time)")
    p.add_argument("--smooth", action="store_true", help="round --nfft up to a 2,3,5,7-smooth length")
    p.add_argument("--nsblk", type=int, default=4096, help="spectra per sub-integration")
    p.add_argument("--tunings", default="1,2")
    p.add_argument("--fdec", type=int, default=8, help="channel decimation of the filterbank")
    p.add_argument("--tdec", type=int, default=4, help="time decimation of the filterbank")
    p.add_argument("--psrfits", default=None, help="also write 8-bit PSRFITS <prefix>_t<tuning>.fits")
    p.add_argument("--no-fb", action="store_true", help="do not write the fp16 filterbank")
    p.add_argument("--ra", type=float, default=0.0, help="RA (deg) for the headers")
    p.add_argument("--dec", type=float, default=0.0, help="Dec (deg) for the headers")
    p.add_argument("--source", default="unknown")
    p.add_argument("--pad", action="store_true", help="zero-pad the final partial sub-integration")
    p.add_argument("--max-subints", type=int, default=0)
    p.add_argument("--backend", choices=("auto", "gpu", "numpy"), default="auto")
    p.add_argument("--gpu", type=int, default=0)
    p.set_defaults(func=_cmd_vb_channelize)

    p = sub.add_parser("vb-search", help="search a channelised voltage beam for single pulses")
    _add_common(p)
    p.add_argument("raw", help="filterbank (raw + JSON) from vb-channelize")
    p.add_argument("out", help="output prefix (_cands.npy, _clusters.npy, _info.json, plots)")
    p.add_argument("--dm-min", type=float, default=0.0)
    p.add_argument("--dm-max", type=float, default=120.0)
    p.add_argument("--plan", default="sm_b1.2_g1_w1_e0.4", help="plan preset")
    p.add_argument("--wmax", type=float, default=1.0, help="widest boxcar (s)")
    p.add_argument("--threshold", type=float, default=6.0)
    p.add_argument("--highpass", type=float, default=11.0, help="running-median high-pass window (s); 0 = off")
    p.add_argument("--rfi", default="frb", help="RFI-chain preset (GPU) or 'none'")
    p.add_argument("--chan-bw", type=float, default=None, help="channel width for the smearing term (MHz)")
    p.add_argument("--cluster-dt", type=float, default=0.1)
    p.add_argument("--cluster-ddm", type=float, default=1.0)
    p.add_argument("--backend", choices=("auto", "gpu", "numpy"), default="auto")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--show", type=int, default=15, help="clusters printed")
    p.add_argument("--plots", action="store_true", help="summary plot and giant-pulse panels")
    p.add_argument("--panels", type=int, default=10, help="panels for the brightest clusters (--plots)")
    p.add_argument("--panel-snr", type=float, default=7.0, help="minimum S/N of a panel")
    p.add_argument("--dm-mark", type=float, default=None, help="reference DM drawn on the plots")
    p.set_defaults(func=_cmd_vb_search)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point of the ``lwagt`` command."""
    a = build_parser().parse_args(argv)
    level = logging.WARNING - 10 * min(a.verbose, 2)
    logging.basicConfig(level=level, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    if a.site:
        from ..config import load_site_config

        load_site_config(a.site).apply()
    return int(a.func(a))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
