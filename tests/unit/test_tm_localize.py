import numpy as np
import pytest

from _helpers import small_array
from lwagt.timemachine.beamform import lm_to_enu
from lwagt.timemachine.localize import (
    Imager,
    dft_image,
    fit_gauss2d,
    frame_offset,
    frame_tie,
    gauss2d,
    localize,
    solve_gains,
    stokes_i,
    tangent_grid,
    tangent_offsets,
)
from lwagt.timemachine.synth import synth_tbf
from lwagt.timemachine.tbf.reader import TBFHeader
from lwagt.timemachine.xcorr import Visibilities, correlate, correlate_onoff, sample_span

CBW = 196e6 / 8192
NCH = 8


@pytest.fixture(scope="module")
def pulse_dump():
    enu = small_array(24)
    h = TBFHeader(nchan=NCH, nstand=24, npol=2, bw_hz=NCH * CBW, sfreq=60e6, seq=10**12, hblock=0)
    s0 = lm_to_enu(0.12, -0.05)[0]
    raw = synth_tbf(8192, h.coarse_freqs, enu, s0, tstep=h.tstep, t_pulse=0.1, dm=2.0, width=0.02, snr_amp=0.5, seed=2)
    return enu, h, s0, raw


@pytest.mark.parametrize("nup", [1, 4])
def test_onoff_imaging_recovers_source(pulse_dump, nup):
    enu, h, s0, raw = pulse_dump
    t_ref, f_ref = h.tstart + 0.11, h.coarse_freqs.max() / 1e6
    offs = [(-0.08, -0.03), (0.03, 0.08)]
    on, off, d = correlate_onoff(raw, h, 0, 2.0, t_ref, f_ref, 0.02, offs, nup=nup)
    assert np.all(off.nsamp > on.nsamp) and d.vis.shape == (NCH, 2, 24 * 25 // 2)
    lo, hi = sample_span(h, 2.0, t_ref, f_ref, offs, nup)
    assert 0 <= lo < hi <= 8192
    g = np.ones((NCH, 48), np.complex64)
    res = localize([d], [g], enu, lm_to_enu(0.1, -0.03)[0], half_deg=6, npix=61)
    assert np.linalg.norm(res["direction"] - s0) < 2e-3
    assert res["snr"] > 50


def test_onoff_wrong_dm_loses_pulse(pulse_dump):
    enu, h, s0, raw = pulse_dump
    t_ref, f_ref = h.tstart + 0.11, h.coarse_freqs.max() / 1e6
    offs = [(-0.08, -0.03), (0.03, 0.08)]
    g = np.ones((NCH, 48), np.complex64)
    good = localize([correlate_onoff(raw, h, 0, 2.0, t_ref, f_ref, 0.02, offs)[2]], [g], enu, s0, half_deg=4, npix=41)
    bad = localize([correlate_onoff(raw, h, 0, 20.0, t_ref, f_ref, 0.02, offs)[2]], [g], enu, s0, half_deg=4, npix=41)
    assert bad["image"].max() < 0.3 * good["image"].max()


def test_keep_fine_and_normalisation(pulse_dump):
    _enu, h, _s0, raw = pulse_dump
    a = correlate(raw, h, 0, 0.0, h.tstart + 0.15, 60.0, [(0.0, 0.03)], nup=1)
    b = correlate(raw, h, 0, 0.0, h.tstart + 0.15, 60.0, [(0.0, 0.03)], nup=4)
    c = correlate(raw, h, 0, 0.0, h.tstart + 0.15, 60.0, [(0.0, 0.03)], nup=4, keep_fine=True)
    auto = a.bl_i == a.bl_j
    assert np.allclose(b.vis[:, :, auto].real, a.vis[:, :, auto].real, rtol=0.05)  # same scale as nup = 1
    assert c.vis.shape[0] == 4 * NCH and np.allclose(c.vis.reshape(NCH, 4, 2, -1).mean(1), b.vis, rtol=1e-4, atol=1e-6)


def test_imager_matches_exact_dft():
    rng = np.random.default_rng(0)
    enu = small_array(10)
    iu, ju = np.triu_indices(10, 1)
    f = 60e6 + np.arange(16) * CBW
    V = (rng.normal(size=(16, len(iu))) + 1j * rng.normal(size=(16, len(iu)))).astype(np.complex64)
    w = np.ones((16, len(iu)), np.float32)
    _, _, sv = tangent_grid(lm_to_enu(0.1, 0.2)[0], 10.0, 9)
    b = enu[iu] - enu[ju]
    assert np.allclose(Imager(osamp=32).image([(f, V, w)], sv, b), dft_image([(f, V, w)], sv, b), atol=2e-3)


def test_tangent_grid_roundtrip():
    c = lm_to_enu(0.3, -0.4)[0]
    X, Y, sv = tangent_grid(c, 2.0, 5)
    x, y = tangent_offsets(c, sv)
    assert np.allclose(x, X.ravel()) and np.allclose(y, Y.ravel())
    _Xz, _Yz, svz = tangent_grid([0, 0, 1.0], 1.0, 3)
    assert svz[5, 0] > 0 and abs(svz[5, 1]) < 1e-12  # +x = east at the zenith
    assert svz[7, 1] > 0  # +y = north at the zenith


def _point_vis(enu, f, dirs, flux, gains_app, noise=0.0, seed=0):
    """Visibilities V = G M G^H of point sources (apparent gains G (C, NA, 2))."""
    rng = np.random.default_rng(seed)
    NA = len(enu)
    iu, ju = np.triu_indices(NA)
    E = np.exp(2j * np.pi * f[:, None, None] * (enu @ (dirs - [0, 0, 1.0]).T)[None] / 299792458.0)  # (C, NA, S)
    M = np.einsum("cps,cqs,s->cpq", E, E.conj(), flux)
    vis = np.empty((len(f), 2, len(iu)), np.complex64)
    for p in range(2):
        G = gains_app[:, :, p]
        R = G[:, :, None] * M * G.conj()[:, None, :] + 100 * np.eye(NA)[None]
        vis[:, p] = R[:, iu, ju] + noise * (
            rng.normal(size=(len(f), len(iu))) + 1j * rng.normal(size=(len(f), len(iu)))
        )
    auto = np.full((len(f), 2 * NA), 100.0, np.float32)
    return Visibilities(f, vis, np.full(len(f), 1000.0), iu, ju, auto)


def test_solve_gains_outriggers():
    rng = np.random.default_rng(4)
    core = small_array(16, seed=5, extent=25.0)
    outr = np.c_[rng.uniform(-300, 300, (8, 2)), np.zeros(8)]
    enu = np.vstack([core, outr])
    NA = len(enu)
    fixed = np.arange(NA) < 16
    f = 60e6 + np.arange(32) * CBW
    dirs = lm_to_enu([0.1, -0.4, 0.5], [0.2, 0.3, -0.5])
    flux = np.array([10.0, 6.0, 4.0])
    # true apparent gains: core known (amplitude/phase), outriggers with a delay + phase per antenna and pol
    amp = rng.uniform(0.8, 1.2, (NA, 2))
    ph0 = rng.uniform(-np.pi, np.pi, (NA, 2))
    tau = np.where(fixed[:, None], 0.0, rng.uniform(-2e-6, 2e-6, (NA, 2)))
    G = amp[None] * np.exp(1j * (ph0[None] + 2 * np.pi * tau[None] * (f - f.mean())[:, None, None]))
    vis = _point_vis(enu, f, dirs, flux, G, noise=0.05)
    g0 = np.zeros((32, NA, 2), np.complex64)
    g0[:, fixed] = 1.0 / G[:, fixed]
    gains, diag = solve_gains(vis, enu, dirs, g0.reshape(32, 2 * NA), fixed, bmin=60.0, bfit=10.0)
    gs = gains.reshape(32, NA, 2)
    assert diag["good"][:, ~fixed].all()
    err = np.abs(gs[:, ~fixed] * G[:, ~fixed] - 1)
    assert np.median(err) < 0.05
    assert np.allclose(diag["fluxes"][:, 0], 10.0, rtol=0.05)
    assert np.allclose(gs[:, fixed], g0[:, fixed])


def test_stokes_i_and_frame_tie(pulse_dump):
    enu, h, s0, _raw = pulse_dump
    f = h.coarse_freqs
    vis = _point_vis(enu, f, s0[None], np.array([1.0]), np.ones((NCH, 24, 2)))
    g = np.ones((NCH, 48), np.complex64)
    I, w = stokes_i(vis, g)
    assert np.all(w[:, vis.bl_i == vis.bl_j] == 0) and I.shape == (NCH, vis.vis.shape[2])
    s1 = lm_to_enu(0.12 + 0.01, -0.05 - 0.005)[0]
    vis1 = _point_vis(enu, f, s1[None], np.array([1.0]), np.ones((NCH, 24, 2)))  # frame shifted by (0.01, -0.005)
    g2 = frame_tie(g, f, enu, 0.01, -0.005)
    I2, w2 = stokes_i(vis1, g2)
    X, Y, sv = tangent_grid(s0, 3.0, 61)
    img = dft_image([(f, I2, w2)], sv, enu[vis.bl_i] - enu[vis.bl_j]).reshape(X.shape)
    fit = fit_gauss2d(img, X, Y)
    assert abs(fit["x"]) < 0.05 and abs(fit["y"]) < 0.05  # back at s0 (deg)
    off = frame_offset([s1, s1], [s0, s0], snr=[10, 20])
    assert off["dl"] == pytest.approx(s1[0] - s0[0]) and off["dm"] == pytest.approx(s1[1] - s0[1])


def test_fit_gauss2d():
    x = np.linspace(-2, 2, 81)
    X, Y = np.meshgrid(x, x)
    img = gauss2d((X, Y), 5.0, 0.3, -0.2, 0.4, 0.25, 0.3, 0.1)
    r = fit_gauss2d(img + np.random.default_rng(0).normal(0, 0.01, img.shape), X, Y)
    assert r["x"] == pytest.approx(0.3, abs=1e-3) and r["y"] == pytest.approx(-0.2, abs=1e-3)
    assert r["peak"] == pytest.approx(5.1, abs=0.02)
    assert sorted([r["fwhm_a"], r["fwhm_b"]]) == pytest.approx([2.3548 * 0.25, 2.3548 * 0.4], rel=1e-2)
