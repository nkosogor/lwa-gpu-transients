import numpy as np
import pytest

from _helpers import small_array
from lwagt.core.io import read_raw
from lwagt.timemachine.beamform import (
    allsky_grid,
    beam_weights,
    beamform_reference,
    beamform_tbf,
    dequantize,
    geometric_delays,
    hex_grid,
    lm_to_enu,
    make_beamformer,
    quantize_i8,
    quantize_s4,
    register_engine,
)
from lwagt.timemachine.beamform.engine import ENGINES, NumpyBeamformer
from lwagt.timemachine.synth import synth_tbf
from lwagt.timemachine.tbf import TBFFile, unpack_ci4, write_tbf

CBW = 196e6 / 8192


def test_geometric_delays():
    enu = small_array(8)
    d = geometric_delays(enu, lm_to_enu([0.0, 0.3], [0.0, -0.2]))
    assert d.shape == (2, 8) and np.all(d >= 0) and np.allclose(d.min(1), 0)
    assert np.allclose(d[0], 0)  # zenith: delays are relative to the zenith, r . (s - z) = 0
    proj = enu @ (lm_to_enu(0.3, -0.2)[0] - [0, 0, 1]) / 299792458.0
    assert np.allclose(d[1], proj.max() - proj)


def test_hex_grid_northern_edge():
    l, m = hex_grid(0.1, 1.0)
    assert np.hypot(l, m).max() <= 1.0
    assert m.max() > 0.95 and m.min() < -0.95  # rows reach both edges (row count from the row spacing)
    assert abs(m.max() + m.min()) < 1e-9
    l, m, e = allsky_grid(75.0, 20.0, 0.9)
    assert len(l) == 15469 and np.allclose(np.linalg.norm(e, axis=1), 1)
    assert np.all(np.arcsin(e[:, 2]) >= np.deg2rad(20.0) - 1e-9)


def test_quantized_layouts_match_complex_product():
    rng = np.random.default_rng(0)
    W = (rng.normal(size=(2, 2, 3, 32)) + 1j * rng.normal(size=(2, 2, 3, 32))).astype(np.complex64)
    x = (rng.integers(-8, 8, 32) + 1j * rng.integers(-8, 8, 32)).astype(np.complex64)
    for q, qmax in ((quantize_i8, 127), (quantize_s4, 7)):
        Wq, Q = q(W)
        Wd = dequantize(W, qmax)
        want = (Wd[1, 0] @ x) * Q  # beams of channel 1, pol 0
        if qmax == 127:
            a = np.empty(64, np.int64)
            a[0::2], a[1::2] = x.real, x.imag
            got = Wq[1, 0].astype(np.int64) @ a
        else:  # unpack the nibbles: low = Im x weight, high = Re x weight
            b = Wq[1, 0].astype(np.int64)
            lo, hi = ((b & 15) ^ 8) - 8, ((b >> 4) ^ 8) - 8
            got = hi @ x.real.astype(np.int64) + lo @ x.imag.astype(np.int64)
        assert np.allclose(got[0::2] + 1j * got[1::2], want, atol=1e-3)


def test_reference_beam_points_at_source():
    enu = small_array(16)
    freqs = 60e6 + np.arange(4) * CBW
    s0 = lm_to_enu(0.2, 0.1)[0]
    raw = synth_tbf(2048, freqs, enu, s0, tstep=4 / (4 * CBW), width=1.0, snr_amp=2.0)
    dirs = np.vstack([s0, lm_to_enu(-0.2, -0.3)])
    W = beam_weights(freqs, geometric_delays(enu, dirs))
    P = beamform_reference(raw, W, nup=32)
    assert P.shape == (2, 64, 128)
    assert P[0].mean() > 3 * P[1].mean()
    # brute force for one fine channel: FFT of the coarse-channel beam voltage
    x = unpack_ci4(raw, 1 / 8)
    v = np.einsum("tsp,ps->pt", x[:, 2].astype(np.complex128), W[2, :, 0].astype(np.complex128))
    F = np.fft.fft(v.reshape(2, -1, 32), axis=-1)
    want = (np.abs(F) ** 2).sum(0)[:, (5 - 16) % 32]
    assert np.allclose(P[0, :, 2 * 32 + 5], want, rtol=1e-4)


def test_reference_averaging():
    enu = small_array(8)
    raw = np.random.default_rng(3).integers(0, 256, (512, 2, 8, 2), dtype=np.uint8)
    W = beam_weights([60e6, 60e6 + CBW], geometric_delays(enu, lm_to_enu([0.0], [0.0])))
    P1 = beamform_reference(raw, W, nup=32)
    P = beamform_reference(raw, W, nup=32, tavg=4, favg=2)
    assert np.allclose(P, P1.reshape(1, 4, 4, 32, 2).mean(axis=(2, 4)), rtol=1e-5)


def test_engine_registry_and_numpy_engine():
    bf = make_beamformer("numpy", 2, 8, nup=32)
    assert isinstance(bf, NumpyBeamformer) and bf.nfreq_out == 64
    with pytest.raises(ValueError):
        make_beamformer("nope", 2, 8)
    register_engine("mine", lambda *a, **k: NumpyBeamformer(*a, **k))
    try:
        assert make_beamformer("mine", 2, 8).name == "numpy"
    finally:
        ENGINES.pop("mine")


def test_beamform_tbf_writes_raw_beams(tmp_path):
    enu = small_array(8)
    freqs = 60e6 + np.arange(2) * CBW
    s0 = lm_to_enu(0.1, 0.0)[0]
    raw = synth_tbf(1024, freqs, enu, s0, tstep=2 / (2 * CBW), width=1.0, snr_amp=1.0)
    write_tbf(tmp_path / "x.tbf", dict(nchan=2, nstand=8, npol=2, bw_hz=2 * CBW, sfreq=60e6, seq=10**12), raw)
    outs = beamform_tbf(tmp_path / "x.tbf", np.vstack([s0]), enu, tmp_path / "bm", engine="numpy", block=256, nup=32)
    b = read_raw(outs[0])
    assert b.data.shape == (64, 32) and np.all(np.diff(b.freqs) < 0)
    with TBFFile.open(tmp_path / "x.tbf") as f:
        assert b.tsamp == pytest.approx(32 * f.header.tstep)
        ref = beamform_reference(f.read(0, 1024), beam_weights(freqs, geometric_delays(enu, np.vstack([s0]))))
    assert np.allclose(b.physical()[::-1].T, ref[0], rtol=3e-3)
