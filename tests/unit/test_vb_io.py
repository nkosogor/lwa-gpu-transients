import os

import numpy as np
import pytest

from lwagt.voltagebeam.io import (
    DRX_FRAME_BYTES,
    DRXFile,
    PsrfitsFile,
    PsrfitsWriter,
    encode_drx_frames,
    parse_drx_headers,
    psrfits_to_raw,
    quantise_8bit,
    unpack_ci4_lut,
)
from lwagt.voltagebeam.io.fits import format_card, header_bytes, parse_value, read_header


def _streams(n, seed=0):
    rng = np.random.default_rng(seed)
    return {s: rng.integers(-8, 8, n) + 1j * rng.integers(-8, 8, n) for s in range(4)}


def test_drx_headers_and_unpack_roundtrip(tmp_path):
    S = _streams(4096 * 3)
    fr = encode_drx_frames(S, {1: 50e6, 2: 70e6}, decim=10, t0=123 * 4096 * 10, beam=2)
    assert fr.shape == (12, DRX_FRAME_BYTES)
    h = parse_drx_headers(fr)
    assert np.all(h["sync"] == 0xDEC0DE5C)
    assert list(h["tuning"][:4]) == [1, 1, 2, 2] and list(h["pol"][:4]) == [0, 1, 0, 1]
    assert np.all(h["beam"] == 2) and np.all(h["decim"] == 10)
    assert np.allclose(h["freq_hz"][h["tuning"] == 2], 70e6, atol=0.1)
    lut = unpack_ci4_lut()
    assert np.array_equal(lut[fr[2, 32:]], S[2][:4096].astype(np.complex64))  # I in the high nibble
    fr.tofile(tmp_path / "x.drx")
    with DRXFile.open(tmp_path / "x.drx") as d:
        assert d.srate == pytest.approx(19.6e6) and d.tunings == [1, 2] and d.beam == 2
        assert d.t0 == 123 * 4096 * 10 and d.frames_per_stream == 3
        assert sum(len(c) for c in d.iter_chunks(5)) == 12


def test_drx_start_is_first_complete_frame_set(tmp_path):
    S = _streams(4096 * 4)
    fr = encode_drx_frames(S, {1: 50e6, 2: 70e6}, decim=10, t0=0, drop=[0, 1])  # first frame of T1X, T1Y missing
    fr.tofile(tmp_path / "x.drx")
    with DRXFile.open(tmp_path / "x.drx") as d:
        assert d.t0 == 4096 * 10


def test_drx_rejects_unaligned(tmp_path):
    (tmp_path / "bad.drx").write_bytes(os.urandom(DRX_FRAME_BYTES * 2))
    with pytest.raises(ValueError):
        DRXFile.open(tmp_path / "bad.drx")


def test_fits_cards():
    assert len(format_card("NAXIS", 2, "x")) == 80
    assert parse_value(format_card("A", "it's")[10:].decode()) == "it's"
    assert parse_value(format_card("B", True)[10:].decode()) is True
    assert parse_value(format_card("C", 1.5e-7)[10:].decode()) == pytest.approx(1.5e-7)
    assert parse_value(format_card("D", 12)[10:].decode()) == 12
    assert len(header_bytes([("SIMPLE", True, "")])) == 2880


def test_psrfits_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    nchan, nsblk, nrow = 48, 32, 3
    f = 60.0 + np.arange(nchan) * 0.01
    spec = rng.chisquare(4, (nrow, nsblk, nchan)).astype(np.float32) * 100
    with PsrfitsWriter(tmp_path / "x.fits", f, nsblk, 1e-3, 1.7e9, ra_deg=83.6, dec_deg=22.0, source="TEST") as w:
        for k in range(nrow):
            w.write(*quantise_8bit(spec[k]))
    fd = os.open(tmp_path / "x.fits", os.O_RDONLY)
    prim, _ = read_header(fd)
    os.close(fd)
    assert prim["OBS_MODE"] == "SEARCH" and prim["SRC_NAME"] == "TEST" and prim["RA"].startswith("05:34:")
    with PsrfitsFile.open(tmp_path / "x.fits") as pf:
        assert (pf.nchan, pf.nsblk, pf.nrows, pf.npol) == (nchan, nsblk, nrow, 1)
        assert pf.tbin == pytest.approx(1e-3)
        assert pf.start_mjd == pytest.approx(40587 + 1.7e9 / 86400, abs=1e-9)
        assert (tmp_path / "x.fits").stat().st_size % 2880 == 0
        for k in range(nrow):
            r = pf.read_row(k)
            assert np.allclose(r["freq"], f)
            x = pf.dequantise(r)
            step = r["scl"][0]
            assert np.all(np.abs(x - spec[k]) <= 0.5 * step[None, :] + 1e-3)
            assert r["offs_sub"] == pytest.approx((k + 0.5) * nsblk * 1e-3)


def test_psrfits_to_raw(tmp_path):
    from lwagt.core.io import read_raw

    rng = np.random.default_rng(1)
    nchan, nsblk, nrow = 256, 64, 4
    f = 50.0 + np.arange(nchan) * 0.01
    bp = 1 + 0.5 * np.sin(np.arange(nchan) / 20.0)
    with PsrfitsWriter(tmp_path / "x.fits", f, nsblk, 1e-3, 1.7e9) as w:
        for _ in range(nrow):
            s = rng.chisquare(4, (nsblk, nchan)) * bp
            s[:, 100] *= 30  # narrow-band RFI
            w.write(*quantise_8bit(s.astype(np.float32)))
    raw = read_raw(psrfits_to_raw(tmp_path / "x.fits", tmp_path / "x.f16", fdec=4, tdec=2, backend="numpy"))
    assert raw.data.shape == (64, nrow * nsblk // 2)
    assert np.all(np.diff(raw.freqs) < 0)
    x = raw.physical()
    good = x[np.abs(x).sum(1) > 0]
    assert abs(np.median(good) - 1.0) < 0.15  # bandpass divided out
    assert x[np.argmin(np.abs(raw.freqs - f[100]))].std() < 1.0  # RFI channel flagged / averaged out
    assert raw.meta["tdec"] == 2 and raw.meta["static_bad"] >= 16
