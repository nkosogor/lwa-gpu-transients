import numpy as np
import pytest

from lwagt.core.channels import fft_relabel
from lwagt.timemachine.synth import pack_ci4
from lwagt.timemachine.tbf import TBFFile, align_files, fine_freqs, unpack_ci4, write_tbf


def _hdr(seq=1000, nchan=4, nstand=8, bw=4 * 196e6 / 8192, sfreq=60e6):
    return dict(nchan=nchan, nstand=nstand, npol=2, bw_hz=bw, sfreq=sfreq, seq=seq)


def test_tbf_header_timing_and_read(tmp_path):
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, (100, 4, 8, 2), dtype=np.uint8)
    write_tbf(tmp_path / "a.tbf", _hdr(seq=123456), raw)
    with TBFFile.open(tmp_path / "a.tbf") as f:
        h = f.header
        assert f.nsamp == 100 and h.sample_bytes == 64
        assert h.tstep == pytest.approx(8192 / 196e6)  # coarse sample time = nchan / bw
        assert h.tstart == pytest.approx(123456 * h.tstep)  # tstart = seq * nchan / bw
        assert np.allclose(h.coarse_freqs, 60e6 + np.arange(4) * 196e6 / 8192)
        assert np.array_equal(f.read(10, 5), raw[10:15])
        with pytest.raises(ValueError):
            f.read(98, 5)
        assert f.tend == pytest.approx(h.tstart + 100 * h.tstep)


def test_unpack_ci4():
    z = np.array([3 - 2j, -8 + 7j, 0 - 1j, -1 + 0j])
    b = pack_ci4(z)
    assert b[0] == (3 << 4) | (-2 & 15)  # real part in the high nibble
    assert np.array_equal(unpack_ci4(b), z.astype(np.complex64))
    assert np.allclose(unpack_ci4(b, scale=1 / 8), z / 8)


def test_fine_freqs_orders():
    from lwagt.timemachine.tbf.reader import TBFHeader

    cbw = 196e6 / 8192
    h = TBFHeader(nchan=3, nstand=2, npol=2, bw_hz=3 * cbw, sfreq=60e6, seq=0, hblock=0)
    sh = fine_freqs(h, 32, "shifted")
    ff = fine_freqs(h, 32, "fft")
    assert np.all(np.diff(sh) > 0)  # shifted labels are monotonic
    assert np.allclose(np.sort(ff), sh)
    assert sh[16] == pytest.approx(60e6) and ff[0] == pytest.approx(60e6)  # coarse centre
    # the core FFT-order fix maps "monotonic labels in FFT order" to the physical frequencies
    grid0 = sh[0] / 1e6
    wrong = grid0 + np.arange(96) * (cbw / 32) / 1e6  # FFT-ordered data labelled as if monotonic
    assert np.allclose(
        fft_relabel(wrong, 32, f0_mhz=grid0),
        np.concatenate([np.roll(sh[i * 32 : (i + 1) * 32], 16) for i in range(3)]) / 1e6,
    )


def test_align_files(tmp_path):
    hs, ns = [], []
    for seq, n in ((1000, 50), (1010, 60), (990, 55)):
        write_tbf(tmp_path / f"{seq}.tbf", _hdr(seq=seq), np.zeros((n, 4, 8, 2), np.uint8))
        with TBFFile.open(tmp_path / f"{seq}.tbf") as f:
            hs.append(f.header)
            ns.append(f.nsamp)
    seq0, offs, n = align_files(hs, ns)
    assert seq0 == 1010 and offs == [10, 0, 20] and n == 35
