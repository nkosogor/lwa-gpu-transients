import numpy as np
import pytest

from lwagt.core.io import read_raw
from lwagt.voltagebeam.channelize import (
    ChannelizeConfig,
    channel_freqs,
    channelize_drx,
    is_smooth,
    nchan_for_dm,
    smooth_fft_length,
    stokes_i_spectra,
)
from lwagt.voltagebeam.io import PsrfitsFile, encode_drx_frames

SRATE = 19.6e6


def test_fft_lengths():
    assert is_smooth(26880) and not is_smooth(26768) and not is_smooth(60608)
    assert smooth_fft_length(26768) == 26880
    assert smooth_fft_length(60608) == 60750  # 2 3^5 5^3
    n = nchan_for_dm(57.1, 19.6, 56.0)
    assert is_smooth(n) and n % 2 == 0 and 25000 < n < 40000


def test_channel_freqs_order():
    f = channel_freqs(8, 8e6, 50e6)
    assert np.allclose(f, 50.0 + (np.arange(8) - 4) * 1.0) and np.all(np.diff(f) > 0)


def _tone_streams(n, nfft, k_tone, seed=0):
    """Streams with a tone in fftshifted channel k_tone (plus noise), integer 4-bit values."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    tone = 5 * np.exp(2j * np.pi * (k_tone - nfft // 2) * t / nfft)
    out = {}
    for s in range(4):
        z = tone * (1 if s % 2 == 0 else 1j) + rng.normal(0, 1, n) + 1j * rng.normal(0, 1, n)
        out[s] = np.clip(np.rint(z.real), -8, 7) + 1j * np.clip(np.rint(z.imag), -8, 7)
    return out


@pytest.mark.parametrize("nfft,nsblk", [(256, 64), (96, 512)])
def test_channelize_matches_numpy_fft(tmp_path, nfft, nsblk):
    n = 4096 * 24
    S = _tone_streams(n, nfft, k_tone=nfft // 2 + 7)
    drop = [13, 77]
    fr = encode_drx_frames(S, {1: 50e6, 2: 70e6}, decim=10, t0=10**12, drop=drop, shuffle_seed=1)
    fr.tofile(tmp_path / "x.drx")
    cfg = ChannelizeConfig(nfft=nfft, nsblk=nsblk, fdec=4, tdec=4, batch=64, margin=4)
    res = channelize_drx(tmp_path / "x.drx", cfg, tmp_path / "fb", tmp_path / "pf", backend="numpy")
    assert res.late_frames == 0 and res.bad_frames == 0
    # reference: the same streams with the dropped frames zeroed (frame i = time i // 4 of stream i % 4)
    Z = {s: S[s].astype(np.complex64) for s in S}
    for i in drop:
        Z[i % 4][(i // 4) * 4096 : (i // 4 + 1) * 4096] = 0
    nuse = res.nsub * nsblk * nfft
    for t, (sx, sy), fc in ((1, (0, 1), 50e6), (2, (2, 3), 70e6)):
        ref = stokes_i_spectra(Z[sx][:nuse], Z[sy][:nuse], nfft)
        # exact channel labels and order: the tone is in channel nfft // 2 + 7 at fc + 7 srate / nfft
        f = channel_freqs(nfft, 196e6 / 10, fc)
        assert np.argmax(ref.mean(0)) == nfft // 2 + 7
        pf = PsrfitsFile.open(tmp_path / f"pf_t{t}.fits")
        assert pf.nrows == res.nsub and np.allclose(pf.read_row(0)["freq"], f, rtol=0, atol=1e-6)
        for k in range(res.nsub):
            r = pf.read_row(k)
            x = pf.dequantise(r)
            assert np.all(np.abs(x - ref[k * nsblk : (k + 1) * nsblk]) <= 0.5 * r["scl"][0][None, :] * 1.001 + 1e-3)
        pf.close()
        b = read_raw(tmp_path / f"fb_t{t}.f16")
        nco = nfft // 4
        dec = ref[:, : nco * 4].reshape(-1, nco, 4).sum(2).reshape(-1, 4, nco).sum(1) / (16 * nfft)
        assert b.data.shape == (nco, res.nsub * nsblk // 4)
        assert np.allclose(b.freqs, f.reshape(nco, 4).mean(1)[::-1])  # descending rows
        assert np.allclose(b.physical()[::-1].T, dec, rtol=2e-3, atol=1e-3)
        assert b.meta["chan_bw_mhz"] == pytest.approx(4 * 19.6 / nfft)
    assert res.missing_frac[0][1] > 0  # stream T1Y lost a frame in sub-integration 0


def test_channelize_errors(tmp_path):
    fr = encode_drx_frames(_tone_streams(4096 * 2, 64, 3), {1: 50e6, 2: 70e6})
    fr.tofile(tmp_path / "x.drx")
    with pytest.raises(ValueError):
        channelize_drx(tmp_path / "x.drx", ChannelizeConfig(nfft=100, nsblk=10), tmp_path / "fb", backend="numpy")
    with pytest.raises(ValueError):  # too short for one sub-integration
        channelize_drx(tmp_path / "x.drx", ChannelizeConfig(nfft=4096, nsblk=4096), tmp_path / "fb", backend="numpy")
