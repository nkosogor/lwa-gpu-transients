"""GPU voltage-beam channeliser and search (auto-skipped without a GPU)."""

import numpy as np
import pytest

from _helpers import VB_NFFT, make_vb_drx
from lwagt.core.io import read_raw
from lwagt.voltagebeam.channelize import ChannelizeConfig, channelize_drx
from lwagt.voltagebeam.io import PsrfitsFile, psrfits_to_raw
from lwagt.voltagebeam.search import VBSearchConfig, search_raw_file

pytestmark = pytest.mark.gpu


def test_gpu_channelizer_matches_numpy(tmp_path):
    make_vb_drx(tmp_path / "p.drx")
    cfg = ChannelizeConfig(nfft=VB_NFFT, nsblk=1024, fdec=1, tdec=2)
    channelize_drx(tmp_path / "p.drx", cfg, tmp_path / "g", tmp_path / "gp", backend="gpu")
    channelize_drx(tmp_path / "p.drx", cfg, tmp_path / "c", tmp_path / "cp", backend="numpy")
    for t in (1, 2):
        a, b = read_raw(tmp_path / f"g_t{t}.f16"), read_raw(tmp_path / f"c_t{t}.f16")
        assert np.allclose(a.physical(), b.physical(), rtol=2e-3, atol=1e-3)
        pa, pb = PsrfitsFile.open(tmp_path / f"gp_t{t}.fits"), PsrfitsFile.open(tmp_path / f"cp_t{t}.fits")
        ca, cb = pa.read_row(1)["data"], pb.read_row(1)["data"]
        assert np.mean(ca == cb) > 0.999 and np.abs(ca.astype(int) - cb).max() <= 1  # fp32 rounding only


def test_gpu_search_chain(tmp_path):
    """Recommended chain (high-pass + full RFI chain + dedispersion) keeps a moderately bright pulse."""
    pulse = make_vb_drx(tmp_path / "p.drx", amp=1.0)
    cfg = ChannelizeConfig(nfft=256, nsblk=256, fdec=2, tdec=1, tunings=(1,))
    channelize_drx(tmp_path / "p.drx", cfg, tmp_path / "g", backend="gpu")
    kw = dict(dm_max=100, highpass_s=2.0, wmax=0.3, backend="gpu")
    full, _ = search_raw_file(tmp_path / "g_t1.f16", tmp_path / "s", VBSearchConfig(**kw))
    bare, _ = search_raw_file(tmp_path / "g_t1.f16", tmp_path / "b", VBSearchConfig(rfi_preset=None, **kw))
    c = full.clusters[0]
    assert c["snr"] > 11 and abs(c["dm"] - pulse.dm) < 2.0 and abs(c["time"] - pulse.t0) < 0.05
    assert c["snr"] > 0.85 * bare.clusters[0]["snr"]


def test_psrfits_to_raw_gpu_matches_numpy(tmp_path):
    make_vb_drx(tmp_path / "p.drx")
    cfg = ChannelizeConfig(nfft=VB_NFFT, nsblk=1024, tunings=(1,))
    channelize_drx(tmp_path / "p.drx", cfg, None, tmp_path / "pf", backend="gpu")
    a = read_raw(psrfits_to_raw(tmp_path / "pf_t1.fits", tmp_path / "a.f16", fdec=4, tdec=4, backend="gpu"))
    b = read_raw(psrfits_to_raw(tmp_path / "pf_t1.fits", tmp_path / "b.f16", fdec=4, tdec=4, backend="numpy"))
    assert np.allclose(a.physical(), b.physical(), rtol=2e-3, atol=1e-3)
