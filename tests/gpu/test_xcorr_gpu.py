"""GPU correlator, imager and localisation (auto-skipped without a GPU)."""

import numpy as np
import pytest

from _helpers import small_array
from lwagt.timemachine.beamform import lm_to_enu
from lwagt.timemachine.localize import Imager, localize, tangent_grid
from lwagt.timemachine.synth import synth_tbf
from lwagt.timemachine.tbf.reader import TBFHeader
from lwagt.timemachine.xcorr import correlate_onoff

pytestmark = pytest.mark.gpu
CBW = 196e6 / 8192


@pytest.mark.parametrize("nup", [1, 8])
def test_gpu_correlator_and_imager(nup):
    cp = pytest.importorskip("cupy")
    enu = small_array(32)
    h = TBFHeader(nchan=8, nstand=32, npol=2, bw_hz=8 * CBW, sfreq=60e6, seq=10**12, hblock=0)
    s0 = lm_to_enu(-0.2, 0.15)[0]
    raw = synth_tbf(8192, h.coarse_freqs, enu, s0, tstep=h.tstep, t_pulse=0.1, dm=3.0, width=0.02, snr_amp=0.4)
    args = (h, 0, 3.0, h.tstart + 0.11, h.coarse_freqs.max() / 1e6, 0.02, [(-0.08, -0.03), (0.03, 0.08)])
    _, _, dc = correlate_onoff(cp.asarray(raw), *args, nup=nup)
    _, _, dn = correlate_onoff(raw, *args, nup=nup)
    assert np.allclose(dc.vis, dn.vis, rtol=1e-4, atol=1e-5) and np.array_equal(dc.nsamp, dn.nsamp)
    g = np.ones((8, 64), np.complex64)
    res = localize([dc], [g], enu, lm_to_enu(-0.18, 0.12)[0], half_deg=6, npix=61, xp=cp)
    assert np.linalg.norm(res["direction"] - s0) < 2e-3
    _, _, sv = tangent_grid(s0, 5.0, 11)
    from lwagt.timemachine.localize import stokes_i

    I, w = stokes_i(dn, g)
    b = enu[dn.bl_i] - enu[dn.bl_j]
    assert np.allclose(
        Imager(cp).image([(dn.freqs_hz, I, w)], sv, b), Imager(np).image([(dn.freqs_hz, I, w)], sv, b), atol=1e-6
    )
