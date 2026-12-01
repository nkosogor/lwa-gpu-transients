"""GPU beamformer engines against the NumPy reference (auto-skipped without a GPU)."""

import numpy as np
import pytest

from _helpers import small_array
from lwagt.timemachine.beamform import (
    beam_weights,
    beamform_reference,
    dequantize,
    geometric_delays,
    lm_to_enu,
    make_beamformer,
)

pytestmark = pytest.mark.gpu
CBW = 196e6 / 8192


def _case(nst=32, nchan=3, nbeam=5, T=1024, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (T, nchan, nst, 2), dtype=np.uint8)
    enu = small_array(nst, seed=seed)
    gains = (rng.uniform(0.5, 1.5, (nchan, nst, 2)) * np.exp(1j * rng.uniform(-3, 3, (nchan, nst, 2)))).astype(
        np.complex64
    )
    dirs = lm_to_enu(rng.uniform(-0.5, 0.5, nbeam), rng.uniform(-0.5, 0.5, nbeam))
    W = beam_weights(60e6 + np.arange(nchan) * CBW, geometric_delays(enu, dirs), gains)
    return raw, W


@pytest.mark.parametrize("engine,qmax", [("int8", 127), ("int4", 7)])
@pytest.mark.parametrize("nup,tavg,favg", [(32, 1, 1), (32, 4, 2), (32, 2, 1), (32, 8, 4), (128, 1, 1), (128, 2, 4)])
def test_tensor_core_engine_matches_reference(engine, qmax, nup, tavg, favg):
    cp = pytest.importorskip("cupy")
    raw, W = _case(T=128 * 8)
    bf = make_beamformer(engine, W.shape[0], W.shape[3], nup=nup, tavg=tavg, favg=favg)
    bf.set_weights(W)
    P = cp.asnumpy(bf.form(cp.asarray(raw)))
    ref = beamform_reference(raw, dequantize(W, qmax), nup, tavg, favg)
    assert P.shape == ref.shape
    assert np.allclose(P, ref, rtol=2e-4, atol=1e-6 * ref.max())


@pytest.mark.parametrize("nup", [32, 64, 128])
def test_generic_engine_matches_reference(nup):
    cp = pytest.importorskip("cupy")
    raw, W = _case(nst=20, T=512)
    bf = make_beamformer("generic", W.shape[0], W.shape[3], nup=nup, tavg=2, favg=2)
    bf.set_weights(W)
    P = cp.asnumpy(bf.form(raw))
    assert np.allclose(P, beamform_reference(raw, W, nup, 2, 2), rtol=1e-4, atol=1e-6)


def test_many_beams_padding():
    cp = pytest.importorskip("cupy")
    raw, W = _case(nbeam=130, nchan=2, T=256)
    bf = make_beamformer("int4", 2, 32, nup=32)
    bf.set_weights(W)
    P = cp.asnumpy(bf.form(raw))
    assert P.shape[0] == 130
    assert np.allclose(P, beamform_reference(raw, dequantize(W, 7), 32), rtol=2e-4, atol=1e-6 * P.max())
