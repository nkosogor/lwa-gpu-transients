"""k-tiled int4 engine: bit-identity with "int4", N = 128 / dual output, RFI / int8 epilogue vs the core prep pass."""

import numpy as np
import pytest

from _helpers import small_array
from lwagt.timemachine.beamform import (
    LEVELS,
    beam_weights,
    beamform_reference,
    dequantize,
    geometric_delays,
    levels_reference,
    lm_to_enu,
    make_beamformer,
)

pytestmark = pytest.mark.gpu
CBW = 196e6 / 8192


def _case(nst=64, nchan=3, nbeam=70, T=1024, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (T, nchan, nst, 2), dtype=np.uint8)
    enu = small_array(nst, seed=seed)
    gains = (rng.uniform(0.5, 1.5, (nchan, nst, 2)) * np.exp(1j * rng.uniform(-3, 3, (nchan, nst, 2)))).astype(
        np.complex64
    )
    dirs = lm_to_enu(rng.uniform(-0.5, 0.5, nbeam), rng.uniform(-0.5, 0.5, nbeam))
    W = beam_weights(60e6 + np.arange(nchan) * CBW, geometric_delays(enu, dirs), gains)
    return raw, W


def _engine(W, nup=32, favg=1, device=0):
    bf = make_beamformer("int4kt", W.shape[0], W.shape[3], nup=nup, favg=favg, device=device)
    bf.set_weights(W)
    return bf


def _bits(x):
    return np.ascontiguousarray(x).view(np.int32)


@pytest.mark.parametrize("favg", [1, 2, 4])
def test_fp32_bit_identical_to_int4(favg):
    cp = pytest.importorskip("cupy")
    raw, W = _case()
    old = make_beamformer("int4", W.shape[0], W.shape[3], nup=32, favg=favg)
    old.set_weights(W)
    a = cp.asnumpy(old.form(cp.asarray(raw)))
    b = cp.asnumpy(_engine(W, favg=favg).form(cp.asarray(raw)))
    assert a.shape == b.shape == (70, 32, 3 * 32 // favg)
    assert np.array_equal(_bits(a), _bits(b))


def test_n128_and_dual_output():
    cp = pytest.importorskip("cupy")
    raw, W = _case(T=2048)
    bf32, bf128 = _engine(W), _engine(W, nup=128)
    P128 = cp.asnumpy(bf128.form(raw))
    ref = beamform_reference(raw, dequantize(W, 7), 128)  # float64 FFT, fftshifted
    assert P128.shape == ref.shape == (70, 16, 3 * 128)
    assert np.max(np.abs(P128 - ref)) < 1e-5 * ref.max()
    d32, d128 = bf32.form_dual(raw)
    assert np.array_equal(_bits(cp.asnumpy(d32)), _bits(cp.asnumpy(bf32.form(raw))))
    assert np.array_equal(_bits(cp.asnumpy(d128)), _bits(P128))


def test_dual_channel_labels():
    """A tone at fine offset k / 128 of the coarse channel lands in channel (k + N/2) of N = 128 and (k/4 + 16) of 32."""
    cp = pytest.importorskip("cupy")
    from lwagt.timemachine.synth import pack_ci4

    nst, nchan, T, k = 32, 2, 4096, 20
    t = np.arange(T)
    tone = 3.0 * np.exp(2j * np.pi * k / 128 * t)
    z = np.broadcast_to(tone[:, None, None, None], (T, nchan, nst, 2))
    raw = pack_ci4(z + 0.3 * np.random.default_rng(1).standard_normal(z.shape))
    W = np.ones((nchan, 2, 1, nst), np.complex64)
    bf = _engine(W)
    P32, P128 = (cp.asnumpy(x)[0].mean(0).reshape(nchan, -1) for x in bf.form_dual(raw))
    assert np.all(P128.argmax(1) == k + 64)
    assert np.all(P32.argmax(1) == k // 4 + 16)


def _levels_case(T=16384, nbeam=70, seed=2):
    raw, W = _case(T=T, nbeam=nbeam, seed=seed)
    return raw, W, _engine(W)


def test_epilogue_matches_reference_and_core_prep():
    cp = pytest.importorskip("cupy")
    from lwagt.core.dedisp import ArraySource, EngineConfig, GpuEngine, make_plan

    raw, _, bf = _levels_case()
    nt = raw.shape[0] // 32
    Pg = bf.form(raw) * np.float32(bf.power_scale)
    rq = bf.level_quantizer(32, nt)
    rq.bootstrap(Pg)  # statistics of this block (as the prep pass)
    mu, sd = cp.asnumpy(rq.mu[:70]), cp.asnumpy(rq.sd[:70])
    lv = {d: cp.asnumpy(v) for d, v in bf.form_levels(raw, rfi32=rq)[32].items()}
    auto = bf.level_quantizer(32, nt)  # bootstrapped inside form_levels from the same block
    assert auto.needs_bootstrap()
    assert np.array_equal(cp.asnumpy(bf.form_levels(raw, rfi32=auto)[32][2]), lv[2])
    assert not auto.needs_bootstrap()
    P = cp.asnumpy(Pg)
    ref = levels_reference(P, mu, sd)
    for d in LEVELS:
        assert lv[d].shape == (70, 96, nt // d)
        diff = np.abs(lv[d].astype(int) - ref[d])
        assert diff.max() <= 1 and (diff == 0).mean() > 0.9999, d
    # the core engine's own prep pass on the same (fp32) beams, statistics from the same block
    f = (60e6 + np.repeat(np.arange(3), 32) * CBW + np.tile(np.arange(32) - 16, 3) * CBW / 32)[::-1] / 1e6
    ts = 32 / CBW
    plan = make_plan(f, ts, dm_max=5)
    eng = GpuEngine(f, nt, ts, plan, EngineConfig(prep_block=nt, chunk=nt))
    for b in (0, 33, 69):
        eng.prep(ArraySource(np.ascontiguousarray(P[b].T[::-1]), nt))
        for d in plan.levels:
            diff = np.abs(lv[d][b].astype(int) - eng.Q[d][1])
            assert (diff <= 1).mean() > 0.999 and (diff == 0).mean() > 0.6, (b, d)
    eng.release()


def test_running_statistics_and_dual_levels():
    cp = pytest.importorskip("cupy")
    raw, _, bf = _levels_case(T=131072, nbeam=40)  # N = 128: 512 samples per block
    h = raw.shape[0] // 2
    r32 = bf.level_quantizer(32, h // 32)
    r128 = bf.level_quantizer(128, h // 128)
    bf.form_levels(raw[:h], rfi32=r32, rfi128=r128)
    mu, sd = cp.asnumpy(r32.mu[:40]), cp.asnumpy(r32.sd[:40])  # updated from block 1
    mu4, sd4 = cp.asnumpy(r128.mu[:40]), cp.asnumpy(r128.sd[:40])
    lv = bf.form_levels(raw[h:], rfi32=r32, rfi128=r128)  # block 2 with the running statistics
    assert not r32.needs_bootstrap() and not r128.needs_bootstrap()
    P32, P128 = (cp.asnumpy(x) * np.float32(bf.power_scale) for x in bf.form_dual(raw[h:]))
    for n, P, m, s in ((32, P32, mu, sd), (128, P128, mu4, sd4)):
        ref = levels_reference(P, m, s)
        for d in LEVELS:
            diff = np.abs(cp.asnumpy(lv[n][d]).astype(int) - ref[d])
            assert diff.max() <= 1 and (diff == 0).mean() > 0.9999, (n, d)
    # the running statistics track the block's own (stationary noise)
    fresh = bf.level_quantizer(32, h // 32)
    fresh.bootstrap(cp.asarray(P32))
    assert np.median(np.abs(cp.asnumpy(fresh.sd[:40]) / sd - 1)) < 0.05


def test_dead_channel_coming_alive_rebootstraps():
    pytest.importorskip("cupy")
    raw, W, bf = _levels_case(T=8192, nbeam=3)
    W0 = W.copy()
    W0[1, :, 0] = 0  # beam 0 sees nothing in coarse channel 1
    bf.set_weights(W0)
    rq = bf.level_quantizer(32, raw.shape[0] // 32)
    bf.form_levels(raw, rfi32=rq)
    assert float(rq.sd[0, 32:64].max()) == 0 and not rq.needs_bootstrap()
    bf.set_weights(W)  # the channel comes alive: flagged by the epilogue
    bf.form_levels(raw, rfi32=rq)
    assert int(rq.flags[0]) & 1 and rq.needs_bootstrap()
    bf.form_levels(raw, rfi32=rq)  # re-bootstrapped from this block
    assert float(rq.sd[0, 32:64].min()) > 0 and not rq.needs_bootstrap()


def test_two_devices_identical():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("needs two GPUs")
    raw, W = _case(T=8192)
    out = []
    for dev in (0, 1):
        bf = _engine(W, device=dev)
        rq = bf.level_quantizer(32, raw.shape[0] // 32)
        P = bf.form(raw)
        assert P.device.id == dev
        out.append((cp.asnumpy(P), cp.asnumpy(bf.form_levels(raw, rfi32=rq)[32][1])))
    assert np.array_equal(_bits(out[0][0]), _bits(out[1][0]))
    assert np.array_equal(out[0][1], out[1][1])


def test_constraints():
    pytest.importorskip("cupy")
    with pytest.raises(ValueError):
        make_beamformer("int4kt", 2, 32, nup=32, tavg=2)
    with pytest.raises(ValueError):
        make_beamformer("int4kt", 2, 32, nup=128, favg=2)
    with pytest.raises(ValueError):
        make_beamformer("int4kt", 2, 48)
