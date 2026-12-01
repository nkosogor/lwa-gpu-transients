import json

import numpy as np
import pytest

from lwagt.core.io import RawWriter, read_raw, write_raw


def test_raw_roundtrip_float32(tmp_path):
    rng = np.random.default_rng(0)
    f = np.array([60.0, 80.0, 70.0])
    x = rng.standard_normal((3, 1000)).astype(np.float32)
    p = write_raw(tmp_path / "b.f32", x, f, 1e-3, dtype="float32", scale=None, meta=dict(note="t"))
    b = read_raw(p)
    assert b.nchan == 3 and b.nt == 1000 and b.tsamp == 1e-3
    assert list(b.freqs) == [80.0, 70.0, 60.0]  # descending
    assert np.array_equal(b.data, x[[1, 2, 0]])
    meta = json.loads((tmp_path / "b.f32.json").read_text())
    assert meta["chan_index"] == [1, 2, 0] and meta["note"] == "t" and "descending" in meta["layout"]


def test_raw_fp16_scale_avoids_overflow(tmp_path):
    rng = np.random.default_rng(1)
    x = (rng.chisquare(2, (4, 2048)) * 1e6).astype(np.float32)  # power values >> 65504
    b = read_raw(write_raw(tmp_path / "b.f16", x, [4.0, 3.0, 2.0, 1.0], 1e-3))
    assert b.data.dtype == np.float16 and np.isfinite(b.data).all()
    assert np.allclose(b.physical(), x, rtol=2e-3)


def test_raw_writer_blocks(tmp_path):
    x = np.arange(2 * 100, dtype=np.float32).reshape(2, 100)
    with RawWriter(tmp_path / "s.f32", [1.0, 2.0], 100, 0.5, dtype="float32", scale=None) as w:
        for t0 in range(0, 100, 30):
            w.write(t0, x[:, t0 : t0 + 30])
    b = read_raw(tmp_path / "s.f32")
    assert np.array_equal(b.data, x[::-1])


def test_hdf5_reader_and_convert(tmp_path):
    h5py = pytest.importorskip("h5py")
    from lwagt.core.io import BeamHDF5, hdf5_to_raw

    rng = np.random.default_rng(2)
    nt, nch = 3000, 8
    I = rng.uniform(1e5, 2e5, (nt, nch)).astype(np.float32)
    freq = np.linspace(60e6, 61e6, nch)  # ascending in the file
    fn = tmp_path / "beam.hdf5"
    with h5py.File(fn, "w") as h:
        g = h.create_group("Observation1")
        g.attrs["tInt"] = 1.3375e-3
        t = g.create_group("Tuning1")
        t.create_dataset("I", data=I, chunks=(512, nch))
        t.create_dataset("freq", data=freq)
    with BeamHDF5(fn) as b:
        assert b.nt == nt and b.nchan == nch and b.tsamp == pytest.approx(1.3375e-3)
        blk = b.read(100, 200)
        assert blk.shape == (nch, 100)
        assert np.allclose(blk, I[100:200, ::-1].T)
        assert np.all(np.diff(b.freqs) < 0)
    raw = read_raw(hdf5_to_raw(fn, tmp_path / "beam.f16", block=1000))
    assert np.allclose(raw.physical(), I[:, ::-1].T, rtol=2e-3)
