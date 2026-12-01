import pytest

pytestmark = pytest.mark.gpu


def test_kernel_cache_roundtrip(tmp_path, monkeypatch):
    cp = pytest.importorskip("cupy")
    import numpy as np

    from lwagt.core import gpu

    monkeypatch.setenv("LWAGT_KERNEL_CACHE", str(tmp_path))
    gpu._MODULES.clear()
    src = 'template<int N> __global__ void addn(float* x) { x[threadIdx.x] += N; }\nextern "C" __global__ void two(float* x) { x[threadIdx.x] *= 2; }'
    m = gpu.load_module(src, ["addn<3>", "two"])
    x = cp.zeros(32, cp.float32)
    m.get_function("addn<3>")((1,), (32,), (x,))
    m.get_function("two")((1,), (32,), (x,))
    assert np.all(cp.asnumpy(x) == 6)
    assert len(list(tmp_path.glob("*.cubin"))) == 1
    gpu._MODULES.clear()
    m2 = gpu.load_module(src, ["addn<3>", "two"])  # from disk
    m2.get_function("addn<3>")((1,), (32,), (x,))
    assert np.all(cp.asnumpy(x) == 9)
