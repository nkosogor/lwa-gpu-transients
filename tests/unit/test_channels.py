import numpy as np
import pytest

from lwagt.core.channels import fft_relabel, fine_channel_width, global_fine_bin, sort_descending
from lwagt.core.constants import LWA_COARSE_BW_MHZ, LWA_FINE_F0_MHZ


@pytest.mark.parametrize("nfine", [8, 32, 128])
def test_fft_relabel_fixes_fft_order(nfine):
    df = fine_channel_width(nfine)
    coarse0 = 1000
    g_true = coarse0 * nfine + np.arange(3 * nfine)  # three coarse channels, physical order
    k = g_true % nfine
    g_label = (g_true // nfine) * nfine + (k + nfine // 2) % nfine  # FFT-ordered labels
    f_label = LWA_FINE_F0_MHZ + g_label * df
    fixed = fft_relabel(f_label, nfine)
    assert np.allclose(fixed, LWA_FINE_F0_MHZ + g_true * df, atol=1e-9)
    assert np.allclose(fft_relabel(fixed, nfine), f_label)  # involution


def test_fine_bin_and_constants():
    assert fine_channel_width(32) == pytest.approx(196 / 8192 / 32)
    assert pytest.approx(0.023925781) == LWA_COARSE_BW_MHZ
    assert global_fine_bin([LWA_FINE_F0_MHZ + 5 * fine_channel_width()])[0] == 5
    with pytest.raises(ValueError):
        global_fine_bin([LWA_FINE_F0_MHZ + 0.5 * fine_channel_width()])
    with pytest.raises(ValueError):
        fft_relabel([60.0], nfine=7)


def test_sort_descending():
    f, p = sort_descending([1.0, 3.0, 2.0])
    assert list(f) == [3.0, 2.0, 1.0] and list(p) == [1, 2, 0]
