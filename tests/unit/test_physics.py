import numpy as np
import pytest

from lwagt.core.constants import K_DM
from lwagt.core.dedisp import band_delay_per_dm, delay_samples_per_dm, dm_delay, intra_channel_smearing


def test_dm_delay_known_value():
    # DM 100 between 60 and 80 MHz: 4148.808 * 100 * (60^-2 - 80^-2) = 50.42 s
    assert dm_delay(100.0, 60.0, 80.0) == pytest.approx(4148.808 * 100 * (1 / 3600 - 1 / 6400), rel=1e-12)
    assert float(dm_delay(100.0, 60.0, 80.0)) == pytest.approx(50.4195, rel=1e-4)


def test_dm_delay_sign_and_broadcast():
    d = dm_delay([0.0, 10.0], np.array([[70.0], [80.0]]), 80.0)
    assert d.shape == (2, 2)
    assert np.all(d[1] == 0) and d[0, 1] > 0 and d[0, 0] == 0


def test_delay_samples_ascending_for_descending_freqs():
    f = np.linspace(85, 55, 100)
    k = delay_samples_per_dm(f, 1e-3)
    assert k[0] == 0 and np.all(np.diff(k) > 0)
    assert k[-1] == pytest.approx(band_delay_per_dm(f) / 1e-3)


def test_smearing_ddplan_convention():
    # 8.3 us * DM * df_MHz * f_GHz^-3 ; exact first-order formula is 2 K df / f^3
    t = intra_channel_smearing(100.0, 0.001, 70.0)
    assert t == pytest.approx(8.3e-6 * 100 * 0.001 / 0.07**3)
    assert t == pytest.approx(2 * K_DM * 100 * 0.001 / 70.0**3, rel=1e-3)
