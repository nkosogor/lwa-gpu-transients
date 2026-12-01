"""Shared fixtures; GPU tests are skipped automatically without CuPy / a CUDA device."""

from __future__ import annotations

import pytest

from lwagt.core import synth
from lwagt.core.gpu import gpu_available

TSAMP = 1.3375e-3


def pytest_collection_modifyitems(config, items):
    if gpu_available():
        return
    skip = pytest.mark.skip(reason="needs CuPy and a CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def narrow_band():
    """256 channels over 70-74 MHz (15.6 kHz channels, descending)."""
    return synth.band(256, 70.0, 74.0)


@pytest.fixture
def pulse_data(narrow_band):
    """Gaussian noise with two injected pulses; returns (data, freqs, tsamp, pulses)."""
    f = narrow_band
    nt = 32768
    x = synth.make_noise(len(f), nt, seed=1)
    pulses = [
        synth.Pulse(t0=5.0, dm=30.0, width=0.008, amp=synth.amplitude_for_snr(30, len(f), 0.008, TSAMP)),
        synth.Pulse(t0=25.0, dm=120.0, width=0.032, amp=synth.amplitude_for_snr(30, len(f), 0.032, TSAMP)),
    ]
    for p in pulses:
        synth.inject_pulse(x, f, TSAMP, p)
    return x, f, TSAMP, pulses
