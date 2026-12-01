"""Regression on a real beam (opt-in; documented in docs/gpu_nodes.md).

Set LWAGT_REGRESSION_RAW (raw beam, with .json sidecar) and LWAGT_REGRESSION_REF (reference candidate
table .npy from a validated run, same plan) and run ``pytest -m regression``. Optional:
LWAGT_REGRESSION_DMMAX (default 74), LWAGT_REGRESSION_SMEAR_REF / _CHAN_BW (plan parameters of the reference).
"""

import os

import numpy as np
import pytest

pytestmark = [pytest.mark.regression, pytest.mark.gpu]

RAW = os.environ.get("LWAGT_REGRESSION_RAW")
REF = os.environ.get("LWAGT_REGRESSION_REF")


@pytest.mark.skipif(not (RAW and REF), reason="LWAGT_REGRESSION_RAW / LWAGT_REGRESSION_REF not set")
def test_real_beam_matches_reference():
    from lwagt.core.dedisp import make_plan, search
    from lwagt.core.io import read_raw

    b = read_raw(RAW)
    nt = b.nt // 16 * 16
    kw = {}
    if os.environ.get("LWAGT_REGRESSION_SMEAR_REF"):
        kw["smear_ref_mhz"] = float(os.environ["LWAGT_REGRESSION_SMEAR_REF"])
    if os.environ.get("LWAGT_REGRESSION_CHAN_BW"):
        kw["chan_bw_mhz"] = float(os.environ["LWAGT_REGRESSION_CHAN_BW"])
    plan = make_plan(np.sort(b.freqs)[::-1], b.tsamp, dm_max=float(os.environ.get("LWAGT_REGRESSION_DMMAX", 74)), **kw)
    res = search(b.data[:, :nt], b.freqs, b.tsamp, plan, backend="gpu", cluster=True)
    ref = np.load(REF)
    key = lambda c: set(zip(np.round(c["dm"], 4), c["sample"], c["width"]))  # noqa: E731
    common = key(res.candidates) & key(ref)
    frac = len(common) / max(len(ref), 1)
    assert frac > 0.99, f"only {frac:.4f} of the reference candidates reproduced"
    assert abs(res.candidates["snr"].max() / ref["snr"].max() - 1) < 0.01
