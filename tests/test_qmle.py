import numpy as np

from fastsar.diagnostics import compare_fits
from fastsar.qmle import FastSARQMLE
from fastsar.reference import DenseSARQMLE
from fastsar.simulation import simulate_sar


def test_fast_qmle_agrees_with_dense_reference_on_small_problem():
    data = simulate_sar(
        120,
        [0.6, 0.6],
        0.15,
        blocks=6,
        exact_response=True,
        seed=2026,
    )
    exact = DenseSARQMLE().fit(data.X, data.y, data.W)
    fast = FastSARQMLE(trace_order=6).fit(data.X, data.y, data.W)
    differences = compare_fits(exact, fast)
    assert exact.converged and fast.converged
    assert differences["rho_absolute_difference"] < 2e-4
    assert differences["beta_l2_difference"] < 2e-4
