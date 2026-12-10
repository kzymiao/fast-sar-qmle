import numpy as np

from fastsar.graph import generate_sparse_sbm
from fastsar.inference import (
    dense_sandwich_inference,
    fast_sandwich_inference,
    polynomial_resolvent_action,
)
from fastsar.qmle import FastSARQMLE
from fastsar.simulation import simulate_sar


def test_polynomial_resolvent_action_has_expected_shape_and_is_finite():
    W, _ = generate_sparse_sbm(80, blocks=4, seed=17)
    X = np.random.default_rng(19).normal(size=(80, 2))
    value = polynomial_resolvent_action(W, X, 0.2)
    assert value.shape == X.shape
    assert np.isfinite(value).all()


def test_fast_sandwich_inference_is_close_to_dense_reference():
    data = simulate_sar(
        100,
        [0.6, 0.6],
        0.2,
        blocks=10,
        exact_response=True,
        seed=321,
    )
    fit = FastSARQMLE().fit(data.X, data.y, data.W)
    exact = dense_sandwich_inference(fit, data.X, data.y, data.W)
    fast = fast_sandwich_inference(fit, data.X, data.y, data.W)

    assert np.isfinite(exact.se).all()
    assert np.isfinite(fast.se).all()
    np.testing.assert_allclose(fast.se, exact.se, rtol=0.08, atol=2e-3)
    np.testing.assert_allclose(fast.lower, exact.lower, rtol=0.08, atol=5e-3)
    np.testing.assert_allclose(fast.upper, exact.upper, rtol=0.08, atol=5e-3)
