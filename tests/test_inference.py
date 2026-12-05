import numpy as np

from fastsar.graph import generate_sparse_sbm
from fastsar.inference import polynomial_resolvent_action


def test_polynomial_resolvent_action_has_expected_shape_and_is_finite():
    W, _ = generate_sparse_sbm(80, blocks=4, seed=17)
    X = np.random.default_rng(19).normal(size=(80, 2))
    value = polynomial_resolvent_action(W, X, 0.2)
    assert value.shape == X.shape
    assert np.isfinite(value).all()
