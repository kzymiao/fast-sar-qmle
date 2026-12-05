import numpy as np

from fastsar.graph import generate_sparse_sbm
from fastsar.moments import exact_sparse_moments6, logdet_neumann, total_logdet_error_bound


def test_sparse_moments_match_dense_powers():
    W, _ = generate_sparse_sbm(60, blocks=4, seed=11)
    moments, _ = exact_sparse_moments6(W)
    dense = W.toarray()
    for order in range(1, 7):
        expected = np.trace(np.linalg.matrix_power(dense, order))
        np.testing.assert_allclose(moments[order], expected, rtol=1e-10, atol=1e-10)


def test_logdet_approximation_respects_conservative_bound():
    W, _ = generate_sparse_sbm(80, blocks=4, seed=13)
    moments, _ = exact_sparse_moments6(W)
    rho = 0.1
    sign, exact = np.linalg.slogdet(np.eye(80) - rho * W.toarray())
    assert sign > 0
    approximate = logdet_neumann(rho, moments)
    bound = total_logdet_error_bound(rho, 80)
    assert abs(exact - approximate) <= bound + 1e-10
