import numpy as np

from fastsar.graph import generate_sparse_sbm
from fastsar.sufficient_stats import prepare_quadratic_stats, residual_sum_squares


def test_quadratic_rss_matches_direct_residual():
    rng = np.random.default_rng(42)
    W, _ = generate_sparse_sbm(100, blocks=5, seed=12)
    X = rng.normal(size=(100, 2))
    y = rng.normal(size=100)
    beta = np.array([0.3, -0.2])
    rho = 0.15
    stats = prepare_quadratic_stats(X, y, W)
    direct = np.sum((y - X @ beta - rho * (W @ y)) ** 2)
    via_stats = residual_sum_squares(beta, rho, stats)
    np.testing.assert_allclose(via_stats, direct, rtol=1e-11, atol=1e-11)
