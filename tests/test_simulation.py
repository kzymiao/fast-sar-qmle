import numpy as np

from fastsar.graph import generate_sparse_sbm
from fastsar.simulation import dense_solve, neumann_solve


def test_neumann_solution_matches_dense_solve_and_bound():
    W, _ = generate_sparse_sbm(80, blocks=4, seed=5)
    rng = np.random.default_rng(7)
    rhs = rng.normal(size=80)
    exact = dense_solve(W, 0.2, rhs)
    approximate, bound = neumann_solve(W, 0.2, rhs, terms=25)
    error = np.max(np.abs(exact - approximate))
    assert error <= bound + 1e-10
    assert error < 1e-12
