"""Exact dense reference QMLE for small validation problems."""

from __future__ import annotations

import numpy as np
from scipy import optimize, sparse

from .qmle import SARFit, _concentrated_objective, _finalize_fit
from .sufficient_stats import prepare_quadratic_stats


class DenseSARQMLE:
    """Direct dense-log-determinant reference implementation.

    This class is intentionally restricted to small problems. It exists to
    validate the fast approximation, not as a scalable production estimator.
    """

    def __init__(
        self,
        *,
        rho_bounds: tuple[float, float] = (-0.8, 0.8),
        xatol: float = 1e-7,
        maxiter: int = 200,
        max_n: int = 2_000,
    ) -> None:
        self.rho_bounds = tuple(map(float, rho_bounds))
        self.xatol = float(xatol)
        self.maxiter = int(maxiter)
        self.max_n = int(max_n)

    def fit(self, X: np.ndarray, y: np.ndarray, W: sparse.spmatrix) -> SARFit:
        W_dense = sparse.csr_matrix(W).toarray()
        n = W_dense.shape[0]
        if n > self.max_n:
            raise ValueError(
                f"DenseSARQMLE is limited to n <= {self.max_n}; received n={n}"
            )
        stats = prepare_quadratic_stats(X, y, W)
        identity = np.eye(n)

        def exact_logdet(rho: float) -> float:
            sign, value = np.linalg.slogdet(identity - float(rho) * W_dense)
            return float(value) if sign > 0 else -np.inf

        result = optimize.minimize_scalar(
            _concentrated_objective,
            bounds=self.rho_bounds,
            method="bounded",
            args=(stats, exact_logdet),
            options={"xatol": self.xatol, "maxiter": self.maxiter},
        )
        return _finalize_fit(
            result,
            stats,
            exact_logdet,
            {"reference": "dense_slogdet", "n": n},
        )
