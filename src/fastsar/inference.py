"""Experimental polynomial actions used by scalable SAR inference."""

from __future__ import annotations

import numpy as np
from scipy import sparse


def chebyshev_resolvent_coefficients(rho: float) -> np.ndarray:
    """Cubic Chebyshev approximation to ``x / (1-rho*x)`` on [-1, 1]."""
    rho = float(rho)
    if not abs(rho) < 1.0:
        raise ValueError("rho must satisfy |rho| < 1")
    if abs(rho) < 1e-7:
        return np.array([-rho**3 / 8.0, 1.0, rho, rho * rho])
    root = np.sqrt(1.0 - rho * rho)
    q = rho / (1.0 + root)
    chebyshev = np.array(
        [
            (1.0 / root - 1.0) / rho,
            2.0 * q / (root * rho),
            2.0 * q**2 / (root * rho),
            2.0 * q**3 / (root * rho),
        ]
    )
    return np.polynomial.chebyshev.cheb2poly(chebyshev)


def polynomial_resolvent_action(
    W: sparse.spmatrix,
    X: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Approximate ``W(I-rho W)^(-1)X`` with a cubic polynomial action."""
    W = sparse.csr_matrix(W)
    X = np.asarray(X, dtype=float)
    coefficients = chebyshev_resolvent_coefficients(rho)
    powers = [X]
    for _ in range(3):
        powers.append(W @ powers[-1])
    return np.einsum("k,kni->ni", coefficients, np.asarray(powers), optimize=True)
