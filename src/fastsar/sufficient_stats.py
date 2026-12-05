"""Quadratic sufficient statistics for concentrated SAR QMLE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class QuadraticStats:
    G: np.ndarray
    h: np.ndarray
    yy: float
    n: int
    p: int


def prepare_quadratic_stats(X: np.ndarray, y: np.ndarray, W: sparse.spmatrix) -> QuadraticStats:
    """Compress all data-dependent residual calculations into small matrices."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("X and y have incompatible shapes")
    W = sparse.csr_matrix(W)
    if W.shape != (y.size, y.size):
        raise ValueError("W has incompatible shape")

    Wy = np.asarray(W @ y).ravel()
    Z = np.column_stack((X, Wy))
    G = np.einsum("ni,nj->ij", Z, Z, optimize=True)
    h = np.einsum("ni,n->i", Z, y, optimize=True)
    yy = float(np.dot(y, y))
    return QuadraticStats(G=G, h=h, yy=yy, n=y.size, p=X.shape[1])


def beta_at_rho(rho: float, stats: QuadraticStats) -> np.ndarray:
    """Return the least-squares beta conditional on rho."""
    p = stats.p
    xtx = stats.G[:p, :p]
    rhs = stats.h[:p] - float(rho) * stats.G[:p, p]
    try:
        return np.linalg.solve(xtx, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(xtx, rhs, rcond=None)[0]


def residual_sum_squares(beta: np.ndarray, rho: float, stats: QuadraticStats) -> float:
    """Evaluate RSS from the precomputed quadratic form."""
    theta = np.r_[np.asarray(beta, dtype=float).ravel(), float(rho)]
    product = stats.G @ theta
    rss = stats.yy - 2.0 * float(theta @ stats.h) + float(theta @ product)
    return float(max(rss, 0.0))


def concentrated_components(rho: float, stats: QuadraticStats) -> tuple[np.ndarray, float, float]:
    beta = beta_at_rho(rho, stats)
    rss = residual_sum_squares(beta, rho, stats)
    sigma2 = rss / stats.n
    return beta, rss, float(sigma2)
