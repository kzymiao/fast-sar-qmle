"""Exact and polynomial sandwich inference for SAR QMLE.

The dense implementation is a small-problem reference.  The fast
implementation approximates G(rho)=W(I-rho W)^(-1) with a cubic Chebyshev
polynomial and computes the required network moments with sparse blocked
linear algebra.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse, stats

from .graph import validate_weight_matrix
from .qmle import SARFit


@dataclass(frozen=True)
class PolynomialInferenceStats:
    """Precomputed quantities used by fast sandwich inference."""

    n: int
    xtx: np.ndarray
    xpowers: np.ndarray
    moments: np.ndarray
    frobenius_gram: np.ndarray
    diag2: np.ndarray
    diag3: np.ndarray
    W2_nnz: int
    W3_nnz: int
    preparation_seconds: float


@dataclass
class SARInferenceResult:
    """Standard errors, intervals, and diagnostics for one SAR fit."""

    se: np.ndarray
    covariance: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    method: str
    seconds: float
    diagnostics: dict[str, Any] = field(default_factory=dict)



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



def prepare_polynomial_inference(
    W: sparse.spmatrix,
    X: np.ndarray,
    *,
    block_size: int = 8192,
    validate: bool = True,
) -> PolynomialInferenceStats:
    """Prepare exact sparse moments needed by cubic polynomial inference.

    ``W^2`` is stored, while ``W^3`` is formed a row block at a time.  This
    avoids materializing the full third power and substantially reduces peak
    memory when sparse powers fill in.
    """
    started = time.perf_counter()
    W = sparse.csr_matrix(W, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] != W.shape[0]:
        raise ValueError("X and W have incompatible shapes")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if validate:
        validate_weight_matrix(W)

    n = W.shape[0]
    degree = np.diff(W.indptr).astype(float)
    inverse_degree = np.divide(
        1.0,
        degree,
        out=np.zeros(n, dtype=float),
        where=degree > 0,
    )
    W2 = (W @ W).tocsr()

    moments = np.zeros(7, dtype=float)
    moments[0] = float(n)
    gram = np.zeros((4, 4), dtype=float)
    gram[0, 0] = float(n)
    diag2 = W2.diagonal()
    diag3 = np.zeros(n, dtype=float)
    W3_nnz = 0

    def reversible_transpose_product_sum(matrix: sparse.csr_matrix, row_degree: np.ndarray) -> float:
        # For row-normalized undirected graphs,
        # (W^k)_{ji} = d_i/d_j * (W^k)_{ij}.
        repeated = np.repeat(row_degree, np.diff(matrix.indptr))
        return float(np.sum(matrix.data * repeated * inverse_degree[matrix.indices]))

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        W1_block = W[start:end]
        W2_block = W2[start:end]
        W3_block = (W2_block @ W).tocsr()
        W3_nnz += int(W3_block.nnz)
        row_degree = degree[start:end]

        diag3[start:end] = W3_block.diagonal(k=start)

        gram[1, 1] += float(np.dot(W1_block.data, W1_block.data))
        gram[1, 2] += float(W1_block.multiply(W2_block).sum())
        gram[1, 3] += float(W1_block.multiply(W3_block).sum())
        gram[2, 2] += float(np.dot(W2_block.data, W2_block.data))
        cross23 = W2_block.multiply(W3_block).tocsr()
        gram[2, 3] += float(cross23.sum())
        gram[3, 3] += float(np.dot(W3_block.data, W3_block.data))

        moments[4] += reversible_transpose_product_sum(
            W2_block.multiply(W2_block).tocsr(), row_degree
        )
        moments[5] += reversible_transpose_product_sum(cross23, row_degree)
        moments[6] += reversible_transpose_product_sum(
            W3_block.multiply(W3_block).tocsr(), row_degree
        )

    moments[2] = float(diag2.sum())
    moments[3] = float(diag3.sum())
    for i in range(1, 4):
        gram[0, i] = gram[i, 0] = moments[i]
        for j in range(i + 1, 4):
            gram[j, i] = gram[i, j]

    xpowers = [X]
    for _ in range(3):
        xpowers.append(W @ xpowers[-1])

    return PolynomialInferenceStats(
        n=n,
        xtx=np.einsum("ni,nj->ij", X, X, optimize=True),
        xpowers=np.asarray(xpowers),
        moments=moments,
        frobenius_gram=gram,
        diag2=diag2,
        diag3=diag3,
        W2_nnz=int(W2.nnz),
        W3_nnz=int(W3_nnz),
        preparation_seconds=float(time.perf_counter() - started),
    )



def _sandwich_result(
    H: np.ndarray,
    J: np.ndarray,
    theta: np.ndarray,
    *,
    n: int,
    alpha: float,
    method: str,
    seconds: float,
    diagnostics: dict[str, Any] | None = None,
) -> SARInferenceResult:
    H = np.asarray(H, dtype=float)
    J = np.asarray(J, dtype=float)
    H = 0.5 * (H + H.T)
    J = 0.5 * (J + J.T)

    # H^{-1} J H^{-T} without explicitly forming H^{-1}.
    left = np.linalg.solve(H, J)
    covariance = np.linalg.solve(H, left.T).T / n
    covariance = 0.5 * (covariance + covariance.T)
    diagonal = np.diag(covariance)
    if np.min(diagonal) < -1e-9:
        raise np.linalg.LinAlgError("sandwich covariance has a negative diagonal")
    se = np.sqrt(np.maximum(diagonal, 0.0))
    critical = float(stats.norm.ppf(1.0 - alpha / 2.0))
    theta = np.asarray(theta, dtype=float)
    return SARInferenceResult(
        se=se,
        covariance=covariance,
        lower=theta - critical * se,
        upper=theta + critical * se,
        method=method,
        seconds=float(seconds),
        diagnostics={} if diagnostics is None else diagnostics,
    )



def dense_sandwich_inference(
    fit: SARFit,
    X: np.ndarray,
    y: np.ndarray,
    W: sparse.spmatrix,
    *,
    alpha: float = 0.05,
    max_n: int = 2_000,
) -> SARInferenceResult:
    """Exact dense sandwich inference for small validation problems."""
    started = time.perf_counter()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    W_dense = sparse.csr_matrix(W, dtype=float).toarray()
    n, p = X.shape
    if n > max_n:
        raise ValueError(f"dense inference is limited to n <= {max_n}; received n={n}")

    system = np.eye(n) - fit.rho * W_dense
    # G = W S^{-1}; solve S^T G^T = W^T.
    G = np.linalg.solve(system.T, W_dense.T).T
    GXbeta = (G @ X) @ fit.beta
    residual = y - fit.rho * (W_dense @ y) - X @ fit.beta

    bb = X.T @ X / (fit.sigma2 * n)
    br = X.T @ GXbeta / (fit.sigma2 * n)
    rr = (
        float(GXbeta @ GXbeta) / (fit.sigma2 * n)
        + float(np.trace(G @ G)) / n
        + float(np.sum(G * G)) / n
    )
    H = np.block([[bb, br[:, None]], [br[None, :], np.array([[rr]])]])
    m4 = float(np.mean(residual**4))
    d = float(np.mean(np.diag(G) ** 2))
    J = H.copy()
    J[-1, -1] += (m4 / fit.sigma2**2 - 3.0) * d

    return _sandwich_result(
        H,
        J,
        fit.theta,
        n=n,
        alpha=alpha,
        method="dense_exact",
        seconds=time.perf_counter() - started,
        diagnostics={"m4": m4, "diag_square_mean": d},
    )



def fast_sandwich_inference(
    fit: SARFit,
    X: np.ndarray,
    y: np.ndarray,
    W: sparse.spmatrix,
    *,
    prepared: PolynomialInferenceStats | None = None,
    alpha: float = 0.05,
    block_size: int = 8192,
) -> SARInferenceResult:
    """Fast cubic-polynomial sandwich inference for sparse SAR models."""
    started = time.perf_counter()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    W = sparse.csr_matrix(W, dtype=float)
    if prepared is None:
        prepared = prepare_polynomial_inference(W, X, block_size=block_size)

    n, p = X.shape
    coefficients = chebyshev_resolvent_coefficients(fit.rho)
    GX = np.einsum(
        "k,kni->ni",
        coefficients,
        prepared.xpowers,
        optimize=True,
    )
    GXbeta = GX @ fit.beta
    residual = y - fit.rho * (W @ y) - X @ fit.beta

    bb = prepared.xtx / (fit.sigma2 * n)
    br = X.T @ GXbeta / (fit.sigma2 * n)
    squared_coefficients = np.convolve(coefficients, coefficients)
    trace_g2 = float(np.sum(squared_coefficients * prepared.moments)) / n
    frobenius_g2 = float(
        np.einsum(
            "i,ij,j->",
            coefficients,
            prepared.frobenius_gram,
            coefficients,
            optimize=True,
        )
    ) / n
    rr = float(GXbeta @ GXbeta) / (fit.sigma2 * n) + trace_g2 + frobenius_g2

    diagonal = (
        coefficients[0]
        + coefficients[2] * prepared.diag2
        + coefficients[3] * prepared.diag3
    )
    d = float(np.mean(diagonal**2))
    m4 = float(np.mean(residual**4))

    H = np.block([[bb, br[:, None]], [br[None, :], np.array([[rr]])]])
    J = H.copy()
    J[-1, -1] += (m4 / fit.sigma2**2 - 3.0) * d

    return _sandwich_result(
        H,
        J,
        fit.theta,
        n=n,
        alpha=alpha,
        method="fast_chebyshev3",
        seconds=time.perf_counter() - started,
        diagnostics={
            "m4": m4,
            "diag_square_mean": d,
            "trace_g2": trace_g2,
            "frobenius_g2": frobenius_g2,
            "preparation_seconds": prepared.preparation_seconds,
            "W2_nnz": prepared.W2_nnz,
            "W3_nnz": prepared.W3_nnz,
        },
    )
