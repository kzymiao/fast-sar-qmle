"""Deterministic sparse trace moments and polynomial matrix-function approximations."""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
from scipy import sparse

from .graph import validate_weight_matrix


@dataclass(frozen=True)
class MomentMetadata:
    order: int
    H_nnz: int
    H2_nnz: int
    H3_nnz: int
    sparse_storage_bytes: int
    computation_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def exact_sparse_moments6(
    W: sparse.spmatrix,
    *,
    validate: bool = True,
) -> tuple[np.ndarray, MomentMetadata]:
    """Compute ``tr(W^k)`` for ``k=0,...,6`` using sparse powers through 3.

    ``W`` must be the row normalization of an undirected unweighted graph. It
    is similar to the symmetric normalized adjacency ``H`` and therefore has
    the same trace moments.
    """
    started = time.perf_counter()
    W = sparse.csr_matrix(W, dtype=float)
    if validate:
        validate_weight_matrix(W)

    n = W.shape[0]
    degree = np.diff(W.indptr)
    inverse_root = np.divide(
        1.0,
        np.sqrt(degree),
        out=np.zeros(n, dtype=float),
        where=degree > 0,
    )
    rows = np.repeat(np.arange(n), degree)
    H = sparse.csr_matrix(
        (
            inverse_root[rows] * inverse_root[W.indices],
            W.indices.copy(),
            W.indptr.copy(),
        ),
        shape=W.shape,
    )
    H2 = (H @ H).tocsr()
    H3 = (H2 @ H).tocsr()

    moments = np.array(
        [
            float(n),
            float(H.diagonal().sum()),
            float(np.dot(H.data, H.data)),
            float(H.multiply(H2).sum()),
            float(np.dot(H2.data, H2.data)),
            float(H2.multiply(H3).sum()),
            float(np.dot(H3.data, H3.data)),
        ],
        dtype=float,
    )
    storage = sum(
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        for matrix in (H, H2, H3)
    )
    metadata = MomentMetadata(
        order=6,
        H_nnz=int(H.nnz),
        H2_nnz=int(H2.nnz),
        H3_nnz=int(H3.nnz),
        sparse_storage_bytes=int(storage),
        computation_seconds=float(time.perf_counter() - started),
    )
    return moments, metadata


def logdet_neumann(rho: float, moments: np.ndarray, *, order: int = 6) -> float:
    """Approximate ``log det(I-rho W)`` from trace moments."""
    rho = float(rho)
    moments = np.asarray(moments, dtype=float)
    order = min(int(order), moments.size - 1)
    if not abs(rho) < 1.0:
        raise ValueError("rho must satisfy |rho| < 1")
    if order < 1:
        raise ValueError("order must be positive")
    powers = rho ** np.arange(1, order + 1)
    return float(-np.sum(powers * moments[1 : order + 1] / np.arange(1, order + 1)))


def trace_resolvent_neumann(rho: float, moments: np.ndarray, *, order: int = 6) -> float:
    """Approximate ``tr(W(I-rho W)^(-1))`` from trace moments."""
    rho = float(rho)
    moments = np.asarray(moments, dtype=float)
    order = min(int(order), moments.size - 1)
    if not abs(rho) < 1.0:
        raise ValueError("rho must satisfy |rho| < 1")
    return float(np.sum((rho ** np.arange(order)) * moments[1 : order + 1]))


def total_logdet_error_bound(rho: float, n: int, *, order: int = 6) -> float:
    """Conservative absolute remainder bound when all eigenvalues lie in [-1,1]."""
    r = abs(float(rho))
    if r >= 1.0:
        raise ValueError("rho must satisfy |rho| < 1")
    return float(n * r ** (order + 1) / ((order + 1) * (1.0 - r)))


def average_trace_error_bound(rho: float, moments: np.ndarray, *, order: int = 6) -> float:
    """Average-score trace remainder bound for the six-moment approximation."""
    r = abs(float(rho))
    moments = np.asarray(moments, dtype=float)
    if r >= 1.0:
        raise ValueError("rho must satisfy |rho| < 1")
    if order != 6 or moments.size < 7:
        # Generic conservative bound using |tr(W^k)| <= n.
        n = moments[0]
        return float(r**order / (1.0 - r))
    return float(r**6 / (1.0 - r) * moments[6] / moments[0])
