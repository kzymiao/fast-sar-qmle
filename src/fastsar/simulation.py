"""Simulation utilities for large sparse SAR models."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from .graph import GraphMetadata, generate_sparse_sbm


@dataclass
class SARData:
    X: np.ndarray
    y: np.ndarray
    W: sparse.csr_matrix
    beta: np.ndarray
    rho: float
    sigma2: float
    rhs: np.ndarray
    response_error_bound: float
    metadata: dict[str, Any]


def neumann_solve(
    W: sparse.spmatrix,
    rho: float,
    rhs: np.ndarray,
    *,
    terms: int = 25,
) -> tuple[np.ndarray, float]:
    """Approximate ``(I-rho W)^(-1) rhs`` by a fixed Neumann series.

    For a row-substochastic ``W`` and ``|rho| < 1``, the returned max-norm
    error certificate is

    ``||rhs||_inf * |rho|**terms / (1-|rho|)``.
    """
    rho = float(rho)
    terms = int(terms)
    if not abs(rho) < 1.0:
        raise ValueError("rho must satisfy |rho| < 1")
    if terms < 1:
        raise ValueError("terms must be positive")

    W = sparse.csr_matrix(W)
    rhs = np.asarray(rhs, dtype=float).ravel()
    term = rhs.copy()
    solution = rhs.copy()
    for _ in range(1, terms):
        term = rho * (W @ term)
        solution += term

    error_bound = float(np.max(np.abs(rhs), initial=0.0) * abs(rho) ** terms / (1.0 - abs(rho)))
    return solution, error_bound


def dense_solve(W: sparse.spmatrix, rho: float, rhs: np.ndarray) -> np.ndarray:
    """Exact dense solve for small validation problems only."""
    W_dense = sparse.csr_matrix(W).toarray()
    system = np.eye(W_dense.shape[0]) - float(rho) * W_dense
    return np.linalg.solve(system, np.asarray(rhs, dtype=float).ravel())


def simulate_sar(
    n: int,
    beta: np.ndarray | list[float],
    rho: float,
    *,
    sigma: float = 1.0,
    blocks: int = 20,
    within_coefficient: float = 40.0,
    between_coefficient: float = 4.0,
    neumann_terms: int = 25,
    exact_response: bool = False,
    seed: int = 123,
) -> SARData:
    """Generate a sparse-network SAR sample.

    Large problems use the Neumann response approximation. Set
    ``exact_response=True`` only for small validation cases.
    """
    beta_array = np.asarray(beta, dtype=float).ravel()
    if beta_array.size < 1:
        raise ValueError("beta must be nonempty")
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    sequence = np.random.SeedSequence(seed)
    graph_seed, data_seed = sequence.spawn(2)
    graph_started = time.perf_counter()
    W, graph_metadata = generate_sparse_sbm(
        n,
        blocks=blocks,
        within_coefficient=within_coefficient,
        between_coefficient=between_coefficient,
        seed=np.random.default_rng(graph_seed),
    )
    graph_seconds = time.perf_counter() - graph_started

    rng = np.random.default_rng(data_seed)
    X = rng.normal(size=(n, beta_array.size))
    errors = rng.normal(scale=sigma, size=n)
    rhs = X @ beta_array + errors

    response_started = time.perf_counter()
    if exact_response:
        y = dense_solve(W, rho, rhs)
        response_error_bound = 0.0
        response_method = "dense_solve"
    else:
        y, response_error_bound = neumann_solve(W, rho, rhs, terms=neumann_terms)
        response_method = f"neumann_{neumann_terms}"
    response_seconds = time.perf_counter() - response_started

    metadata = graph_metadata.to_dict()
    metadata.update(
        graph_seconds=float(graph_seconds),
        response_seconds=float(response_seconds),
        response_method=response_method,
        neumann_terms=int(neumann_terms),
    )
    return SARData(
        X=X,
        y=y,
        W=W,
        beta=beta_array,
        rho=float(rho),
        sigma2=float(sigma**2),
        rhs=rhs,
        response_error_bound=float(response_error_bound),
        metadata=metadata,
    )
