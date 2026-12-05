"""Sparse graph construction and validation for SAR experiments."""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class GraphMetadata:
    n: int
    blocks: int
    within_coefficient: float
    between_coefficient: float
    mean_degree: float
    max_degree: int
    isolated_rows: int
    undirected_edges: int
    nnz: int
    generation_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_sparse_sbm(
    n: int,
    *,
    blocks: int = 20,
    within_coefficient: float = 40.0,
    between_coefficient: float = 4.0,
    seed: int | np.random.Generator | None = None,
) -> tuple[sparse.csr_matrix, GraphMetadata]:
    """Generate a sparse row-normalized equal-block undirected SBM.

    Edge counts are drawn blockwise, and only sampled edges are materialized.
    No dense ``n x n`` adjacency matrix is constructed.

    The within- and between-block probabilities are respectively
    ``within_coefficient / n`` and ``between_coefficient / n``.
    """
    if int(n) != n or n < 2:
        raise ValueError("n must be an integer greater than one")
    if int(blocks) != blocks or blocks < 1 or n % blocks:
        raise ValueError("blocks must be positive and divide n")

    n = int(n)
    blocks = int(blocks)
    p_within = float(within_coefficient) / n
    p_between = float(between_coefficient) / n
    if not (0.0 <= p_within <= 1.0 and 0.0 <= p_between <= 1.0):
        raise ValueError("SBM probabilities must lie in [0, 1]")

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    started = time.perf_counter()
    block_size = n // blocks
    row_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []

    for block_i in range(blocks):
        for block_j in range(block_i, blocks):
            same_block = block_i == block_j
            trials = (
                block_size * (block_size + 1) // 2
                if same_block
                else block_size * block_size
            )
            probability = p_within if same_block else p_between
            count = int(rng.binomial(trials, probability))
            if count == 0:
                continue

            edge_ids = rng.integers(0, block_size * block_size, size=count, dtype=np.int64)
            u = block_i * block_size + edge_ids // block_size
            v = block_j * block_size + edge_ids % block_size
            if same_block:
                keep = u != v
                u = u[keep]
                v = v[keep]
            if u.size == 0:
                continue

            row_chunks.extend((u, v))
            col_chunks.extend((v, u))

    if row_chunks:
        rows = np.concatenate(row_chunks)
        cols = np.concatenate(col_chunks)
        adjacency = sparse.coo_matrix(
            (np.ones(rows.size, dtype=float), (rows, cols)),
            shape=(n, n),
        ).tocsr()
        adjacency.sum_duplicates()
        adjacency.data.fill(1.0)
    else:
        adjacency = sparse.csr_matrix((n, n), dtype=float)

    degree = np.diff(adjacency.indptr)
    inverse_degree = np.divide(
        1.0,
        degree,
        out=np.zeros(n, dtype=float),
        where=degree > 0,
    )
    weights = adjacency.copy()
    weights.data *= np.repeat(inverse_degree, degree)

    metadata = GraphMetadata(
        n=n,
        blocks=blocks,
        within_coefficient=float(within_coefficient),
        between_coefficient=float(between_coefficient),
        mean_degree=float(degree.mean()),
        max_degree=int(degree.max(initial=0)),
        isolated_rows=int(np.sum(degree == 0)),
        undirected_edges=int(adjacency.nnz // 2),
        nnz=int(weights.nnz),
        generation_seconds=float(time.perf_counter() - started),
    )
    return weights, metadata


def validate_weight_matrix(W: sparse.spmatrix, *, atol: float = 1e-10) -> dict[str, float | int | bool]:
    """Validate the row-normalized, undirected-adjacency structure used here."""
    W = sparse.csr_matrix(W, dtype=float)
    if W.shape[0] != W.shape[1]:
        raise ValueError("W must be square")
    if W.nnz and np.min(W.data) < -atol:
        raise ValueError("W must be nonnegative")
    if np.max(np.abs(W.diagonal()), initial=0.0) > atol:
        raise ValueError("W must have a zero diagonal")

    row_sums = np.asarray(W.sum(axis=1)).ravel()
    active = row_sums > atol
    if np.any(np.abs(row_sums[active] - 1.0) > atol):
        raise ValueError("non-isolated rows must sum to one")

    degree = np.diff(W.indptr)
    expected = np.repeat(
        np.divide(1.0, degree, out=np.zeros_like(degree, dtype=float), where=degree > 0),
        degree,
    )
    unweighted_row_normalization = bool(np.allclose(W.data, expected, atol=atol, rtol=0.0))

    adjacency = W.multiply(degree[:, None]).tocsr()
    asymmetry = adjacency - adjacency.T
    symmetry_error = float(np.max(np.abs(asymmetry.data), initial=0.0))
    if symmetry_error > atol:
        raise ValueError(
            "moment formulas require W to be the row normalization of an undirected unweighted graph"
        )
    if not unweighted_row_normalization:
        raise ValueError("W is not the expected row normalization of an unweighted graph")

    return {
        "n": W.shape[0],
        "nnz": int(W.nnz),
        "isolated_rows": int(np.sum(~active)),
        "max_row_sum_error": float(np.max(np.abs(row_sums[active] - 1.0), initial=0.0)),
        "adjacency_symmetry_error": symmetry_error,
        "valid": True,
    }
