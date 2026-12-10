"""Fast sparse QMLE for large spatial autoregressive models."""

from .graph import generate_sparse_sbm, validate_weight_matrix
from .inference import (
    SARInferenceResult,
    dense_sandwich_inference,
    fast_sandwich_inference,
    prepare_polynomial_inference,
)
from .moments import exact_sparse_moments6, logdet_neumann, trace_resolvent_neumann
from .qmle import FastSARQMLE, SARFit
from .reference import DenseSARQMLE
from .simulation import SARData, dense_solve, neumann_solve, simulate_sar

__all__ = [
    "DenseSARQMLE",
    "SARInferenceResult",
    "FastSARQMLE",
    "SARData",
    "SARFit",
    "dense_sandwich_inference",
    "dense_solve",
    "exact_sparse_moments6",
    "fast_sandwich_inference",
    "generate_sparse_sbm",
    "logdet_neumann",
    "prepare_polynomial_inference",
    "neumann_solve",
    "simulate_sar",
    "trace_resolvent_neumann",
    "validate_weight_matrix",
]
