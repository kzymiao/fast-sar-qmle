"""Fast concentrated QMLE based on sparse trace moments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import optimize, sparse

from .moments import (
    average_trace_error_bound,
    exact_sparse_moments6,
    logdet_neumann,
    total_logdet_error_bound,
    trace_resolvent_neumann,
)
from .sufficient_stats import QuadraticStats, concentrated_components, prepare_quadratic_stats


@dataclass
class SARFit:
    beta: np.ndarray
    rho: float
    sigma2: float
    loglik: float
    converged: bool
    nfev: int
    message: str
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def theta(self) -> np.ndarray:
        return np.r_[self.beta, self.rho]


def _concentrated_objective(
    rho: float,
    stats: QuadraticStats,
    logdet_function: Callable[[float], float],
) -> float:
    _, rss, sigma2 = concentrated_components(rho, stats)
    if not np.isfinite(sigma2) or sigma2 <= 0.0:
        return np.inf
    logdet = logdet_function(float(rho))
    if not np.isfinite(logdet):
        return np.inf
    return float(-logdet + 0.5 * stats.n * np.log(sigma2))


def _finalize_fit(
    result: optimize.OptimizeResult,
    stats: QuadraticStats,
    logdet_function: Callable[[float], float],
    diagnostics: dict[str, Any],
) -> SARFit:
    rho = float(result.x)
    beta, _, sigma2 = concentrated_components(rho, stats)
    logdet = logdet_function(rho)
    loglik = float(logdet - 0.5 * stats.n * (np.log(2.0 * np.pi * sigma2) + 1.0))
    return SARFit(
        beta=beta,
        rho=rho,
        sigma2=sigma2,
        loglik=loglik,
        converged=bool(result.success),
        nfev=int(result.nfev),
        message=str(result.message),
        diagnostics=diagnostics,
    )


class FastSARQMLE:
    """Moment-based concentrated QMLE for large sparse SAR models."""

    def __init__(
        self,
        *,
        trace_order: int = 6,
        rho_bounds: tuple[float, float] = (-0.8, 0.8),
        xatol: float = 1e-6,
        maxiter: int = 200,
    ) -> None:
        if not (1 <= trace_order <= 6):
            raise ValueError("trace_order must be between 1 and 6")
        if not (-1.0 < rho_bounds[0] < rho_bounds[1] < 1.0):
            raise ValueError("rho_bounds must lie strictly inside (-1, 1)")
        self.trace_order = int(trace_order)
        self.rho_bounds = tuple(map(float, rho_bounds))
        self.xatol = float(xatol)
        self.maxiter = int(maxiter)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        W: sparse.spmatrix,
        *,
        moments: np.ndarray | None = None,
    ) -> SARFit:
        stats = prepare_quadratic_stats(X, y, W)
        if moments is None:
            moments, moment_metadata = exact_sparse_moments6(W)
        else:
            moments = np.asarray(moments, dtype=float)
            moment_metadata = None

        logdet_function = lambda rho: logdet_neumann(
            rho, moments, order=self.trace_order
        )
        result = optimize.minimize_scalar(
            _concentrated_objective,
            bounds=self.rho_bounds,
            method="bounded",
            args=(stats, logdet_function),
            options={"xatol": self.xatol, "maxiter": self.maxiter},
        )
        rho = float(result.x)
        diagnostics: dict[str, Any] = {
            "trace_order": self.trace_order,
            "logdet_error_bound": total_logdet_error_bound(
                rho, stats.n, order=self.trace_order
            ),
            "average_trace_error_bound": average_trace_error_bound(
                rho, moments, order=self.trace_order
            ),
            "trace_resolvent_approximation": trace_resolvent_neumann(
                rho, moments, order=self.trace_order
            ),
        }
        if moment_metadata is not None:
            diagnostics.update(moment_metadata.to_dict())
        return _finalize_fit(result, stats, logdet_function, diagnostics)
