"""Small reporting helpers for validation and demos."""

from __future__ import annotations

import numpy as np

from .qmle import SARFit


def compare_fits(reference: SARFit, approximation: SARFit) -> dict[str, float]:
    return {
        "beta_l2_difference": float(np.linalg.norm(reference.beta - approximation.beta)),
        "rho_absolute_difference": float(abs(reference.rho - approximation.rho)),
        "sigma2_absolute_difference": float(abs(reference.sigma2 - approximation.sigma2)),
        "loglik_absolute_difference": float(abs(reference.loglik - approximation.loglik)),
    }
