"""Quick demonstration of fast sparse SAR QMLE.

This demo illustrates the two main goals of the project:

1. On a small problem, compare the fast QMLE with the dense exact QMLE.
2. On a larger sparse network, show that the fast method remains practical.

Run from the repository root with:

    make demo

Outputs are saved to results/demo/.
"""

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fastsar import FastSARQMLE, simulate_sar
from fastsar.reference import DenseSARQMLE


OUTPUT_DIR = Path("results/demo")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BETA = np.array([0.6, 0.6])
RHO = 0.2


# ------------------------------------------------------------
# 1. Small problem: exact vs fast
# ------------------------------------------------------------

print("\n=== Small exact-vs-fast validation ===")

small = simulate_sar(
    n=300,
    beta=BETA,
    rho=RHO,
    blocks=20,
    exact_response=True,
    seed=123,
)

start = time.perf_counter()
exact_fit = DenseSARQMLE().fit(
    small.X,
    small.y,
    small.W,
)
exact_time = time.perf_counter() - start

start = time.perf_counter()
fast_fit = FastSARQMLE(
    trace_order=6
).fit(
    small.X,
    small.y,
    small.W,
)
fast_time = time.perf_counter() - start

print("True beta:", BETA)
print("Exact beta:", exact_fit.beta)
print("Fast beta: ", fast_fit.beta)

print("\nTrue rho:", RHO)
print("Exact rho:", exact_fit.rho)
print("Fast rho: ", fast_fit.rho)

print(
    "\n|rho_fast - rho_exact| =",
    abs(fast_fit.rho - exact_fit.rho),
)

print(
    "||beta_fast - beta_exact|| =",
    np.linalg.norm(
        fast_fit.beta - exact_fit.beta
    ),
)

print(
    f"\nExact fit time: {exact_time:.6f} s"
)
print(
    f"Fast fit time:  {fast_time:.6f} s"
)
print(
    f"Speedup:        {exact_time / fast_time:.2f}x"
)


# ------------------------------------------------------------
# 2. Larger sparse problem
# ------------------------------------------------------------

print("\n=== Larger sparse-network example ===")

large = simulate_sar(
    n=10_000,
    beta=BETA,
    rho=RHO,
    blocks=20,
    neumann_terms=25,
    exact_response=False,
    seed=124,
)

start = time.perf_counter()
large_fit = FastSARQMLE(
    trace_order=6
).fit(
    large.X,
    large.y,
    large.W,
)
large_time = time.perf_counter() - start

print("n =", large.X.shape[0])
print("Fast beta:", large_fit.beta)
print("Fast rho: ", large_fit.rho)
print(
    f"Fast fit time: {large_time:.6f} s"
)


# ------------------------------------------------------------
# 3. Save summary
# ------------------------------------------------------------

summary = pd.DataFrame(
    [
        {
            "problem": "small",
            "n": 300,
            "method": "dense_exact",
            "rho_hat": exact_fit.rho,
            "beta1_hat": exact_fit.beta[0],
            "beta2_hat": exact_fit.beta[1],
            "fit_seconds": exact_time,
        },
        {
            "problem": "small",
            "n": 300,
            "method": "fast",
            "rho_hat": fast_fit.rho,
            "beta1_hat": fast_fit.beta[0],
            "beta2_hat": fast_fit.beta[1],
            "fit_seconds": fast_time,
        },
        {
            "problem": "large",
            "n": 10_000,
            "method": "fast",
            "rho_hat": large_fit.rho,
            "beta1_hat": large_fit.beta[0],
            "beta2_hat": large_fit.beta[1],
            "fit_seconds": large_time,
        },
    ]
)

summary.to_csv(
    OUTPUT_DIR / "demo_summary.csv",
    index=False,
)


# ------------------------------------------------------------
# 4. Simple figure
# ------------------------------------------------------------

labels = [
    "beta1",
    "beta2",
    "rho",
]

truth = np.r_[BETA, RHO]

x = np.arange(3)
width = 0.25

fig, ax = plt.subplots(
    figsize=(6, 4)
)

ax.bar(
    x - width,
    truth,
    width,
    label="truth",
)

ax.bar(
    x,
    exact_fit.theta,
    width,
    label="dense exact",
)

ax.bar(
    x + width,
    fast_fit.theta,
    width,
    label="fast",
)

ax.set_xticks(
    x,
    labels,
)

ax.set_ylabel(
    "Parameter value"
)

ax.set_title(
    "Small-problem exact vs fast QMLE"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "demo.png",
    dpi=200,
)

plt.close(fig)

print(
    "\nDemo finished successfully."
)
print(
    "Outputs written to results/demo/"
)
