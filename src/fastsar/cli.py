"""Command-line demo for fast sparse SAR QMLE."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil

from .diagnostics import compare_fits
from .qmle import FastSARQMLE
from .reference import DenseSARQMLE
from .simulation import simulate_sar


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate fast SAR QMLE on a small problem and run a scalable sparse example."
    )
    parser.add_argument("--n-small", type=int, default=300)
    parser.add_argument("--n-large", type=int, default=10_000)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--rho", type=float, default=0.2)
    parser.add_argument("--beta", type=float, nargs="+", default=[0.6, 0.6])
    parser.add_argument("--trace-order", type=int, default=6)
    parser.add_argument("--neumann-terms", type=int, default=25)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, default=Path("results/demo"))
    return parser


def run_demo(args: argparse.Namespace) -> pd.DataFrame:
    if args.n_small % args.blocks or args.n_large % args.blocks:
        raise ValueError("n-small and n-large must both be divisible by blocks")

    args.output.mkdir(parents=True, exist_ok=True)
    beta = np.asarray(args.beta, dtype=float)
    rows: list[dict[str, float | int | str | bool]] = []

    # Small exact validation problem.
    started = time.perf_counter()
    small = simulate_sar(
        args.n_small,
        beta,
        args.rho,
        blocks=args.blocks,
        exact_response=True,
        seed=args.seed,
    )
    small_data_seconds = time.perf_counter() - started

    started = time.perf_counter()
    exact_fit = DenseSARQMLE().fit(small.X, small.y, small.W)
    exact_seconds = time.perf_counter() - started

    started = time.perf_counter()
    fast_small_fit = FastSARQMLE(trace_order=args.trace_order).fit(
        small.X, small.y, small.W
    )
    fast_small_seconds = time.perf_counter() - started
    differences = compare_fits(exact_fit, fast_small_fit)

    for method, fit, seconds in [
        ("dense_exact", exact_fit, exact_seconds),
        ("fast_moment", fast_small_fit, fast_small_seconds),
    ]:
        rows.append(
            {
                "problem": "small_validation",
                "n": args.n_small,
                "method": method,
                "rho_hat": fit.rho,
                "sigma2_hat": fit.sigma2,
                "beta_l2_error": float(np.linalg.norm(fit.beta - beta)),
                "rho_error": float(abs(fit.rho - args.rho)),
                "fit_seconds": seconds,
                "converged": fit.converged,
                "rss_memory_mb": _rss_mb(),
            }
        )

    # Large sparse problem.
    started = time.perf_counter()
    large = simulate_sar(
        args.n_large,
        beta,
        args.rho,
        blocks=args.blocks,
        neumann_terms=args.neumann_terms,
        exact_response=False,
        seed=args.seed + 1,
    )
    large_data_seconds = time.perf_counter() - started

    started = time.perf_counter()
    fast_large_fit = FastSARQMLE(trace_order=args.trace_order).fit(
        large.X, large.y, large.W
    )
    fast_large_seconds = time.perf_counter() - started

    rows.append(
        {
            "problem": "large_sparse",
            "n": args.n_large,
            "method": "fast_moment",
            "rho_hat": fast_large_fit.rho,
            "sigma2_hat": fast_large_fit.sigma2,
            "beta_l2_error": float(np.linalg.norm(fast_large_fit.beta - beta)),
            "rho_error": float(abs(fast_large_fit.rho - args.rho)),
            "fit_seconds": fast_large_seconds,
            "converged": fast_large_fit.converged,
            "rss_memory_mb": _rss_mb(),
        }
    )

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "demo_summary.csv", index=False)
    metadata = {
        "small_data_seconds": small_data_seconds,
        "large_data_seconds": large_data_seconds,
        "small_fit_differences": differences,
        "large_response_error_bound": large.response_error_bound,
        "large_graph": large.metadata,
        "large_fit_diagnostics": fast_large_fit.diagnostics,
    }
    (args.output / "demo_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=float)
    )

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    labels = ["beta1", "beta2", "rho"]
    truth = np.r_[beta, args.rho]
    x = np.arange(len(labels))
    width = 0.25
    axes[0].bar(x - width, truth, width, label="truth")
    axes[0].bar(x, exact_fit.theta, width, label="dense exact")
    axes[0].bar(x + width, fast_small_fit.theta, width, label="fast moment")
    axes[0].set_xticks(x, labels)
    axes[0].set_title(f"Small validation (n={args.n_small})")
    axes[0].legend(fontsize=8)

    timing_labels = ["dense exact\nsmall", "fast\nsmall", "fast\nlarge"]
    axes[1].bar(timing_labels, [exact_seconds, fast_small_seconds, fast_large_seconds])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Fit time (seconds, log scale)")
    axes[1].set_title("QMLE computation")
    fig.tight_layout()
    fig.savefig(args.output / "demo.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\nFast SAR QMLE demo")
    print(frame.to_string(index=False))
    print("\nSmall-problem fast-vs-exact differences:")
    for key, value in differences.items():
        print(f"  {key}: {value:.6g}")
    print(f"\nLarge Neumann response error bound: {large.response_error_bound:.3e}")
    print(f"Outputs written to {args.output}")
    return frame


def main() -> None:
    run_demo(build_parser().parse_args())


if __name__ == "__main__":
    main()
