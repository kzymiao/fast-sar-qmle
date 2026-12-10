"""Monte Carlo comparison of exact and fast SAR QMLE inference."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fastsar.inference import dense_sandwich_inference, fast_sandwich_inference
from fastsar.qmle import FastSARQMLE
from fastsar.reference import DenseSARQMLE
from fastsar.simulation import simulate_sar

PARAMETER_NAMES = ["beta1", "beta2", "rho"]


def parse_sizes(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=parse_sizes, default=[100, 200, 400, 800])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--rho", type=float, default=0.2)
    parser.add_argument("--beta", type=float, nargs="+", default=[0.6, 0.6])
    parser.add_argument("--trace-order", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/benchmark/inference_benchmark.csv"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    beta = np.asarray(args.beta, dtype=float)
    truth = np.r_[beta, args.rho]
    rows: list[dict[str, object]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for n in args.sizes:
        if n % args.blocks:
            raise ValueError(f"size {n} must be divisible by blocks")
        for rep in range(args.repeats):
            data = simulate_sar(
                n,
                beta,
                args.rho,
                blocks=args.blocks,
                exact_response=True,
                seed=args.seed + 10_000 * n + rep,
            )

            started = time.perf_counter()
            exact_fit = DenseSARQMLE().fit(data.X, data.y, data.W)
            exact_fit_seconds = time.perf_counter() - started
            exact_inference = dense_sandwich_inference(
                exact_fit, data.X, data.y, data.W
            )

            started = time.perf_counter()
            fast_fit = FastSARQMLE(trace_order=args.trace_order).fit(
                data.X, data.y, data.W
            )
            fast_fit_seconds = time.perf_counter() - started
            fast_inference = fast_sandwich_inference(
                fast_fit, data.X, data.y, data.W
            )

            for label, fit, inference, fit_seconds in [
                ("dense_exact", exact_fit, exact_inference, exact_fit_seconds),
                ("fast", fast_fit, fast_inference, fast_fit_seconds),
            ]:
                estimates = fit.theta
                covered = (inference.lower <= truth) & (truth <= inference.upper)
                for j, name in enumerate(PARAMETER_NAMES):
                    rows.append(
                        {
                            "n": n,
                            "rep": rep,
                            "method": label,
                            "parameter": name,
                            "truth": truth[j],
                            "estimate": estimates[j],
                            "error": estimates[j] - truth[j],
                            "squared_error": (estimates[j] - truth[j]) ** 2,
                            "se": inference.se[j],
                            "lower": inference.lower[j],
                            "upper": inference.upper[j],
                            "covered": bool(covered[j]),
                            "fit_seconds": fit_seconds,
                            "inference_seconds": inference.seconds,
                            "total_seconds": fit_seconds + inference.seconds,
                        }
                    )
        print(f"completed inference benchmark n={n} ({args.repeats} repeats)")

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output, index=False)

    summary_rows: list[dict[str, object]] = []
    for (n, method, parameter), group in frame.groupby(
        ["n", "method", "parameter"], sort=True
    ):
        errors = group["error"].to_numpy(float)
        summary_rows.append(
            {
                "n": n,
                "method": method,
                "parameter": parameter,
                "repeats": len(group),
                "bias": abs(float(errors.mean())),
                "signed_bias": float(errors.mean()),
                "sd": float(group["estimate"].std(ddof=1)),
                "rmse": float(np.sqrt(np.mean(errors**2))),
                "mean_se": float(group["se"].mean()),
                "median_se": float(group["se"].median()),
                "cp95": float(group["covered"].mean()),
                "fit_seconds_median": float(group["fit_seconds"].median()),
                "inference_seconds_median": float(
                    group["inference_seconds"].median()
                ),
                "total_seconds_median": float(group["total_seconds"].median()),
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"Saved {args.output} and {summary_path}")


if __name__ == "__main__":
    main()
