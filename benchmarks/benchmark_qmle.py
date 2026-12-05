"""Repeated runtime and accuracy benchmark for dense and fast SAR QMLE."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fastsar.diagnostics import compare_fits
from fastsar.qmle import FastSARQMLE
from fastsar.reference import DenseSARQMLE
from fastsar.simulation import simulate_sar


def parse_sizes(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exact-sizes", type=parse_sizes, default=[100, 200, 400, 800])
    parser.add_argument("--fast-sizes", type=parse_sizes, default=[1_000, 5_000, 10_000, 20_000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--blocks", type=int, default=20)
    parser.add_argument("--rho", type=float, default=0.2)
    parser.add_argument("--beta", type=float, nargs="+", default=[0.6, 0.6])
    parser.add_argument("--trace-order", type=int, default=6)
    parser.add_argument("--neumann-terms", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark/benchmark.csv"))
    return parser


def _time_fit(model, X, y, W):
    started = time.perf_counter()
    fit = model.fit(X, y, W)
    return fit, time.perf_counter() - started


def main() -> None:
    args = build_parser().parse_args()
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    beta = np.asarray(args.beta, dtype=float)
    rows: list[dict[str, object]] = []

    for n in args.exact_sizes:
        if n % args.blocks:
            raise ValueError(f"exact size {n} must be divisible by blocks")
        for rep in range(args.repeats):
            data = simulate_sar(
                n,
                beta,
                args.rho,
                blocks=args.blocks,
                exact_response=True,
                seed=args.seed + 10_000 * n + rep,
            )
            exact_model = DenseSARQMLE()
            fast_model = FastSARQMLE(trace_order=args.trace_order)
            if rep % 2 == 0:
                exact, exact_seconds = _time_fit(exact_model, data.X, data.y, data.W)
                fast, fast_seconds = _time_fit(fast_model, data.X, data.y, data.W)
            else:
                fast, fast_seconds = _time_fit(fast_model, data.X, data.y, data.W)
                exact, exact_seconds = _time_fit(exact_model, data.X, data.y, data.W)

            difference = compare_fits(exact, fast)
            rows.append(
                {
                    "n": n,
                    "rep": rep,
                    "regime": "exact_validation",
                    "exact_seconds": exact_seconds,
                    "fast_seconds": fast_seconds,
                    "speedup": exact_seconds / fast_seconds,
                    **difference,
                    "fast_rho_error": abs(fast.rho - args.rho),
                    "exact_rho_error": abs(exact.rho - args.rho),
                    "logdet_error_bound": fast.diagnostics["logdet_error_bound"],
                    "H3_nnz": fast.diagnostics.get("H3_nnz", np.nan),
                    "sparse_storage_mb": fast.diagnostics.get("sparse_storage_bytes", np.nan) / 1e6,
                }
            )
        print(f"validated n={n} ({args.repeats} repeats)")

    for n in args.fast_sizes:
        if n % args.blocks:
            raise ValueError(f"fast size {n} must be divisible by blocks")
        for rep in range(args.repeats):
            started = time.perf_counter()
            data = simulate_sar(
                n,
                beta,
                args.rho,
                blocks=args.blocks,
                neumann_terms=args.neumann_terms,
                seed=args.seed + 1_000_000 + 10_000 * n + rep,
            )
            data_seconds = time.perf_counter() - started
            fit, fit_seconds = _time_fit(
                FastSARQMLE(trace_order=args.trace_order), data.X, data.y, data.W
            )
            rows.append(
                {
                    "n": n,
                    "rep": rep,
                    "regime": "fast_scaling",
                    "data_seconds": data_seconds,
                    "fast_seconds": fit_seconds,
                    "total_seconds": data_seconds + fit_seconds,
                    "fast_rho_error": abs(fit.rho - args.rho),
                    "beta_l2_error": np.linalg.norm(fit.beta - beta),
                    "neumann_response_error_bound": data.response_error_bound,
                    "logdet_error_bound": fit.diagnostics["logdet_error_bound"],
                    "W_nnz": data.W.nnz,
                    "H2_nnz": fit.diagnostics.get("H2_nnz", np.nan),
                    "H3_nnz": fit.diagnostics.get("H3_nnz", np.nan),
                    "sparse_storage_mb": fit.diagnostics.get("sparse_storage_bytes", np.nan) / 1e6,
                    "converged": fit.converged,
                }
            )
        print(f"scaled n={n} ({args.repeats} repeats)")

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output, index=False)
    config_path = args.output.with_suffix(".json")
    config_path.write_text(json.dumps(vars(args), indent=2, default=str))

    summary_rows: list[dict[str, object]] = []
    for (regime, n), group in frame.groupby(["regime", "n"], sort=True):
        row: dict[str, object] = {"regime": regime, "n": n, "repeats": len(group)}
        for column in [
            "exact_seconds",
            "fast_seconds",
            "total_seconds",
            "speedup",
            "rho_absolute_difference",
            "beta_l2_difference",
            "fast_rho_error",
            "beta_l2_error",
            "W_nnz",
            "H2_nnz",
            "H3_nnz",
            "sparse_storage_mb",
        ]:
            if column in group and group[column].notna().any():
                row[f"{column}_median"] = float(group[column].median())
                row[f"{column}_mean"] = float(group[column].mean())
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"Saved {args.output} and {summary_path}")


if __name__ == "__main__":
    main()
