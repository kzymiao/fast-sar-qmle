"""Sensitivity of fast SAR QMLE to trace approximation order."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fastsar.moments import (
    exact_sparse_moments6,
    logdet_neumann,
)
from fastsar.qmle import FastSARQMLE
from fastsar.reference import DenseSARQMLE
from fastsar.simulation import simulate_sar


def parse_ints(value):
    return [
        int(x)
        for x in value.split(",")
        if x.strip()
    ]


def parse_floats(value):
    return [
        float(x)
        for x in value.split(",")
        if x.strip()
    ]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sizes",
        type=parse_ints,
        default=[200, 400, 800],
    )

    parser.add_argument(
        "--orders",
        type=parse_ints,
        default=[2, 4, 6],
    )

    parser.add_argument(
        "--rhos",
        type=parse_floats,
        default=[0.2, 0.5],
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--blocks",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/benchmark/"
            "trace_order_sensitivity.csv"
        ),
    )

    args = parser.parse_args()

    beta = np.array(
        [0.6, 0.6],
        dtype=float,
    )

    rows = []

    for rho_true in args.rhos:

        for n in args.sizes:

            if n % args.blocks:
                raise ValueError(
                    f"{n} must be divisible "
                    f"by {args.blocks}"
                )

            for rep in range(args.repeats):

                data = simulate_sar(
                    n,
                    beta,
                    rho_true,
                    blocks=args.blocks,
                    exact_response=True,
                    seed=(
                        args.seed
                        + int(1000 * rho_true)
                        + 10000 * n
                        + rep
                    ),
                )

                # Exact dense reference: once per dataset
                exact_start = time.perf_counter()

                exact = DenseSARQMLE().fit(
                    data.X,
                    data.y,
                    data.W,
                )

                exact_seconds = (
                    time.perf_counter()
                    - exact_start
                )

                # Compute all six moments once.
                # Each approximation order reuses them.
                moments, _ = exact_sparse_moments6(
                    data.W
                )

                # Exact log determinant evaluated
                # at the exact fitted rho.
                W_dense = data.W.toarray()

                S = (
                    np.eye(n)
                    - exact.rho * W_dense
                )

                _, exact_logdet = (
                    np.linalg.slogdet(S)
                )

                for order in args.orders:

                    start = time.perf_counter()

                    fast = FastSARQMLE(
                        trace_order=order
                    ).fit(
                        data.X,
                        data.y,
                        data.W,
                        moments=moments,
                    )

                    fast_seconds = (
                        time.perf_counter()
                        - start
                    )

                    approx_logdet = (
                        logdet_neumann(
                            exact.rho,
                            moments,
                            order=order,
                        )
                    )

                    rows.append(
                        {
                            "n": n,
                            "rho_true": rho_true,
                            "rep": rep,
                            "order": order,
                            "exact_seconds":
                                exact_seconds,
                            "fast_seconds":
                                fast_seconds,
                            "logdet_abs_error":
                                abs(
                                    approx_logdet
                                    - exact_logdet
                                ),
                            "rho_abs_difference":
                                abs(
                                    fast.rho
                                    - exact.rho
                                ),
                            "beta_l2_difference":
                                np.linalg.norm(
                                    fast.beta
                                    - exact.beta
                                ),
                            "loglik_abs_difference":
                                abs(
                                    fast.loglik
                                    - exact.loglik
                                ),
                            "error_bound":
                                fast.diagnostics[
                                    "logdet_error_bound"
                                ],
                        }
                    )

            print(
                f"completed n={n}, "
                f"rho={rho_true}"
            )

    frame = pd.DataFrame(rows)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        args.output,
        index=False,
    )

    summary = (
        frame
        .groupby(
            [
                "rho_true",
                "n",
                "order",
            ]
        )
        .agg(
            repeats=("rep", "size"),

            logdet_error_median=(
                "logdet_abs_error",
                "median",
            ),

            rho_difference_median=(
                "rho_abs_difference",
                "median",
            ),

            beta_difference_median=(
                "beta_l2_difference",
                "median",
            ),

            fast_seconds_median=(
                "fast_seconds",
                "median",
            ),

            error_bound_median=(
                "error_bound",
                "median",
            ),
        )
        .reset_index()
    )

    summary_path = args.output.with_name(
        args.output.stem
        + "_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        f"Saved {args.output}"
    )
    print(
        f"Saved {summary_path}"
    )


if __name__ == "__main__":
    main()
