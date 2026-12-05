"""Create project benchmark figures from repeated-run summaries."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INPUT = Path("results/benchmark/benchmark_summary.csv")
OUTPUT = Path("results/figures")


def main() -> None:
    frame = pd.read_csv(INPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    validation = frame[frame["regime"] == "exact_validation"].copy()
    scaling = frame[frame["regime"] == "fast_scaling"].copy()

    if not validation.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        axes[0].plot(validation["n"], validation["exact_seconds_median"], marker="o", label="dense exact")
        axes[0].plot(validation["n"], validation["fast_seconds_median"], marker="o", label="fast moment")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("n")
        axes[0].set_ylabel("Median fit time (seconds, log scale)")
        axes[0].set_title("Exact vs fast QMLE")
        axes[0].legend()
        axes[0].grid(alpha=0.25)

        axes[1].plot(validation["n"], validation["rho_absolute_difference_median"], marker="o")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("n")
        axes[1].set_ylabel(r"Median $|\hat\rho_{fast}-\hat\rho_{exact}|$")
        axes[1].set_title("Approximation agreement")
        axes[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUTPUT / "exact_vs_fast.png", dpi=250, bbox_inches="tight")
        fig.savefig(OUTPUT / "exact_vs_fast.pdf", bbox_inches="tight")
        plt.close(fig)

    if not scaling.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        axes[0].plot(scaling["n"], scaling["total_seconds_median"], marker="o", label="total")
        axes[0].plot(scaling["n"], scaling["fast_seconds_median"], marker="o", label="QMLE fit")
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("n")
        axes[0].set_ylabel("Median seconds (log scale)")
        axes[0].set_title("Fast sparse scaling")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.25, which="both")

        axes[1].plot(scaling["n"], scaling["W_nnz_median"], marker="o", label="W")
        axes[1].plot(scaling["n"], scaling["H2_nnz_median"], marker="o", label=r"$H^2$")
        axes[1].plot(scaling["n"], scaling["H3_nnz_median"], marker="o", label=r"$H^3$")
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("n")
        axes[1].set_ylabel("Median nonzero entries (log scale)")
        axes[1].set_title("Sparse-power fill-in")
        axes[1].legend()
        axes[1].grid(alpha=0.25, which="both")
        fig.tight_layout()
        fig.savefig(OUTPUT / "fast_scaling.png", dpi=250, bbox_inches="tight")
        fig.savefig(OUTPUT / "fast_scaling.pdf", bbox_inches="tight")
        plt.close(fig)

    print(f"Figures written to {OUTPUT}")


if __name__ == "__main__":
    main()
