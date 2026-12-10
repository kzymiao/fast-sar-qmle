"""Plot exact-vs-fast inference accuracy and runtime."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

INPUT = Path("results/benchmark/inference_benchmark_summary.csv")
OUTPUT_DIR = Path("results/figures")
PARAMETERS = ["beta1", "beta2", "rho"]
LABELS = {"dense_exact": "dense exact", "fast": "fast polynomial"}


def main() -> None:
    data = pd.read_csv(INPUT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex="col")
    for col, parameter in enumerate(PARAMETERS):
        panel = data[data["parameter"] == parameter]
        for method in ["dense_exact", "fast"]:
            curve = panel[panel["method"] == method].sort_values("n")
            axes[0, col].plot(curve["n"], curve["rmse"], marker="o", label=LABELS[method])
            axes[1, col].plot(curve["n"], curve["cp95"], marker="o", label=LABELS[method])
        axes[0, col].set_title(parameter)
        axes[0, col].set_ylabel("RMSE" if col == 0 else "")
        axes[1, col].set_ylabel("95% coverage" if col == 0 else "")
        axes[1, col].axhline(0.95, linestyle="--", linewidth=1)
        axes[1, col].set_xlabel("n")
        axes[1, col].set_ylim(0.85, 1.01)
        axes[0, col].grid(alpha=0.25)
        axes[1, col].grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Exact and fast SAR inference agree")
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(OUTPUT_DIR / "inference_accuracy.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "inference_accuracy.pdf", bbox_inches="tight")
    plt.close(fig)

    # Timing is duplicated by parameter; use one row per n/method.
    timing = data[data["parameter"] == "rho"].copy()
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    for method in ["dense_exact", "fast"]:
        curve = timing[timing["method"] == method].sort_values("n")
        ax.plot(curve["n"], curve["total_seconds_median"], marker="o", label=LABELS[method])
    ax.set_yscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("Median fit + inference time (seconds)")
    ax.set_title("End-to-end estimation and inference runtime")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "inference_runtime.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "inference_runtime.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved inference figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
