from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INPUT = Path("results/benchmark/benchmark_summary.csv")
OUTPUT_DIR = Path("results/figures")


def main():
    df = pd.read_csv(INPUT)

    df = (
        df[df["regime"] == "exact_validation"]
        .sort_values("n")
        .copy()
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.0, 4.2))

    ax.plot(
        df["n"],
        df["speedup_median"],
        marker="o",
        linewidth=2,
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel("n")
    ax.set_ylabel("Median speedup (exact / fast)")
    ax.set_title("QMLE speedup")

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "qmle_speedup.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        OUTPUT_DIR / "qmle_speedup.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        df[
            ["n", "speedup_median"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
