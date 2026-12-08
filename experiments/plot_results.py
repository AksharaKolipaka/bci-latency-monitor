
from pathlib import Path
import argparse

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "stress_tests"


def plot_metric(df, metric, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(9, 5))

    for (speed, architecture), group in df.groupby(
        ["speed", "architecture"]
    ):
        grouped = (
            group.groupby("channels")[metric]
            .agg(["mean", "std"])
            .reset_index()
            .sort_values("channels")
        )

        std = grouped["std"].fillna(0)
        mean = grouped["mean"]

        if metric.startswith("miss_rate"):
            lower_error = np.minimum(std, mean)
            upper_error = np.minimum(std, 100 - mean)
            errors = [lower_error, upper_error]
        else:
            errors = std

        ax.errorbar(
            grouped["channels"],
            mean,
            yerr=errors,
            marker="o",
            capsize=3,
            label=f"{architecture} ({speed:g}x)",
        )

    ax.set_title(title)
    ax.set_xlabel("Number of neural channels")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend()
    if metric.startswith("miss_rate"):
        ax.set_ylim(bottom=0)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    if args.run_dir is None:
        runs = sorted(
            p for p in RESULTS_DIR.iterdir()
            if p.is_dir() and (p / "summary.csv").exists()
        )
        if not runs:
            raise RuntimeError("No stress-test results found")
        run_dir = runs[-1]
    else:
        run_dir = args.run_dir

    df = pd.read_csv(run_dir / "summary.csv")

    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)

    plots = [
        (
            "mean_latency_ms",
            "Mean latency (ms)",
            "Mean End-to-End Latency",
            "mean_latency.png",
        ),
        (
            "p99_latency_ms",
            "P99 latency (ms)",
            "P99 End-to-End Latency",
            "p99_latency.png",
        ),
        (
            "miss_rate_5ms",
            "Miss rate (%)",
            "5 ms Deadline Miss Rate",
            "deadline_misses_5ms.png",
        ),
        (
            "miss_rate_150ms",
            "Miss rate (%)",
            "150 ms Deadline Miss Rate",
            "deadline_misses_150ms.png",
        ),
        (
            "throughput_batches_sec",
            "Completed batches/second",
            "Throughput",
            "throughput.png",
        ),
        (
            "mean_queue_wait_ms",
            "Queue / transfer time (ms)",
            "Mean Queue Waiting Time",
            "queue_wait.png",
        ),
        (
            "mean_detection_ms",
            "Detection time (ms)",
            "Detection Stage Duration",
            "detection_latency.png",
        ),
    ]

    for metric, ylabel, title, filename in plots:
        plot_metric(
            df, metric, ylabel, title,
            figures / filename,
        )

    print("Graphs saved to:", figures)


if __name__ == "__main__":
    main()
