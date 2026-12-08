
import numpy as np
import pandas as pd


def summarize_metrics(records, elapsed_seconds):
    """
    Summarize completed-batch latency measurements.
    All latency columns are in milliseconds.
    """

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("No batches were processed")

    latency = df["end_to_end_ms"]

    summary = {
        "total_batches": len(df),

        "mean_latency_ms": float(latency.mean()),
        "median_latency_ms": float(latency.median()),
        "p95_latency_ms": float(latency.quantile(0.95)),
        "p99_latency_ms": float(latency.quantile(0.99)),

        "mean_processing_ms": float(
            df["processing_ms"].mean()
        ),

        "mean_scheduling_delay_ms": float(
            df["scheduling_delay_ms"].mean()
        ),

        "max_latency_ms": float(latency.max()),

        "throughput_batches_per_sec": float(
            len(df) / elapsed_seconds
        ),

        "miss_rate_5ms": float(
            (latency > 5.0).mean() * 100
        ),

        "miss_rate_150ms": float(
            (latency > 150.0).mean() * 100
        ),
    }

    return summary


def print_summary(summary):
    print("\nREAL-TIME PIPELINE RESULTS")
    print("-" * 45)

    print(
        f"Processed batches: {summary['total_batches']}"
    )

    fields = [
        ("mean_latency_ms", "Mean end-to-end latency", "ms"),
        ("median_latency_ms", "Median latency", "ms"),
        ("p95_latency_ms", "P95 latency", "ms"),
        ("p99_latency_ms", "P99 latency", "ms"),
        ("max_latency_ms", "Maximum latency", "ms"),
        ("mean_processing_ms", "Mean processing time", "ms"),
        ("mean_scheduling_delay_ms", "Mean scheduling delay", "ms"),
        ("throughput_batches_per_sec", "Throughput", "batches/s"),
        ("miss_rate_5ms", "5 ms deadline misses", "%"),
        ("miss_rate_150ms", "150 ms deadline misses", "%"),
    ]

    for key, label, unit in fields:
        print(f"{label}: {summary[key]:.4f} {unit}")
