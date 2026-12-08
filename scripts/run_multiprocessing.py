
from pathlib import Path
from datetime import datetime
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.detection import calibrate_thresholds
from src.pipeline.multiprocessing_pipeline import (
    run_multiprocessing_pipeline,
)

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "multiprocessing"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--duration",
        type=float,
        default=5.0
    )

    parser.add_argument(
        "--batch-ms",
        type=float,
        default=5.0
    )

    parser.add_argument(
        "--channels",
        type=int,
        default=93
    )

    args = parser.parse_args()

    # ----------------------------------------
    # 1. Load the neural recording
    # ----------------------------------------

    signals = np.load(
        DATA_DIR / "neural_data.npy"
    )

    with open(DATA_DIR / "metadata.json") as f:
        metadata = json.load(f)

    fs = metadata["sampling_rate_hz"]

    if args.channels < 1 or args.channels > signals.shape[0]:
        parser.error(
            f"--channels must be between 1 and {signals.shape[0]}"
        )

    if args.duration <= 0 or args.batch_ms <= 0:
        parser.error("Duration and batch size must be positive")

    # Select real recorded channels only.
    signals = signals[:args.channels]

    batch_samples = max(
        1,
        round(fs * args.batch_ms / 1000)
    )

    actual_batch_ms = (
        batch_samples / fs * 1000
    )

    # ----------------------------------------
    # 2. Calibrate thresholds
    # ----------------------------------------

    calibration_samples = min(
        int(fs * 5),
        signals.shape[1] // 2
    )

    thresholds = calibrate_thresholds(
        signals[:, :calibration_samples]
    )

    processing_data = signals[:, calibration_samples:]

    # ----------------------------------------
    # 3. Run multiprocessing pipeline
    # ----------------------------------------

    print("\nMULTIPROCESSING BCI PIPELINE")
    print("-" * 45)

    print("Channels:", args.channels)
    print("Sampling rate:", fs)
    print("Batch samples:", batch_samples)
    print("Batch interval:", round(actual_batch_ms, 4), "ms")

    metrics, outputs = run_multiprocessing_pipeline(
        signals=processing_data,
        sampling_rate=fs,
        batch_samples=batch_samples,
        thresholds=thresholds,
        duration_seconds=args.duration,
    )

    # ----------------------------------------
    # 4. Save experiment results
    # ----------------------------------------

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    metrics.to_csv(
        RESULTS_DIR / f"{run_id}_metrics.csv",
        index=False
    )

    outputs.to_csv(
        RESULTS_DIR / f"{run_id}_outputs.csv",
        index=False
    )

    # ----------------------------------------
    # 5. Calculate summary statistics
    # ----------------------------------------

    latency = metrics["end_to_end_ms"]

    summary = {
        "architecture": "multiprocessing",
        "channels": args.channels,
        "sampling_rate_hz": fs,
        "batch_samples": batch_samples,
        "batch_interval_ms": actual_batch_ms,
        "processed_batches": len(metrics),
        "mean_latency_ms": float(latency.mean()),
        "p50_latency_ms": float(latency.median()),
        "p95_latency_ms": float(latency.quantile(0.95)),
        "p99_latency_ms": float(latency.quantile(0.99)),
        "max_latency_ms": float(latency.max()),
        "miss_rate_5ms": float(
            (latency > 5).mean() * 100
        ),
        "miss_rate_150ms": float(
            (latency > 150).mean() * 100
        ),
    }

    # Completion throughput includes time until
    # the final batch finishes, not only input pacing.
    first_scheduled = metrics["scheduled_ns"].min()
    last_finished = metrics["finished_ns"].max()

    elapsed_seconds = (
        last_finished - first_scheduled
    ) / 1e9

    summary["throughput_batches_per_sec"] = (
        len(metrics) / elapsed_seconds
    )

    summary["mean_detection_ms"] = float(
        metrics["detection_ms"].mean()
    )

    summary["mean_decoding_ms"] = float(
        metrics["decoding_ms"].mean()
    )

    summary["mean_output_ms"] = float(
        metrics["output_ms"].mean()
    )

    summary["mean_queue_wait_ms"] = float(
        metrics[
            [
                "input_queue_wait_ms",
                "decode_queue_wait_ms",
                "output_queue_wait_ms",
            ]
        ].sum(axis=1).mean()
    )

    with open(
        RESULTS_DIR / f"{run_id}_summary.json",
        "w"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\nRESULTS")
    print("-" * 45)

    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nResults saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
