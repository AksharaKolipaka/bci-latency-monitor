
from pathlib import Path
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd

# Allow imports from the project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.detection import calibrate_thresholds
from src.pipeline.sequential import process_batch
from src.pipeline.replay import replay_batches

from src.monitoring.metrics import (
    summarize_metrics,
    print_summary,
)


DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Replay duration in seconds"
    )

    parser.add_argument(
        "--batch-ms",
        type=float,
        default=5.0,
        help="Target batch duration in milliseconds"
    )

    parser.add_argument(
        "--channels",
        type=int,
        default=93,
        help="Number of neural channels to process"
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

    sampling_rate = metadata["sampling_rate_hz"]

    if not 1 <= args.channels <= signals.shape[0]:
        parser.error(
            f"Channel count must be between 1 and {signals.shape[0]}"
        )

    signals = signals[:args.channels, :]

    channels, total_samples = signals.shape

    print("\nALLEN NEUROPIXELS REAL-TIME REPLAY")
    print("-" * 45)
    print("Channels:", channels)
    print("Sampling rate:", sampling_rate)
    print("Recording samples:", total_samples)

    # ----------------------------------------
    # 2. Configure batch size
    # ----------------------------------------

    batch_samples = max(
        1,
        round(sampling_rate * args.batch_ms / 1000)
    )

    actual_batch_ms = (
        batch_samples / sampling_rate * 1000
    )

    print("Samples per batch:", batch_samples)
    print("Actual batch interval:", actual_batch_ms, "ms")

    # ----------------------------------------
    # 3. Calibrate on the first five seconds
    # ----------------------------------------

    calibration_samples = min(
        int(sampling_rate * 5),
        total_samples // 2
    )

    baseline = signals[:, :calibration_samples]

    thresholds = calibrate_thresholds(baseline)

    # Replay the remaining recording
    processing_data = signals[:, calibration_samples:]

    # ----------------------------------------
    # 4. Start the real-time replay
    # ----------------------------------------

    print("\nStarting real-time replay...")

    metrics = []
    outputs = []

    wall_start_ns = time.perf_counter_ns()

    for item in replay_batches(
        signals=processing_data,
        sampling_rate=sampling_rate,
        batch_samples=batch_samples,
        max_seconds=args.duration,
    ):

        # Process the neural batch
        result, stage_metrics = process_batch(
            batch=item["data"],
            batch_id=item["batch_id"],
            thresholds=thresholds,
        )

        # Timestamp immediately after processing
        finished_ns = time.perf_counter_ns()

        # Timing in milliseconds
        scheduling_delay_ms = (
            item["arrival_ns"] - item["scheduled_ns"]
        ) / 1_000_000

        processing_ms = (
            finished_ns - item["arrival_ns"]
        ) / 1_000_000

        end_to_end_ms = (
            finished_ns - item["scheduled_ns"]
        ) / 1_000_000

        record = {
            **stage_metrics,
            "scheduled_ns": item["scheduled_ns"],
            "arrival_ns": item["arrival_ns"],
            "finished_ns": finished_ns,

            "scheduling_delay_ms": scheduling_delay_ms,
            "processing_ms": processing_ms,
            "end_to_end_ms": end_to_end_ms,

            "miss_5ms": end_to_end_ms > 5.0,
            "miss_150ms": end_to_end_ms > 150.0,
        }

        metrics.append(record)
        outputs.append(result)

    wall_end_ns = time.perf_counter_ns()

    elapsed_seconds = (
        wall_end_ns - wall_start_ns
    ) / 1_000_000_000

    # ----------------------------------------
    # 5. Save raw measurements
    # ----------------------------------------

    metrics_df = pd.DataFrame(metrics)
    outputs_df = pd.DataFrame(outputs)

    metrics_df.to_csv(
        RESULTS_DIR / "realtime_metrics.csv",
        index=False
    )

    outputs_df.to_csv(
        RESULTS_DIR / "realtime_outputs.csv",
        index=False
    )

    # ----------------------------------------
    # 6. Calculate summary statistics
    # ----------------------------------------

    summary = summarize_metrics(
        metrics,
        elapsed_seconds
    )

    print_summary(summary)

    summary["architecture"] = "sequential"
    summary["channels"] = channels
    summary["batch_samples"] = batch_samples
    summary["batch_interval_ms"] = actual_batch_ms
    summary["replay_duration_seconds"] = args.duration
    summary["elapsed_seconds"] = elapsed_seconds
    summary["channels"] = channels

    with open(
        RESULTS_DIR / "realtime_summary.json", "w"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\nResults saved successfully!")
    print("Files:")
    print("  results/realtime_metrics.csv")
    print("  results/realtime_outputs.csv")
    print("  results/realtime_summary.json")


if __name__ == "__main__":
    main()
