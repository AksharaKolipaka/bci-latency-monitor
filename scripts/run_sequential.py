
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

# Make the project root importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.detection import calibrate_thresholds
from src.pipeline.sequential import process_batch


DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Processing window, in milliseconds
BATCH_MS = 5


def main():
    # ----------------------------------------
    # 1. Load neural data
    # ----------------------------------------

    signals = np.load(
        DATA_DIR / "neural_data.npy"
    )

    with open(DATA_DIR / "metadata.json") as f:
        metadata = json.load(f)

    fs = metadata["sampling_rate_hz"]

    channels, total_samples = signals.shape

    print("Loaded neural recording")
    print("Channels:", channels)
    print("Sampling frequency:", fs)
    print("Total samples:", total_samples)

    # ----------------------------------------
    # 2. Set batch size
    # ----------------------------------------

    batch_samples = max(
        1,
        round(fs * BATCH_MS / 1000)
    )

    actual_batch_ms = (
        batch_samples / fs * 1000
    )

    print("Samples per batch:", batch_samples)
    print("Actual batch duration:", actual_batch_ms, "ms")

    # ----------------------------------------
    # 3. Calibrate detection thresholds
    # ----------------------------------------

    calibration_samples = min(
        int(fs * 5),
        total_samples // 2
    )

    baseline = signals[:, :calibration_samples]

    thresholds = calibrate_thresholds(baseline)

    # Don't benchmark the calibration segment
    processing_data = signals[:, calibration_samples:]

    # ----------------------------------------
    # 4. Process every batch sequentially
    # ----------------------------------------

    all_metrics = []
    all_outputs = []

    batch_id = 0

    for start in range(
        0,
        processing_data.shape[1] - batch_samples + 1,
        batch_samples
    ):
        end = start + batch_samples

        batch = processing_data[:, start:end]

        result, metrics = process_batch(
            batch=batch,
            batch_id=batch_id,
            thresholds=thresholds,
        )

        all_outputs.append(result)
        all_metrics.append(metrics)

        batch_id += 1

    # ----------------------------------------
    # 5. Save results
    # ----------------------------------------

    metrics_df = pd.DataFrame(all_metrics)
    outputs_df = pd.DataFrame(all_outputs)

    metrics_df.to_csv(
        RESULTS_DIR / "sequential_metrics.csv",
        index=False
    )

    outputs_df.to_csv(
        RESULTS_DIR / "sequential_outputs.csv",
        index=False
    )

    # ----------------------------------------
    # 6. Summarize performance
    # ----------------------------------------

    latencies = metrics_df["processing_ms"]

    print("\nSequential Pipeline Results")
    print("---------------------------")
    print("Processed batches:", len(latencies))

    print(
        "Mean processing latency:",
        round(latencies.mean(), 4), "ms"
    )

    print(
        "Median processing latency:",
        round(latencies.median(), 4), "ms"
    )

    print(
        "P95 processing latency:",
        round(latencies.quantile(0.95), 4), "ms"
    )

    print(
        "P99 processing latency:",
        round(latencies.quantile(0.99), 4), "ms"
    )

    for deadline in [5, 150]:
        miss_rate = (
            (latencies > deadline).mean() * 100
        )

        print(
            f"Processing-time misses at {deadline} ms:",
            round(miss_rate, 2), "%"
        )

    print("\nResults saved in results/")


if __name__ == "__main__":
    main()
