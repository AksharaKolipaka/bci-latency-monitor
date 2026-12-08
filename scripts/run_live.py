
from pathlib import Path
from datetime import datetime
from time import perf_counter_ns
import argparse
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.detection import calibrate_thresholds
from src.pipeline.sequential import process_batch
from src.pipeline.replay import replay_batches

DATA_DIR = ROOT / "data" / "processed"
LIVE_DIR = ROOT / "results" / "live"
LIVE_DIR.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--batch-ms", type=float, default=5)
    args = parser.parse_args()

    if args.duration <= 0 or args.batch_ms <= 0:
        parser.error("Duration and batch size must be positive")

    # Load the recording and sampling frequency
    signals = np.load(DATA_DIR / "neural_data.npy")

    with open(DATA_DIR / "metadata.json") as f:
        metadata = json.load(f)

    fs = metadata["sampling_rate_hz"]
    channels, samples = signals.shape

    batch_samples = max(1, round(fs * args.batch_ms / 1000))
    batch_interval_ms = batch_samples / fs * 1000

    # Calibrate from the first five seconds
    calibration_samples = min(int(fs * 5), samples // 2)

    thresholds = calibrate_thresholds(
        signals[:, :calibration_samples]
    )

    processing_data = signals[:, calibration_samples:]

    # Create a unique run ID
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    metrics_path = LIVE_DIR / f"{run_id}.jsonl"
    info_path = LIVE_DIR / f"{run_id}.json"

    run_info = {
        "run_id": run_id,
        "architecture": "sequential",
        "status": "running",
        "channels": channels,
        "sampling_rate_hz": fs,
        "batch_samples": batch_samples,
        "batch_interval_ms": batch_interval_ms,
        "duration_seconds": args.duration,
        "dataset": metadata["dataset"],
        "metrics_file": metrics_path.name,
    }

    def save_info():
        temporary_path = info_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(run_info, indent=2))
        temporary_path.replace(info_path)

    save_info()

    print(f"Starting live experiment: {run_id}")
    print(f"Channels: {channels}")
    print(f"Batch interval: {batch_interval_ms:.3f} ms")
    print(f"Metrics: {metrics_path}")
    print("Open the Streamlit dashboard in another terminal.")

    # Buffering avoids writing to disk for every batch.
    buffer = []
    first_scheduled_ns = None
    last_flush_ns = perf_counter_ns()
    completed = 0
    misses_5ms = 0

    try:
        with open(metrics_path, "w") as file:
            for item in replay_batches(
                signals=processing_data,
                sampling_rate=fs,
                batch_samples=batch_samples,
                max_seconds=args.duration,
            ):
                if first_scheduled_ns is None:
                    first_scheduled_ns = item["scheduled_ns"]

                result, stages = process_batch(
                    batch=item["data"],
                    batch_id=item["batch_id"],
                    thresholds=thresholds,
                )

                finished_ns = perf_counter_ns()

                scheduling_delay_ms = (
                    item["arrival_ns"] - item["scheduled_ns"]
                ) / 1e6

                processing_ms = (
                    finished_ns - item["arrival_ns"]
                ) / 1e6

                end_to_end_ms = (
                    finished_ns - item["scheduled_ns"]
                ) / 1e6

                record = {
                    "batch_id": item["batch_id"],
                    "time_seconds": (
                        item["scheduled_ns"] - first_scheduled_ns
                    ) / 1e9,
                    "channels": channels,
                    "scheduling_delay_ms": scheduling_delay_ms,
                    "processing_ms": processing_ms,
                    "end_to_end_ms": end_to_end_ms,
                    "detection_ms": stages["detection_ms"],
                    "decoding_ms": stages["decoding_ms"],
                    "output_ms": stages["output_ms"],
                    "miss_5ms": end_to_end_ms > 5,
                    "miss_150ms": end_to_end_ms > 150,
                    "command": result["command"],
                }

                buffer.append(json.dumps(record) + "\n")

                completed += 1
                misses_5ms += int(end_to_end_ms > 5)

                now_ns = perf_counter_ns()

                # Publish approximately twice per second
                if now_ns - last_flush_ns >= 500_000_000:
                    file.writelines(buffer)
                    file.flush()
                    buffer.clear()
                    last_flush_ns = perf_counter_ns()

            # Publish remaining measurements
            if buffer:
                file.writelines(buffer)
                file.flush()

        run_info["status"] = "completed"

    except BaseException:
        run_info["status"] = "interrupted"
        raise

    finally:
        run_info["completed_batches"] = completed
        run_info["misses_5ms"] = misses_5ms
        save_info()

    print("\nExperiment complete!")
    print(f"Processed batches: {completed}")
    print(f"5 ms deadline misses: {misses_5ms}")
    print(f"Results saved to: {metrics_path}")


if __name__ == "__main__":
    main()
