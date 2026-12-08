
from pathlib import Path
from datetime import datetime
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.detection import calibrate_thresholds
from src.pipeline.sequential import process_batch
from src.pipeline.replay import replay_batches
from src.pipeline.multiprocessing_pipeline import (
    run_multiprocessing_pipeline,
)

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "stress_tests"


def expand_channels(data, thresholds, target, seed=42):
    """
    Use real channels up to the recorded channel count.
    Beyond that, make time-shifted copies of real data.

    Returns expanded data, thresholds and channel type.
    """
    real_count, n_samples = data.shape

    if target <= real_count:
        return (
            np.ascontiguousarray(data[:target]),
            thresholds[:target].copy(),
            "real",
        )

    rng = np.random.default_rng(seed)

    expanded = np.empty(
        (target, n_samples), dtype=np.float32
    )
    expanded_thresholds = np.empty(
        target, dtype=np.float32
    )

    expanded[:real_count] = data
    expanded_thresholds[:real_count] = thresholds

    for ch in range(real_count, target):
        source = ch % real_count
        shift = int(rng.integers(1, n_samples))

        expanded[ch] = np.roll(data[source], shift)
        expanded_thresholds[ch] = thresholds[source]

    return expanded, expanded_thresholds, "synthetic_extended"


def run_sequential(signals, fs, batch_samples,
                   thresholds, duration, speed):
    """Timed sequential replay using the existing stages."""
    records = []

    for item in replay_batches(
        signals,
        sampling_rate=fs * speed,
        batch_samples=batch_samples,
        max_seconds=duration / speed,
    ):
        _, stages = process_batch(
            item["data"],
            item["batch_id"],
            thresholds,
        )

        finished = time.perf_counter_ns()

        latency = (
            finished - item["scheduled_ns"]
        ) / 1e6

        records.append({
            "batch_id": item["batch_id"],
            "channels": signals.shape[0],
            "scheduled_ns": item["scheduled_ns"],
            "finished_ns": finished,
            "scheduling_delay_ms": (
                item["arrival_ns"] - item["scheduled_ns"]
            ) / 1e6,
            "detection_ms": stages["detection_ms"],
            "decoding_ms": stages["decoding_ms"],
            "output_ms": stages["output_ms"],
            "processing_ms": (
                finished - item["arrival_ns"]
            ) / 1e6,
            "end_to_end_ms": latency,
            "miss_5ms": latency > 5,
            "miss_150ms": latency > 150,
        })

    return pd.DataFrame(records)


def summarize(df, architecture, channels,
              channel_type, speed, repeat,
              fs, batch_samples):

    latency = df["end_to_end_ms"]

    elapsed = (
        df["finished_ns"].max()
        - df["scheduled_ns"].min()
    ) / 1e9

    summary = {
        "architecture": architecture,
        "channels": channels,
        "channel_type": channel_type,
        "speed": speed,
        "repeat": repeat,
        "batch_samples": batch_samples,
        "batch_interval_ms": (
            1000 * batch_samples / (fs * speed)
        ),
        "completed_batches": len(df),
        "mean_latency_ms": latency.mean(),
        "p50_latency_ms": latency.median(),
        "p95_latency_ms": latency.quantile(0.95),
        "p99_latency_ms": latency.quantile(0.99),
        "max_latency_ms": latency.max(),
        "miss_rate_5ms": (latency > 5).mean() * 100,
        "miss_rate_150ms": (
            (latency > 150).mean() * 100
        ),
        "throughput_batches_sec": len(df) / elapsed,
        "mean_scheduling_delay_ms": (
            df["scheduling_delay_ms"].mean()
        ),
        "mean_detection_ms": df["detection_ms"].mean(),
        "mean_decoding_ms": df["decoding_ms"].mean(),
        "mean_output_ms": df["output_ms"].mean(),
    }

    queue_cols = [
        "input_queue_wait_ms",
        "decode_queue_wait_ms",
        "output_queue_wait_ms",
    ]

    if all(c in df.columns for c in queue_cols):
        summary["mean_queue_wait_ms"] = (
            df[queue_cols].sum(axis=1).mean()
        )
    else:
        summary["mean_queue_wait_ms"] = 0.0

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--channels", nargs="+", type=int,
        default=[16, 64, 93, 256, 512, 1024]
    )
    parser.add_argument(
        "--speed", nargs="+", type=float,
        default=[1, 4]
    )
    parser.add_argument(
        "--repeats", type=int, default=3
    )
    parser.add_argument(
        "--duration", type=float, default=3
    )
    parser.add_argument(
        "--batch-ms", type=float, default=5
    )

    args = parser.parse_args()

    if (args.repeats < 1 or args.duration <= 0
            or args.batch_ms <= 0
            or any(c < 1 for c in args.channels)
            or any(s <= 0 for s in args.speed)):
        parser.error("All numeric parameters must be positive")

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = RESULTS_DIR / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    signals = np.load(DATA_DIR / "neural_data.npy")

    with open(DATA_DIR / "metadata.json") as f:
        metadata = json.load(f)

    fs = metadata["sampling_rate_hz"]

    batch_samples = max(
        1, round(fs * args.batch_ms / 1000)
    )

    calibration_samples = int(fs * 5)

    thresholds = calibrate_thresholds(
        signals[:, :calibration_samples]
    )

    source_data = signals[:, calibration_samples:]

    # Only retain the portion needed for this study.
    needed_samples = int(args.duration * fs)
    needed_samples = (
        needed_samples // batch_samples
    ) * batch_samples

    if needed_samples > source_data.shape[1]:
        parser.error(
            "Requested duration and replay speed exceed "
            "the available recording."
        )

    source_data = source_data[:, :needed_samples]

    summaries = []

    for speed in args.speed:
        for channels in args.channels:

            expanded, expanded_thresholds, kind = (
                expand_channels(
                    source_data,
                    thresholds,
                    channels,
                    seed=42,
                )
            )

            for repeat in range(1, args.repeats + 1):

                # Alternate architecture order across repeats.
                architectures = (
                    ["sequential", "multiprocessing"]
                    if repeat % 2
                    else ["multiprocessing", "sequential"]
                )

                for architecture in architectures:
                    print(
                        f"\nRunning {architecture} | "
                        f"{channels} channels | "
                        f"{speed}x replay | "
                        f"repeat {repeat}",
                        flush=True,
                    )

                    if architecture == "sequential":
                        df = run_sequential(
                            expanded,
                            fs,
                            batch_samples,
                            expanded_thresholds,
                            args.duration,
                            speed,
                        )
                    else:
                        df, _ = run_multiprocessing_pipeline(
                            signals=expanded,
                            sampling_rate=fs * speed,
                            batch_samples=batch_samples,
                            thresholds=expanded_thresholds,
                            duration_seconds=args.duration / speed,
                        )

                    summary = summarize(
                        df, architecture, channels,
                        kind, speed, repeat,
                        fs, batch_samples,
                    )

                    filename = (
                        f"{architecture}_ch{channels}"
                        f"_speed{speed:g}_rep{repeat}"
                    )

                    df.to_csv(
                        output_dir / f"{filename}.csv",
                        index=False,
                    )

                    summaries.append(summary)

                    # Save incrementally in case a later run fails.
                    pd.DataFrame(summaries).to_csv(
                        output_dir / "summary.csv",
                        index=False,
                    )

                    print(
                        f"Mean={summary['mean_latency_ms']:.3f} ms "
                        f"P99={summary['p99_latency_ms']:.3f} ms "
                        f"Miss5={summary['miss_rate_5ms']:.2f}%"
                    )

            del expanded

    (output_dir / "config.json").write_text(
        json.dumps({
            "channels": args.channels,
            "speeds": args.speed,
            "repeats": args.repeats,
            "duration_seconds": args.duration,
            "batch_ms": args.batch_ms,
            "dataset": metadata["dataset"],
            "real_channels": signals.shape[0],
        }, indent=2)
    )

    print("\nSTRESS TEST COMPLETE")
    print("Results:", output_dir)


if __name__ == "__main__":
    main()
