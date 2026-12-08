
from pathlib import Path
from datetime import datetime
import argparse
import json
import multiprocessing as mp
import queue
import sys
import threading
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.detection import calibrate_thresholds
from src.pipeline.sequential import process_batch
from src.pipeline.multiprocessing_pipeline import (
    detection_worker,
    decoding_worker,
    output_worker,
)
from experiments.stress_test import expand_channels


def sequential_benchmark(batches, thresholds):
    outputs = []
    stage_times = []

    start_ns = time.perf_counter_ns()

    for batch_id, batch in enumerate(batches):
        result, metrics = process_batch(
            batch, batch_id, thresholds
        )
        outputs.append(result)
        stage_times.append(metrics)

    end_ns = time.perf_counter_ns()

    return outputs, stage_times, (
        end_ns - start_ns
    ) / 1e9


def multiprocessing_benchmark(batches, thresholds):
    ctx = mp.get_context("spawn")

    input_q = ctx.Queue(maxsize=8)
    detection_q = ctx.Queue(maxsize=8)
    decoding_q = ctx.Queue(maxsize=8)
    result_q = ctx.Queue(maxsize=8)
    ready_q = ctx.Queue()

    workers = [
        ctx.Process(
            target=detection_worker,
            args=(input_q, detection_q, ready_q, thresholds),
        ),
        ctx.Process(
            target=decoding_worker,
            args=(detection_q, decoding_q, ready_q),
        ),
        ctx.Process(
            target=output_worker,
            args=(decoding_q, result_q, ready_q),
        ),
    ]

    collected = []
    errors = []

    def collector():
        try:
            while True:
                try:
                    item = result_q.get(timeout=5)
                except queue.Empty:
                    if any(
                        p.exitcode is not None
                        and p.exitcode != 0
                        for p in workers
                    ):
                        raise RuntimeError("A worker failed")
                    continue

                if item is None:
                    break

                collected.append(item)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(
        target=collector,
        daemon=True
    )

    try:
        for worker in workers:
            worker.start()

        ready = set()
        for _ in workers:
            ready.add(ready_q.get(timeout=60))

        if ready != {
            "detection", "decoding", "output"
        }:
            raise RuntimeError("Worker readiness failed")

        thread.start()

        # Exclude worker startup, but include
        # queue transfer and processing.
        start_ns = time.perf_counter_ns()

        for batch_id, batch in enumerate(batches):
            payload = (
                batch_id,
                batch,
                {"batch_id": batch_id},
            )

            while True:
                try:
                    input_q.put(payload, timeout=2)
                    break
                except queue.Full:
                    if errors or any(
                        p.exitcode is not None
                        for p in workers
                    ):
                        raise RuntimeError(
                            "Worker stopped during submission"
                        )

        # Send one termination signal;
        # workers propagate it downstream.
        input_q.put(None, timeout=30)

        thread.join(timeout=120)

        if thread.is_alive() or errors:
            raise RuntimeError(
                f"Collector did not finish: {errors}"
            )

        end_ns = time.perf_counter_ns()

        for worker in workers:
            worker.join(timeout=10)
            if worker.exitcode != 0:
                raise RuntimeError(
                    f"Worker failed: {worker.exitcode}"
                )

    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            if worker.pid is not None:
                worker.join(timeout=2)

    if len(collected) != len(batches):
        raise RuntimeError(
            f"Expected {len(batches)} outputs, "
            f"received {len(collected)}"
        )

    collected.sort(key=lambda x: x[0]["batch_id"])

    outputs = [result for result, _ in collected]
    timings = [timing for _, timing in collected]

    stage_times = []
    for timing in timings:
        stage_times.append({
            "detection_ms": (
                timing["detect_end_ns"]
                - timing["detect_start_ns"]
            ) / 1e6,
            "decoding_ms": (
                timing["decode_end_ns"]
                - timing["decode_start_ns"]
            ) / 1e6,
            "output_ms": (
                timing["output_end_ns"]
                - timing["output_start_ns"]
            ) / 1e6,
            "queue_transfer_ms": (
                timing["decode_start_ns"]
                - timing["detect_end_ns"]
                + timing["output_start_ns"]
                - timing["decode_end_ns"]
            ) / 1e6,
        })

    return outputs, stage_times, (
        end_ns - start_ns
    ) / 1e9


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--channels",
        nargs="+",
        type=int,
        default=[16, 93, 256, 1024, 4096],
    )
    parser.add_argument(
        "--batches", type=int, default=500
    )
    parser.add_argument(
        "--repeats", type=int, default=3
    )
    parser.add_argument(
        "--batch-ms", type=float, default=5
    )

    args = parser.parse_args()

    if (
        args.batches < 1
        or args.repeats < 1
        or args.batch_ms <= 0
        or any(c < 1 for c in args.channels)
    ):
        parser.error("Invalid benchmark parameters")

    signals = np.load(
        ROOT / "data/processed/neural_data.npy",
        mmap_mode="r",
    )

    metadata = json.loads(
        (ROOT / "data/processed/metadata.json")
        .read_text()
    )

    fs = metadata["sampling_rate_hz"]
    batch_samples = max(
        1, round(fs * args.batch_ms / 1000)
    )

    calibration_samples = int(fs * 5)
    needed = args.batches * batch_samples

    if calibration_samples + needed > signals.shape[1]:
        parser.error(
            "Not enough recorded samples for this test"
        )

    baseline = np.asarray(
        signals[:, :calibration_samples]
    )

    thresholds = calibrate_thresholds(baseline)

    data = np.asarray(
        signals[
            :,
            calibration_samples:
            calibration_samples + needed
        ]
    )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        ROOT / "results" / "throughput" / run_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for channels in args.channels:
        expanded, selected_thresholds, kind = (
            expand_channels(
                data, thresholds, channels, seed=42
            )
        )

        batches = [
            expanded[
                :,
                i * batch_samples:
                (i + 1) * batch_samples
            ]
            for i in range(args.batches)
        ]

        for repeat in range(1, args.repeats + 1):
            order = (
                ["sequential", "multiprocessing"]
                if repeat % 2
                else ["multiprocessing", "sequential"]
            )

            reference_outputs = None

            for architecture in order:
                print(
                    f"{architecture} | {channels} channels "
                    f"| repeat {repeat}",
                    flush=True,
                )

                if architecture == "sequential":
                    outputs, timings, elapsed = (
                        sequential_benchmark(
                            batches, selected_thresholds
                        )
                    )
                else:
                    outputs, timings, elapsed = (
                        multiprocessing_benchmark(
                            batches, selected_thresholds
                        )
                    )

                # The output should match regardless
                # of execution architecture.
                if reference_outputs is None:
                    reference_outputs = outputs
                elif outputs != reference_outputs:
                    raise AssertionError(
                        "Pipeline outputs differ"
                    )

                tdf = pd.DataFrame(timings)

                row = {
                    "architecture": architecture,
                    "channels": channels,
                    "channel_type": kind,
                    "repeat": repeat,
                    "batches": len(outputs),
                    "batch_samples": batch_samples,
                    "elapsed_seconds": elapsed,
                    "throughput_batches_sec": (
                        len(outputs) / elapsed
                    ),
                    "mean_detection_ms": (
                        tdf["detection_ms"].mean()
                    ),
                    "mean_decoding_ms": (
                        tdf["decoding_ms"].mean()
                    ),
                    "mean_output_ms": (
                        tdf["output_ms"].mean()
                    ),
                }

                if "queue_transfer_ms" in tdf:
                    row["mean_queue_transfer_ms"] = (
                        tdf["queue_transfer_ms"].mean()
                    )
                else:
                    row["mean_queue_transfer_ms"] = 0.0

                rows.append(row)

                pd.DataFrame(rows).to_csv(
                    output_dir / "throughput.csv",
                    index=False,
                )

                print(
                    f"Throughput: "
                    f"{row['throughput_batches_sec']:.1f} "
                    f"batches/s",
                    flush=True,
                )

        del expanded
        del batches

    print("\nBENCHMARK COMPLETE")
    print("Results:", output_dir)


if __name__ == "__main__":
    main()
