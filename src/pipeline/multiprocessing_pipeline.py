
import multiprocessing as mp
import threading
import queue
import time

import pandas as pd

from src.pipeline.detection import detect_events
from src.pipeline.decoding import decode_events
from src.pipeline.output import generate_output
from src.pipeline.replay import replay_batches


def detection_worker(input_q, detection_q, ready_q, thresholds):
    """Worker 1: detect neural activity events."""
    ready_q.put("detection")

    while True:
        item = input_q.get()

        if item is None:
            detection_q.put(None)
            break

        batch_id, batch, timing = item

        timing["detect_start_ns"] = time.perf_counter_ns()
        events = detect_events(batch, thresholds)
        timing["detect_end_ns"] = time.perf_counter_ns()

        detection_q.put((batch_id, events, timing))


def decoding_worker(detection_q, decoding_q, ready_q):
    """Worker 2: classify the detected events."""
    ready_q.put("decoding")

    while True:
        item = detection_q.get()

        if item is None:
            decoding_q.put(None)
            break

        batch_id, events, timing = item

        timing["decode_start_ns"] = time.perf_counter_ns()
        decoded = decode_events(events)
        timing["decode_end_ns"] = time.perf_counter_ns()

        decoding_q.put((batch_id, decoded, timing))


def output_worker(decoding_q, result_q, ready_q):
    """Worker 3: produce simulated output commands."""
    ready_q.put("output")

    while True:
        item = decoding_q.get()

        if item is None:
            result_q.put(None)
            break

        batch_id, decoded, timing = item

        timing["output_start_ns"] = time.perf_counter_ns()
        result = generate_output(decoded, batch_id)
        timing["output_end_ns"] = time.perf_counter_ns()

        result_q.put((result, timing))


def run_multiprocessing_pipeline(
    signals,
    sampling_rate,
    batch_samples,
    thresholds,
    duration_seconds,
    queue_size=8,
):
    """
    Replay data through three separate CPU workers.

    Returns
    -------
    metrics_df : pandas.DataFrame
    outputs_df : pandas.DataFrame
    """

    # Use spawn for macOS compatibility.
    ctx = mp.get_context("spawn")

    input_q = ctx.Queue(maxsize=queue_size)
    detection_q = ctx.Queue(maxsize=queue_size)
    decoding_q = ctx.Queue(maxsize=queue_size)
    result_q = ctx.Queue(maxsize=queue_size)
    ready_q = ctx.Queue()

    workers = [
        ctx.Process(
            target=detection_worker,
            args=(input_q, detection_q, ready_q, thresholds),
            name="DetectionWorker",
        ),
        ctx.Process(
            target=decoding_worker,
            args=(detection_q, decoding_q, ready_q),
            name="DecodingWorker",
        ),
        ctx.Process(
            target=output_worker,
            args=(decoding_q, result_q, ready_q),
            name="OutputWorker",
        ),
    ]

    outputs = []
    timings = []
    collector_errors = []

    def collect_results():
        try:
            while True:
                item = result_q.get()

                if item is None:
                    break

                result, timing = item

                outputs.append(result)
                timings.append(timing)

        except Exception as exc:
            collector_errors.append(exc)

    collector = threading.Thread(
        target=collect_results,
        name="ResultCollector",
        daemon=True,
    )

    try:
        # --------------------------------------
        # 1. Start all workers
        # --------------------------------------

        for worker in workers:
            worker.start()

        # Wait until all three workers are ready.
        ready = set()

        for _ in workers:
            ready.add(ready_q.get(timeout=60))

        if ready != {"detection", "decoding", "output"}:
            raise RuntimeError("Workers did not initialize correctly")

        # Start collecting before submitting batches.
        collector.start()

        print("All multiprocessing workers are ready.")

        # --------------------------------------
        # 2. Begin real-time replay
        # --------------------------------------

        submitted = 0

        for item in replay_batches(
            signals=signals,
            sampling_rate=sampling_rate,
            batch_samples=batch_samples,
            max_seconds=duration_seconds,
        ):
            timing = {
                "batch_id": item["batch_id"],
                "channels": item["data"].shape[0],
                "samples": item["data"].shape[1],
                "scheduled_ns": item["scheduled_ns"],
                "arrival_ns": item["arrival_ns"],
            }

            input_q.put((
                item["batch_id"],
                item["data"],
                timing,
            ))

            submitted += 1

            if submitted % 1000 == 0:
                print(
                    f"Submitted {submitted} batches "
                    f"({submitted * batch_samples / sampling_rate:.1f}s "
                    f"of neural data)",
                    flush=True,
                )

        # Tell the first worker there is no more data.
        # Workers propagate this signal downstream.
        input_q.put(None)

        # --------------------------------------
        # 3. Wait for completion
        # --------------------------------------

        for worker in workers:
            worker.join(timeout=120)

        for worker in workers:
            if worker.is_alive():
                raise RuntimeError(
                    f"{worker.name} did not finish"
                )

            if worker.exitcode != 0:
                raise RuntimeError(
                    f"{worker.name} failed: {worker.exitcode}"
                )

        collector.join(timeout=30)

        if collector.is_alive():
            raise RuntimeError("Result collector did not finish")

        if collector_errors:
            raise RuntimeError(
                f"Collector failed: {collector_errors[0]}"
            )

        if len(outputs) != submitted:
            raise RuntimeError(
                f"Expected {submitted} outputs, got {len(outputs)}"
            )

    finally:
        # Clean up workers if an error occurs.
        for worker in workers:
            if worker.is_alive():
                worker.terminate()

        for worker in workers:
            if worker.pid is not None:
                worker.join(timeout=2)

    # ------------------------------------------
    # 4. Convert timestamps into metrics
    # ------------------------------------------

    records = []

    for timing in timings:

        def ms(start, end):
            return (
                timing[end] - timing[start]
            ) / 1_000_000

        record = {
            "batch_id": timing["batch_id"],
            "channels": timing["channels"],
            "samples": timing["samples"],

            "scheduled_ns": timing["scheduled_ns"],
            "finished_ns": timing["output_end_ns"],

            "scheduling_delay_ms": ms(
                "scheduled_ns", "arrival_ns"
            ),

            "input_queue_wait_ms": ms(
                "arrival_ns", "detect_start_ns"
            ),

            "detection_ms": ms(
                "detect_start_ns", "detect_end_ns"
            ),

            "decode_queue_wait_ms": ms(
                "detect_end_ns", "decode_start_ns"
            ),

            "decoding_ms": ms(
                "decode_start_ns", "decode_end_ns"
            ),

            "output_queue_wait_ms": ms(
                "decode_end_ns", "output_start_ns"
            ),

            "output_ms": ms(
                "output_start_ns", "output_end_ns"
            ),

            "end_to_end_ms": ms(
                "scheduled_ns", "output_end_ns"
            ),
        }

        record["processing_ms"] = (
            record["detection_ms"]
            + record["decoding_ms"]
            + record["output_ms"]
        )

        record["miss_5ms"] = (
            record["end_to_end_ms"] > 5
        )

        record["miss_150ms"] = (
            record["end_to_end_ms"] > 150
        )

        records.append(record)

    metrics_df = pd.DataFrame(records)
    outputs_df = pd.DataFrame(outputs)

    metrics_df = metrics_df.sort_values(
        "batch_id"
    ).reset_index(drop=True)

    outputs_df = outputs_df.sort_values(
        "batch_id"
    ).reset_index(drop=True)

    return metrics_df, outputs_df
