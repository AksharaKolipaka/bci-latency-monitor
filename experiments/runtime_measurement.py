"""Stage 2 measurement contract; legacy pipeline metrics are untouched."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = "runtime-study-v1"
TIMESTAMPS = ["scheduled_ns", "arrival_ns", "detect_start_ns", "detect_end_ns",
              "decode_start_ns", "decode_end_ns", "output_start_ns", "output_end_ns",
              "collector_received_ns"]
INTERVALS = {
    "scheduling_delay_ms": ("scheduled_ns", "arrival_ns"),
    "input_coordination_ms": ("arrival_ns", "detect_start_ns"),
    "detection_ms": ("detect_start_ns", "detect_end_ns"),
    "decode_coordination_ms": ("detect_end_ns", "decode_start_ns"),
    "decoding_ms": ("decode_start_ns", "decode_end_ns"),
    "output_coordination_ms": ("decode_end_ns", "output_start_ns"),
    "output_ms": ("output_start_ns", "output_end_ns"),
    "result_delivery_ms": ("output_end_ns", "collector_received_ns"),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validate_ids(ids, count):
    if len(ids) != count or sorted(ids) != list(range(count)):
        raise ValueError("Missing, duplicated, or unexpected batch identifiers")


def derive_records(records, count, detailed=True):
    df = pd.DataFrame(records).sort_values("batch_id").reset_index(drop=True)
    validate_ids(df.batch_id.tolist(), count)
    columns = TIMESTAMPS if detailed else ["scheduled_ns", "arrival_ns", "collector_received_ns"]
    values = df[columns].to_numpy(dtype=np.int64)
    if not np.isfinite(df[columns].to_numpy()).all() or (np.diff(values, axis=1) < 0).any():
        raise ValueError("Invalid or nonmonotonic timing boundaries")
    df["response_latency_ms"] = (df.collector_received_ns - df.scheduled_ns) / 1e6
    df["scheduling_delay_ms"] = (df.arrival_ns - df.scheduled_ns) / 1e6
    if detailed:
        for name, (start, end) in INTERVALS.items():
            df[name] = (df[end] - df[start]) / 1e6
        df["compute_ms"] = df[["detection_ms", "decoding_ms", "output_ms"]].sum(axis=1)
        df["coordination_ms"] = df[["input_coordination_ms", "decode_coordination_ms",
                                      "output_coordination_ms", "result_delivery_ms"]].sum(axis=1)
        df["output_complete_latency_ms"] = (df.output_end_ns - df.scheduled_ns) / 1e6
        if not np.allclose(df[list(INTERVALS)].sum(axis=1), df.response_latency_ms, atol=1e-9, rtol=0):
            raise ValueError("Latency decomposition failed")
    for deadline in (5, 150):
        df[f"miss_{deadline}ms"] = df.response_latency_ms > deadline
    return df


def summarize(df, start_ns):
    elapsed = (int(df.collector_received_ns.max()) - start_ns) / 1e9
    if elapsed <= 0 or (df.scheduled_ns < start_ns).any():
        raise ValueError("Invalid completion throughput interval")
    result = {"batches": len(df), "start_ns": start_ns,
              "last_collected_ns": int(df.collector_received_ns.max()),
              "elapsed_seconds": elapsed, "completion_batches_sec": len(df) / elapsed,
              "mean_response_ms": float(df.response_latency_ms.mean()),
              "p50_response_ms": float(df.response_latency_ms.median()),
              "p95_response_ms": float(df.response_latency_ms.quantile(.95)),
              "p99_response_ms": float(df.response_latency_ms.quantile(.99)),
              "max_response_ms": float(df.response_latency_ms.max())}
    for name in ["scheduling_delay_ms", "compute_ms", "coordination_ms",
                 "detection_ms", "decoding_ms", "output_ms", "input_coordination_ms",
                 "decode_coordination_ms", "output_coordination_ms", "result_delivery_ms",
                 "output_complete_latency_ms"]:
        if name in df:
            result["mean_" + name] = float(df[name].mean())
    for deadline in (5, 150):
        result[f"miss_rate_{deadline}ms_pct"] = float(df[f"miss_{deadline}ms"].mean() * 100)
    result["drain_after_last_release_ms"] = float(
        (df.collector_received_ns.max() - df.arrival_ns.max()) / 1e6)
    return result
