"""Bounded CSV views from validated evidence records; no persisted view cache."""
import re
import pandas as pd
from src.experiments import ExperimentError


def record_repeat(record):
    match = re.search(r"_rep(\d+)", record.run_id)
    return record.provenance.get("repeat", int(match.group(1)) if match else 1)


def trace_for(record, limit=2000):
    # Path comes ONLY from a validated engine/adaptor record, never a text input.
    raw = pd.read_csv(record.artifacts["metrics"], nrows=limit)
    latency = "response_latency_ms" if record.timing_version == "runtime-study-v1" else "end_to_end_ms"
    if latency not in raw:
        raise ExperimentError("unavailable_trace", "This control has no response-latency trace")
    raw = raw[[c for c in ("batch_id", "repeat", latency) if c in raw]].rename(columns={latency: "latency_ms"})
    if "repeat" not in raw: raw["repeat"] = record_repeat(record)
    return raw
