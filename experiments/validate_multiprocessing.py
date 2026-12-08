
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.detection import calibrate_thresholds
from src.pipeline.sequential import process_batch


print("=" * 55)
print("STEP 8: MULTIPROCESSING VALIDATION")
print("=" * 55)

# Find the latest saved multiprocessing experiment.
result_dir = ROOT / "results" / "multiprocessing"

files = list(result_dir.glob("*_metrics.csv"))
assert files, "No multiprocessing metrics found"

metrics_path = max(
    files, key=lambda p: p.stat().st_mtime
)

outputs_path = metrics_path.with_name(
    metrics_path.name.replace(
        "_metrics.csv", "_outputs.csv"
    )
)

assert outputs_path.exists(), (
    "Matching output CSV not found"
)

metrics = pd.read_csv(metrics_path)
outputs = pd.read_csv(outputs_path)

print("\n[1] Saved experiment")
print("Metrics:", metrics_path.name)
print("Outputs:", outputs_path.name)
print("Metric records:", len(metrics))
print("Output records:", len(outputs))

assert len(metrics) == len(outputs)
assert len(metrics) > 0

# Check batch IDs and duplicates.
expected_ids = np.arange(len(metrics))

for name, df in [
    ("metrics", metrics),
    ("outputs", outputs),
]:
    assert "batch_id" in df.columns

    ids = df["batch_id"].to_numpy()

    assert np.array_equal(
        np.sort(ids), expected_ids
    ), f"{name} contains missing or duplicate IDs"

print("Batch completeness: PASS")


# Validate timestamp decomposition.
parts = [
    "scheduling_delay_ms",
    "input_queue_wait_ms",
    "detection_ms",
    "decode_queue_wait_ms",
    "decoding_ms",
    "output_queue_wait_ms",
    "output_ms",
]

for col in parts + ["end_to_end_ms"]:
    assert col in metrics.columns
    assert np.isfinite(metrics[col]).all()
    assert (metrics[col] >= 0).all()

error = np.abs(
    metrics[parts].sum(axis=1)
    - metrics["end_to_end_ms"]
)

print("\n[2] Timing decomposition")
print("Maximum difference:", error.max(), "ms")

assert error.max() < 0.01
print("Timing decomposition: PASS")


# Recalculate deadline misses independently.
print("\n[3] Deadline validation")

for deadline in [5, 150]:
    expected_misses = (
        metrics["end_to_end_ms"] > deadline
    )

    observed = metrics[
        f"miss_{deadline}ms"
    ].astype(bool)

    assert np.array_equal(
        expected_misses, observed
    )

    print(
        f"{deadline} ms deadline misses:",
        int(expected_misses.sum())
    )

print("Deadline flags: PASS")


# Independently reconstruct sequential outputs.
signals = np.load(
    ROOT / "data" / "processed" / "neural_data.npy"
)

metadata = json.loads(
    (
        ROOT / "data" / "processed" / "metadata.json"
    ).read_text()
)

fs = float(metadata["sampling_rate_hz"])

calibration_samples = int(fs * 5)

thresholds = calibrate_thresholds(
    signals[:, :calibration_samples]
)

# The most recent experiment uses 93 recorded channels
# and six samples per batch.
batch_samples = int(metrics["samples"].iloc[0])
channels = int(metrics["channels"].iloc[0])

assert channels <= signals.shape[0]
assert (metrics["channels"] == channels).all()
assert (metrics["samples"] == batch_samples).all()

processing_data = signals[
    :channels, calibration_samples:
]

assert len(metrics) * batch_samples <= (
    processing_data.shape[1]
)

output_lookup = outputs.set_index("batch_id")

print("\n[4] Sequential vs multiprocessing outputs")

mismatches = []

for batch_id in range(len(metrics)):
    start = batch_id * batch_samples
    end = start + batch_samples

    batch = processing_data[:, start:end]

    expected, _ = process_batch(
        batch,
        batch_id,
        thresholds[:channels]
    )

    actual = output_lookup.loc[batch_id]

    for field in [
        "command",
        "classification",
        "active_channels",
        "total_events",
    ]:
        if actual[field] != expected[field]:
            mismatches.append(
                (
                    batch_id,
                    field,
                    expected[field],
                    actual[field],
                )
            )

print("Batches compared:", len(metrics))
print("Output field mismatches:", len(mismatches))

if mismatches:
    print("First mismatches:", mismatches[:10])
    raise AssertionError(
        "Multiprocessing outputs differ from sequential"
    )

print("Full-run output equivalence: PASS")


# Report useful measurements.
print("\n[5] Latency summary")

print(
    "Mean latency:",
    round(metrics["end_to_end_ms"].mean(), 4),
    "ms"
)

print(
    "P99 latency:",
    round(
        metrics["end_to_end_ms"].quantile(0.99),
        4
    ),
    "ms"
)

queue_columns = [
    "input_queue_wait_ms",
    "decode_queue_wait_ms",
    "output_queue_wait_ms",
]

print(
    "Mean total queue/transfer wait:",
    round(
        metrics[queue_columns].sum(axis=1).mean(),
        4
    ),
    "ms"
)

print("\n" + "=" * 55)
print("ALL STEP 8 CHECKS PASSED")
print("=" * 55)
