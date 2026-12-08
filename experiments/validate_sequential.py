
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.detection import (
    calibrate_thresholds,
    detect_events,
)
from src.pipeline.decoding import decode_events
from src.pipeline.output import generate_output
from src.pipeline.sequential import process_batch


print("=" * 55)
print("STEP 5: SEQUENTIAL PIPELINE VALIDATION")
print("=" * 55)


# TEST 1: Compare complete pipeline output with
# the independently executed individual stages.
batch = np.array([
    [0, 2, 3, 0, -2, -3],
    [0, 0, 0, 0, 0, 0],
    [0, 2, 0, 2, 0, 0],
], dtype=np.float32)

thresholds = np.array(
    [1, 1, 1], dtype=np.float32
)

batch_id = 42

counts = detect_events(batch, thresholds)
decoded = decode_events(counts)
expected_output = generate_output(decoded, batch_id)

actual_output, timings = process_batch(
    batch,
    batch_id,
    thresholds,
)

print("\n[1] Controlled pipeline test")
print("Event counts:", counts)
print("Decoded result:", decoded)
print("Expected output:", expected_output)
print("Actual output:", actual_output)
print("Stage timings:", timings)

assert actual_output == expected_output, (
    "Sequential pipeline output differs from"
    " individually executed stages"
)

print("End-to-end functional correctness: PASS")


# TEST 2: Check timing measurements.
required_timings = [
    "detection_ms",
    "decoding_ms",
    "output_ms",
]

for key in required_timings:
    assert key in timings, (
        f"Missing timing field: {key}"
    )

    assert np.isfinite(timings[key]), (
        f"Invalid timing value: {key}"
    )

    assert timings[key] >= 0, (
        f"Negative timing: {key}"
    )

print("\n[2] Timing validation")
for key in required_timings:
    print(f"{key}: {timings[key]:.6f} ms")

stage_total = sum(
    timings[key] for key in required_timings
)

print("Sum of measured stage times:",
      round(stage_total, 6), "ms")

print("Timing structure: PASS")


# TEST 3: Process a real neural batch.
signals = np.load(
    ROOT / "data/processed/neural_data.npy"
)

metadata = json.loads(
    (ROOT / "data/processed/metadata.json")
    .read_text()
)

fs = float(metadata["sampling_rate_hz"])
calibration_samples = int(fs * 5)

real_thresholds = calibrate_thresholds(
    signals[:, :calibration_samples]
)

real_batch = signals[
    :,
    calibration_samples:
    calibration_samples + 6
]

real_output, real_timings = process_batch(
    real_batch, 0, real_thresholds
)

print("\n[3] Real neural-data test")
print("Input shape:", real_batch.shape)
print("Output:", real_output)
print("Timings:", real_timings)

assert real_output["batch_id"] == 0
assert real_output["command"] in [
    "SIMULATED_TRIGGER",
    "NO_TRIGGER",
]

print("Real-data pipeline: PASS")

print("\n" + "=" * 55)
print("ALL STEP 5 CHECKS PASSED")
print("=" * 55)
