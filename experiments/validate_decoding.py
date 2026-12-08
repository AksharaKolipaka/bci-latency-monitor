
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.decoding import decode_events
from src.pipeline.detection import (
    calibrate_thresholds,
    detect_events,
)


def check_classification(result, expected):
    assert isinstance(result, dict), (
        "Expected the decoder to return a dictionary"
    )

    # Look for the named classification in
    # the returned result.
    assert expected in str(result), (
        f"Expected {expected}, got {result}"
    )


print("=" * 55)
print("STEP 3: ACTIVITY DECODING VALIDATION")
print("=" * 55)

# TEST 1: No active channels.
zero_counts = np.zeros(10, dtype=int)
low = decode_events(zero_counts)

print("\n[1] Zero activity")
print("Input:", zero_counts)
print("Decoded result:", low)

check_classification(low, "LOW_ACTIVITY")
print("Zero activity: PASS")

# TEST 2: All channels active.
full_counts = np.ones(10, dtype=int)
high = decode_events(full_counts)

print("\n[2] Full activity")
print("Input:", full_counts)
print("Decoded result:", high)

check_classification(high, "HIGH_ACTIVITY")
print("Full activity: PASS")

# TEST 3: Multiple events on one channel.
# Two active channels but four total events.
mixed_counts = np.array(
    [0, 3, 0, 0, 1, 0, 0, 0, 0, 0]
)

mixed = decode_events(mixed_counts)

print("\n[3] Mixed activity")
print("Input:", mixed_counts)
print("Active channels: 2 / 10")
print("Total events: 4")
print("Decoded result:", mixed)

check_classification(mixed, "HIGH_ACTIVITY")
print("Mixed activity: PASS")

# TEST 4: Check the exact 10% boundary.
boundary_counts = np.array(
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
)

boundary = decode_events(boundary_counts)

print("\n[4] Exactly 10% active")
print("Input:", boundary_counts)
print("Decoded result:", boundary)
print("Check the source code for >= versus >")

# TEST 5: Use our actual recorded data.
signals = np.load(
    ROOT / "data/processed/neural_data.npy"
)

metadata = json.loads(
    (ROOT / "data/processed/metadata.json")
    .read_text()
)

fs = float(metadata["sampling_rate_hz"])
calibration_samples = int(fs * 5)

thresholds = calibrate_thresholds(
    signals[:, :calibration_samples]
)

batch = signals[
    :,
    calibration_samples:
    calibration_samples + 6
]

counts = detect_events(batch, thresholds)
decoded = decode_events(counts)

print("\n[5] Real neural data")
print("Active channels:", np.count_nonzero(counts))
print("Total channels:", len(counts))
print(
    "Active fraction:",
    np.count_nonzero(counts) / len(counts)
)
print("Decoded result:", decoded)

check_classification(decoded, "LOW_ACTIVITY")
print("Real-data classification: PASS")

print("\n" + "=" * 55)
print("ALL STEP 3 ASSERTIONS PASSED")
print("=" * 55)
