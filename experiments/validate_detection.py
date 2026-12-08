
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.detection import (
    calibrate_thresholds,
    detect_events,
)

print("=" * 55)
print("STEP 2: EVENT DETECTION VALIDATION")
print("=" * 55)

# Three channels with known threshold crossings.
batch = np.array([
    [0, 2, 3, 0, -2, -3, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 0, 2, 0, 0, 0, 0],
], dtype=np.float32)

thresholds = np.array(
    [1, 1, 1], dtype=np.float32
)

expected = np.array([2, 0, 2])

actual = np.asarray(
    detect_events(batch, thresholds)
)

print("\nKnown-signal test")
print("Expected event counts:", expected)
print("Actual event counts:  ", actual)

assert np.array_equal(actual, expected), (
    "Detector disagrees with known event counts"
)

print("Known-signal test: PASS")

# Load real neural signals.
signals = np.load(
    ROOT / "data/processed/neural_data.npy"
)

import json
metadata = json.loads(
    (ROOT / "data/processed/metadata.json")
    .read_text()
)

fs = float(metadata["sampling_rate_hz"])
calibration_samples = int(fs * 5)

# Calibrate using the first five seconds.
real_thresholds = np.asarray(
    calibrate_thresholds(
        signals[:, :calibration_samples]
    )
)

print("\nReal-data threshold calibration")
print("Threshold array shape:", real_thresholds.shape)
print("Minimum threshold:", real_thresholds.min())
print("Maximum threshold:", real_thresholds.max())
print("Mean threshold:", real_thresholds.mean())

assert real_thresholds.shape == (93,)
assert np.isfinite(real_thresholds).all()
assert (real_thresholds > 0).all()

print("Threshold calibration: PASS")

# Use the first batch after the calibration segment.
batch_size = 6
real_batch = signals[
    :,
    calibration_samples:
    calibration_samples + batch_size
]

counts = np.asarray(
    detect_events(real_batch, real_thresholds)
)

print("\nReal-data event detection")
print("Input batch shape:", real_batch.shape)
print("Output event-count shape:", counts.shape)
print("First 15 channel counts:", counts[:15])
print("Total detected events:", int(counts.sum()))
print("Active channels:", int(np.count_nonzero(counts)))

assert counts.shape == (93,)
assert np.isfinite(counts).all()
assert (counts >= 0).all()
assert (counts <= batch_size).all()

print("Real-data structure test: PASS")

print("\n" + "=" * 55)
print("ALL STEP 2 CHECKS PASSED")
print("=" * 55)
