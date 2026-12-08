
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.replay import replay_batches

print("=" * 55)
print("STEP 6: REAL-TIME REPLAY VALIDATION")
print("=" * 55)

# Use a small, artificial recording so that we
# know exactly which samples should be released.
#
# 2 channels, 50 samples, 1000 samples/second
#
# 5 samples per batch = 5 ms batch interval.
signals = np.arange(
    100, dtype=np.float32
).reshape(2, 50)

fs = 1000.0
batch_samples = 5
duration = 0.05

print("\n[1] Test recording")
print("Shape:", signals.shape)
print("Sampling rate:", fs)
print("Batch size:", batch_samples)
print("Expected interval: 5.0 ms")

wall_start = time.perf_counter()

batches = list(replay_batches(
    signals,
    sampling_rate=fs,
    batch_samples=batch_samples,
    max_seconds=duration,
))

wall_elapsed = time.perf_counter() - wall_start

print("\n[2] Batch completeness")
print("Number of batches:", len(batches))

assert len(batches) == 10, (
    f"Expected 10 batches, got {len(batches)}"
)

for i, item in enumerate(batches):
    assert item["batch_id"] == i, (
        "Batch IDs are not sequential"
    )

    expected = signals[
        :, i * batch_samples:(i + 1) * batch_samples
    ]

    np.testing.assert_array_equal(
        item["data"], expected
    )

print("Batch IDs and sample contents: PASS")

# Scheduled release times should be evenly spaced.
scheduled = np.array([
    item["scheduled_ns"] for item in batches
], dtype=np.int64)

intervals_ms = np.diff(scheduled) / 1e6

print("\n[3] Scheduled release intervals")
print("First five intervals:", intervals_ms[:5])
print("Mean scheduled interval:", intervals_ms.mean())

np.testing.assert_allclose(
    intervals_ms,
    5.0,
    rtol=0,
    atol=0.001,
)

print("Scheduled intervals: PASS")

# Actual arrivals may be late because OS scheduling
# is not perfectly precise.
delays_ms = np.array([
    (
        item["arrival_ns"] - item["scheduled_ns"]
    ) / 1e6
    for item in batches
])

print("\n[4] Actual scheduling delays")
print("Mean:", delays_ms.mean(), "ms")
print("Maximum:", delays_ms.max(), "ms")

assert np.isfinite(delays_ms).all()
assert np.all(delays_ms >= -0.01), (
    "A batch arrived unexpectedly early"
)

print("Scheduling timestamps: PASS")

print("\n[5] Wall-clock replay duration")
print("Measured:", round(wall_elapsed, 4), "seconds")
print("Expected schedule span: 0.045 seconds")

# The last of 10 batches is scheduled at 45 ms,
# not at 50 ms. There is no extra final sleep.
assert wall_elapsed >= 0.04, (
    "Replay completed unexpectedly quickly"
)

print("Wall-clock sanity check: PASS")

print("\n" + "=" * 55)
print("ALL STEP 6 CHECKS PASSED")
print("=" * 55)
