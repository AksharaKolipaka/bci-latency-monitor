
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

data_path = DATA / "neural_data.npy"
metadata_path = DATA / "metadata.json"

print("=" * 55)
print("STEP 1: NEURAL DATA VALIDATION")
print("=" * 55)

# 1. Confirm both files exist.
assert data_path.is_file(), "Neural data file is missing"
assert metadata_path.is_file(), "Metadata file is missing"

print("\n[1] Files found: PASS")

# 2. Load the array and metadata.
signals = np.load(data_path, mmap_mode="r")

with open(metadata_path) as f:
    metadata = json.load(f)

print("\n[2] Array information")
print("Shape:", signals.shape)
print("Data type:", signals.dtype)
print("Dimensions:", signals.ndim)
print("File size (MB):", round(
    data_path.stat().st_size / 1_000_000, 2
))

assert signals.ndim == 2, "Expected a 2D array"
assert signals.shape == (93, 75000), (
    f"Unexpected shape: {signals.shape}"
)
assert np.issubdtype(signals.dtype, np.number), (
    "Array must contain numeric values"
)

print("Array structure: PASS")

# 3. Check sampling frequency.
fs = float(metadata["sampling_rate_hz"])
duration = signals.shape[1] / fs

print("\n[3] Sampling information")
print("Sampling frequency:", fs, "Hz")
print("Number of samples:", signals.shape[1])
print("Duration:", round(duration, 6), "seconds")
print("Time between samples:", round(1000 / fs, 6), "ms")

assert 1200 < fs < 1300, (
    "Unexpected sampling frequency"
)
assert abs(duration - 60) < 0.01, (
    "Recording is not approximately 60 seconds"
)

print("Sampling consistency: PASS")

# 4. Check numeric values.
# The full array is small enough to inspect.
values = np.asarray(signals)

assert np.isfinite(values).all(), (
    "Data contains NaN or infinite values"
)

print("\n[4] Signal values")
print("Minimum:", float(values.min()))
print("Maximum:", float(values.max()))
print("Mean:", float(values.mean()))
print("Standard deviation:", float(values.std()))
print("Finite numeric values: PASS")

# 5. Verify channels are not constant.
channel_std = values.std(axis=1)

assert np.all(channel_std > 0), (
    "At least one channel is constant"
)

print("\n[5] Channel activity")
print("Channels checked:", len(channel_std))
print("Minimum channel std:", float(channel_std.min()))
print("Maximum channel std:", float(channel_std.max()))
print("Nonconstant channels: PASS")

# 6. Display stored metadata for inspection.
print("\n[6] Metadata")
print(json.dumps(metadata, indent=2, default=str))

# 7. Confirm 6-sample batch timing.
batch_samples = 6
batch_ms = batch_samples / fs * 1000

print("\n[7] Batch timing")
print("Samples per batch:", batch_samples)
print("Batch period:", round(batch_ms, 6), "ms")
print("Available complete batches:",
      signals.shape[1] // batch_samples)

assert 4.7 < batch_ms < 4.9, (
    "Unexpected batch period"
)

print("Batch timing: PASS")

print("\n" + "=" * 55)
print("ALL STEP 1 NUMERIC CHECKS PASSED")
print("=" * 55)
