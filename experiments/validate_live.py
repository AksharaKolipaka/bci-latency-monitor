
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "results" / "live"

files = sorted(LIVE.glob("*.jsonl"))
assert files, "No live JSONL files found"

path = max(files, key=lambda p: p.stat().st_mtime)

records = []
with path.open() as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

print("=" * 55)
print("STEP 7: LIVE MONITORING VALIDATION")
print("=" * 55)

print("\n[1] Live log")
print("File:", path.name)
print("Records:", len(records))

assert records, "Live log is empty"

print("\n[2] First recorded batch")
print(json.dumps(records[0], indent=2))

# Validate that each batch is present exactly once.
ids = [int(r["batch_id"]) for r in records]

assert len(ids) == len(set(ids)), (
    "Duplicate batch IDs"
)
assert sorted(ids) == list(range(len(ids))), (
    "Missing or unexpected batch IDs"
)

print("\nBatch ID completeness: PASS")

# Validate the recorded latency values.
latencies = np.array([
    float(r["end_to_end_ms"]) for r in records
])

assert np.isfinite(latencies).all()
assert (latencies >= 0).all()

print("\n[3] Latency statistics")
print("Mean:", round(float(latencies.mean()), 6), "ms")
print("P99:", round(float(
    np.percentile(latencies, 99)
), 6), "ms")
print("Maximum:", round(float(latencies.max()), 6), "ms")

print("Valid latency measurements: PASS")

# Independently calculate deadline misses.
miss_5 = int(np.count_nonzero(latencies > 5))
miss_150 = int(np.count_nonzero(latencies > 150))

print("\n[4] Deadline misses")
print("Calculated 5 ms misses:", miss_5)
print("Calculated 150 ms misses:", miss_150)

for threshold, expected in [
    (5, latencies > 5),
    (150, latencies > 150),
]:
    key = f"miss_{threshold}ms"

    if all(key in r for r in records):
        observed = np.array([
            bool(r[key]) for r in records
        ])
        assert np.array_equal(observed, expected), (
            f"Incorrect {threshold} ms deadline flags"
        )
        print(f"{threshold} ms flags: PASS")
    else:
        print(
            f"{threshold} ms flags not present; "
            "independent count calculated"
        )

# Check timing decomposition when both fields exist.
if all(
    "scheduling_delay_ms" in r
    and "processing_ms" in r
    for r in records
):
    errors = [
        abs(
            float(r["end_to_end_ms"])
            - float(r["scheduling_delay_ms"])
            - float(r["processing_ms"])
        )
        for r in records
    ]

    print("\n[5] Timing decomposition")
    print("Maximum difference:", max(errors), "ms")

    assert max(errors) < 0.01, (
        "End-to-end latency does not match components"
    )
    print("Timing decomposition: PASS")
else:
    print(
        "\n[5] Timing decomposition unavailable "
        "from recorded fields"
    )

print("\n" + "=" * 55)
print("ALL AVAILABLE STEP 7 CHECKS PASSED")
print("=" * 55)
