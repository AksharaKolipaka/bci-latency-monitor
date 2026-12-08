
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.output import generate_output


print("=" * 55)
print("STEP 4: SIMULATED OUTPUT VALIDATION")
print("=" * 55)


def check_output(decoded, batch_id):
    result = generate_output(decoded, batch_id)

    print("\nInput label:", decoded["label"])
    print("Input batch ID:", batch_id)
    print("Generated output:", result)

    assert isinstance(result, dict), (
        "Output should be a dictionary"
    )

    assert result.get("batch_id") == batch_id, (
        "Batch ID was not preserved"
    )

    return result


# Test 1: High activity should generate a trigger.
high = {
    "label": "HIGH_ACTIVITY",
    "active_channels": 5,
    "fraction_active": 0.5,
    "total_events": 8,
}

high_result = check_output(high, batch_id=42)

assert "SIMULATED_TRIGGER" in str(high_result), (
    "High activity did not generate a simulated trigger"
)

print("High-activity output: PASS")


# Test 2: Low activity should not trigger.
low = {
    "label": "LOW_ACTIVITY",
    "active_channels": 0,
    "fraction_active": 0.0,
    "total_events": 0,
}

low_result = check_output(low, batch_id=43)

assert "NO_TRIGGER" in str(low_result), (
    "Low activity did not generate NO_TRIGGER"
)

print("Low-activity output: PASS")


# Test 3: Different batch IDs should be preserved.
for batch_id in [0, 1, 10, 999]:
    result = generate_output(low, batch_id)

    assert result.get("batch_id") == batch_id, (
        f"Incorrect batch ID for {batch_id}"
    )

print("\nBatch ID preservation: PASS")


# Test 4: Determinism.
first = generate_output(high, 100)
second = generate_output(high, 100)

assert first == second, (
    "Identical inputs produced different outputs"
)

print("Deterministic output: PASS")


print("\n" + "=" * 55)
print("ALL STEP 4 CHECKS PASSED")
print("=" * 55)
