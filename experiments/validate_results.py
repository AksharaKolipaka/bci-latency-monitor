
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(
    "results/stress_tests/20261108_213032_895943"
)

files = sorted(ROOT.glob("*_rep*.csv"))

if not files:
    raise RuntimeError("No benchmark files found")

failures = []
total_batches = 0

for path in files:
    df = pd.read_csv(path)
    issues = []

    required = [
        "batch_id",
        "end_to_end_ms",
        "scheduling_delay_ms",
        "detection_ms",
        "decoding_ms",
        "output_ms",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        failures.append((path.name, f"Missing: {missing}"))
        continue

    total_batches += len(df)

    if df.empty:
        issues.append("Empty result")

    if df["batch_id"].duplicated().any():
        issues.append("Duplicate batch IDs")

    expected_ids = np.arange(len(df))

    if not np.array_equal(
        np.sort(df["batch_id"].to_numpy()),
        expected_ids
    ):
        issues.append("Missing or unexpected batch IDs")

    timing_cols = [
        "end_to_end_ms",
        "scheduling_delay_ms",
        "detection_ms",
        "decoding_ms",
        "output_ms",
    ]

    for col in timing_cols:
        values = df[col].to_numpy()

        if not np.isfinite(values).all():
            issues.append(f"Nonfinite values in {col}")

        if (values < 0).any():
            issues.append(f"Negative timings in {col}")

    for budget in [5, 150]:
        flag = f"miss_{budget}ms"

        if flag in df.columns:
            expected = (
                df["end_to_end_ms"] > budget
            ).to_numpy()

            actual = df[flag].astype(bool).to_numpy()

            if not np.array_equal(actual, expected):
                issues.append(
                    f"Incorrect {budget} ms miss flags"
                )

    queue_cols = [
        "input_queue_wait_ms",
        "decode_queue_wait_ms",
        "output_queue_wait_ms",
    ]

    if all(c in df.columns for c in queue_cols):
        parts = df[
            ["scheduling_delay_ms",
             "detection_ms",
             "decoding_ms",
             "output_ms"] + queue_cols
        ].sum(axis=1)

        difference = np.abs(
            df["end_to_end_ms"] - parts
        )

        if (difference > 0.01).any():
            issues.append(
                "Latency does not match stage/queue sum"
            )

    if issues:
        failures.append((path.name, "; ".join(issues)))

print("BENCHMARK VALIDATION")
print("------------------------------")
print("Files checked:", len(files))
print("Total batch records:", total_batches)
print("Files with issues:", len(failures))

for filename, issue in failures:
    print("FAIL:", filename, issue)

if failures:
    raise SystemExit(1)

print("All available integrity checks passed.")
