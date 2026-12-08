
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STRESS = ROOT / "results/stress_tests/20261108_213032_895943"
THROUGHPUT = ROOT / "results/throughput/20261108_211754_738258"
MONITORING = ROOT / "results/monitoring_overhead.csv"

print("FINAL EXPERIMENT AUDIT")
print("=" * 55)

# 1. Check the corrected channel-scaling study.
summary = pd.read_csv(STRESS / "summary.csv")

expected_configs = {
    (architecture, channels, speed, repeat)
    for architecture in ["sequential", "multiprocessing"]
    for channels in [16, 64, 93, 256, 512, 1024]
    for speed in [1.0, 4.0]
    for repeat in [1, 2, 3]
}

observed_configs = set(
    zip(
        summary["architecture"],
        summary["channels"],
        summary["speed"],
        summary["repeat"],
    )
)

assert len(summary) == 72
assert observed_configs == expected_configs
assert not summary.duplicated(
    ["architecture", "channels", "speed", "repeat"]
).any()

total_batches = 0

for _, row in summary.iterrows():
    name = (
        f"{row['architecture']}"
        f"_ch{int(row['channels'])}"
        f"_speed{row['speed']:g}"
        f"_rep{int(row['repeat'])}.csv"
    )

    df = pd.read_csv(STRESS / name)
    total_batches += len(df)

    assert len(df) == 624, (name, len(df))
    assert np.array_equal(
        df["batch_id"].to_numpy(),
        np.arange(len(df))
    )

    latency = df["end_to_end_ms"]
    assert np.isfinite(latency).all()
    assert (latency >= 0).all()

    assert np.isclose(
        latency.mean(),
        row["mean_latency_ms"],
        atol=1e-5
    )

    assert np.isclose(
        latency.quantile(0.99),
        row["p99_latency_ms"],
        atol=1e-5
    )

    for budget in [5, 150]:
        calculated = (latency > budget).mean() * 100
        assert np.isclose(
            calculated,
            row[f"miss_rate_{budget}ms"],
            atol=1e-5
        )

print("PASS: 72 unique stress-test configurations")
print("PASS: Mean/P99/deadline statistics match raw CSVs")
print("Total batch records:", total_batches)

# 2. Check the unpaced throughput study.
throughput = pd.read_csv(
    THROUGHPUT / "throughput.csv"
)

expected_throughput = {
    (architecture, channels, repeat)
    for architecture in ["sequential", "multiprocessing"]
    for channels in [16, 93, 256, 512, 1024, 2048, 4096]
    for repeat in [1, 2, 3]
}

actual_throughput = set(
    zip(
        throughput["architecture"],
        throughput["channels"],
        throughput["repeat"],
    )
)

assert len(throughput) == 42
assert actual_throughput == expected_throughput
assert not throughput.duplicated(
    ["architecture", "channels", "repeat"]
).any()

for _, row in throughput.iterrows():
    assert row["batches"] == 1000
    assert row["elapsed_seconds"] > 0
    assert np.isclose(
        row["throughput_batches_sec"],
        row["batches"] / row["elapsed_seconds"]
    )

print("PASS: 42 unique unpaced throughput runs")

# 3. Check monitoring experiment completeness.
monitoring = pd.read_csv(MONITORING)

expected_monitoring = {
    (mode, repeat)
    for mode in ["baseline", "live"]
    for repeat in [1, 2, 3, 4, 5]
}

assert len(monitoring) == 10
assert set(zip(
    monitoring["mode"], monitoring["repeat"]
)) == expected_monitoring

assert np.isfinite(
    monitoring[
        ["mean_latency_ms", "p99_latency_ms",
         "miss_rate_5ms"]
    ].to_numpy(dtype=float)
).all()

print("PASS: 10 monitoring-overhead runs")

# 4. Check the modeled latency analysis.
latency_file = STRESS / "latency_definitions.csv"
definitions = pd.read_csv(latency_file)

assert len(definitions) == 72
assert np.allclose(
    definitions["mean_window_latency_ms"],
    definitions["mean_software_latency_ms"]
    + definitions["window_duration_ms"]
)

print("PASS: Window-inclusive latency calculations")

# 5. Report important numbers.
print("\nMEAN SOFTWARE LATENCY AT 93 CHANNELS, 1X")
selected = summary[
    (summary["channels"] == 93)
    & (summary["speed"] == 1)
]

print(
    selected.groupby("architecture")[
        ["mean_latency_ms", "p99_latency_ms"]
    ].mean().round(4)
)

print("\nMAXIMUM THROUGHPUT AT 4096 CHANNELS")
selected = throughput[throughput["channels"] == 4096]

print(
    selected.groupby("architecture")[
        "throughput_batches_sec"
    ].mean().round(1)
)

print("\nALL FINAL STUDY CHECKS PASSED")
