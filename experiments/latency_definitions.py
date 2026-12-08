
from pathlib import Path
import pandas as pd

ROOT = Path(
    "results/stress_tests/20261108_213032_895943"
)

summary = pd.read_csv(ROOT / "summary.csv")

rows = []

for _, experiment in summary.iterrows():
    filename = (
        f"{experiment['architecture']}"
        f"_ch{int(experiment['channels'])}"
        f"_speed{experiment['speed']:g}"
        f"_rep{int(experiment['repeat'])}.csv"
    )

    df = pd.read_csv(ROOT / filename)

    # Physical duration of the original sample window.
    # This does not change with accelerated replay.
    sample_window_ms = (
        1000
        * experiment["batch_samples"]
        / 1249.997948247518
    )

    software_latency = df["end_to_end_ms"]

    # An illustrative acquisition-window-inclusive metric.
    window_latency = software_latency + sample_window_ms

    rows.append({
        "architecture": experiment["architecture"],
        "channels": int(experiment["channels"]),
        "speed": experiment["speed"],
        "repeat": int(experiment["repeat"]),
        "window_duration_ms": sample_window_ms,
        "mean_software_latency_ms": software_latency.mean(),
        "mean_window_latency_ms": window_latency.mean(),
        "software_miss_rate_5ms": (
            software_latency > 5
        ).mean() * 100,
        "window_miss_rate_5ms": (
            window_latency > 5
        ).mean() * 100,
        "window_miss_rate_150ms": (
            window_latency > 150
        ).mean() * 100,
    })

result = pd.DataFrame(rows)

output = ROOT / "latency_definitions.csv"
result.to_csv(output, index=False)

print("\nLATENCY DEFINITION COMPARISON")
print("--------------------------------")

cols = [
    "mean_software_latency_ms",
    "mean_window_latency_ms",
    "software_miss_rate_5ms",
    "window_miss_rate_5ms",
]

print(
    result.groupby(["architecture", "speed"])[cols]
    .mean()
    .round(4)
    .to_string()
)

print("\nSaved:", output)
