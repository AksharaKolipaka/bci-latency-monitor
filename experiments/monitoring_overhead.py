
from pathlib import Path
import sys
import subprocess
import json
from datetime import datetime

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LIVE = RESULTS / "live"

rows = []

for repeat in range(1, 6):
    # Alternate order to reduce ordering effects.
    modes = (
        ["baseline", "live"]
        if repeat % 2
        else ["live", "baseline"]
    )

    for mode in modes:
        print(f"Repeat {repeat}: {mode}", flush=True)

        if mode == "baseline":
            command = [
                sys.executable,
                "scripts/run_realtime.py",
                "--duration", "5",
                "--batch-ms", "5",
            ]

            subprocess.run(
                command, cwd=ROOT, check=True
            )

            summary = json.loads(
                (RESULTS / "realtime_summary.json")
                .read_text()
            )

            mean_ms = summary["mean_latency_ms"]
            p99_ms = summary["p99_latency_ms"]
            miss_rate = summary["miss_rate_5ms"]

        else:
            before = set(LIVE.glob("*.json"))

            command = [
                sys.executable,
                "scripts/run_live.py",
                "--duration", "5",
                "--batch-ms", "5",
            ]

            subprocess.run(
                command, cwd=ROOT, check=True
            )

            created = set(LIVE.glob("*.json")) - before
            if len(created) != 1:
                raise RuntimeError(
                    "Could not identify new live run"
                )

            info = json.loads(
                next(iter(created)).read_text()
            )

            metrics = pd.read_json(
                LIVE / info["metrics_file"],
                lines=True
            )

            latency = metrics["end_to_end_ms"]

            mean_ms = latency.mean()
            p99_ms = latency.quantile(0.99)
            miss_rate = (latency > 5).mean() * 100

        rows.append({
            "repeat": repeat,
            "mode": mode,
            "mean_latency_ms": mean_ms,
            "p99_latency_ms": p99_ms,
            "miss_rate_5ms": miss_rate,
        })

df = pd.DataFrame(rows)

output = RESULTS / "monitoring_overhead.csv"
df.to_csv(output, index=False)

print("\nMonitoring overhead comparison")
print(
    df.groupby("mode")[
        ["mean_latency_ms",
         "p99_latency_ms",
         "miss_rate_5ms"]
    ].agg(["mean", "std"]).round(4)
)

print("\nSaved:", output)
