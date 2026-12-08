
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path("results/throughput")

runs = sorted(
    p for p in root.iterdir()
    if p.is_dir() and (p / "throughput.csv").exists()
)

if not runs:
    raise RuntimeError("No throughput results found")

run_dir = runs[-1]
df = pd.read_csv(run_dir / "throughput.csv")

fig, ax = plt.subplots(figsize=(9, 5))

for architecture, group in df.groupby("architecture"):
    stats = (
        group.groupby("channels")["throughput_batches_sec"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("channels")
    )

    ax.errorbar(
        stats["channels"],
        stats["mean"],
        yerr=stats["std"].fillna(0),
        marker="o",
        capsize=4,
        label=architecture,
    )

ax.set_title("Maximum Processing Throughput")
ax.set_xlabel("Number of neural channels")
ax.set_ylabel("Completed batches per second")
ax.grid(alpha=0.25)
ax.legend()

plt.tight_layout()
plt.savefig(
    run_dir / "maximum_throughput.png",
    dpi=200
)

print("Saved:", run_dir / "maximum_throughput.png")
plt.show()
