
from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

signals = np.load(DATA_DIR / "neural_data.npy")

with open(DATA_DIR / "metadata.json") as f:
    metadata = json.load(f)

fs = metadata["sampling_rate_hz"]

print("Loaded shape:", signals.shape)
print("Sampling rate:", fs)

# Plot the first second of six channels
duration = 1.0
n_samples = min(
    int(fs * duration),
    signals.shape[1]
)

num_channels = min(6, signals.shape[0])

time = np.arange(n_samples) / fs

fig, axes = plt.subplots(
    num_channels, 1,
    figsize=(12, 9),
    sharex=True
)

axes = np.atleast_1d(axes)

for i, ax in enumerate(axes):
    signal_uv = signals[i, :n_samples] * 1e6

    ax.plot(time, signal_uv, linewidth=0.8)
    ax.set_ylabel(f"Ch {i+1}\nµV")
    ax.grid(alpha=0.2)

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "Allen Brain Observatory - Neural LFP Signals"
)

plt.tight_layout()

output = ROOT / "results" / "figures"
output.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output / "raw_neural_signals.png",
    dpi=200
)

plt.close()
print("Neural signal visualization saved successfully!")
