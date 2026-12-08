
from pathlib import Path
import json

import numpy as np
from allensdk.brain_observatory.ecephys.ecephys_project_cache import (
    EcephysProjectCache,
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SESSION_ID = 715093703
DURATION_SECONDS = 60

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # --------------------------------------------------
    # 1. Connect to the Allen Brain Observatory
    # --------------------------------------------------

    print("Connecting to Allen Brain Observatory...")

    cache = EcephysProjectCache.from_warehouse(
        manifest=str(RAW_DIR / "manifest.json")
    )

    # --------------------------------------------------
    # 2. Load the recording session
    # --------------------------------------------------

    print(f"Loading session {SESSION_ID}...")

    session = cache.get_session_data(SESSION_ID)

    # --------------------------------------------------
    # 3. Select a probe containing LFP data
    # --------------------------------------------------

    probes = session.probes

    valid_probes = probes[
        probes["has_lfp_data"].fillna(False)
    ]

    if valid_probes.empty:
        raise RuntimeError(
            "No probes with LFP data in this session."
        )

    probe_id = int(valid_probes.index[0])

    print(f"Selected probe: {probe_id}")

    # --------------------------------------------------
    # 4. Load continuous LFP signals
    # --------------------------------------------------

    print("Loading LFP recording...")

    lfp = session.get_lfp(probe_id)

    # LFP dimensions: (time, channel)
    print("Original LFP shape:", lfp.shape)

    # --------------------------------------------------
    # 5. Select the first 60 seconds
    # --------------------------------------------------

    start_time = float(lfp.time.values[0])
    end_time = start_time + DURATION_SECONDS

    segment = lfp.sel(
        time=slice(start_time, end_time)
    )

    # Convert from (time, channels)
    # to (channels, time)
    signals = np.asarray(
        segment.values.T,
        dtype=np.float32
    )

    timestamps = np.asarray(
        segment.time.values,
        dtype=np.float64
    )

    channel_ids = [
        int(c) for c in segment.channel.values
    ]

    if len(timestamps) < 2:
        raise RuntimeError("Insufficient samples.")

    # Infer actual sampling frequency
    dt = np.median(np.diff(timestamps))
    sampling_rate = float(1.0 / dt)

    # Validate the signal
    if not np.isfinite(signals).all():
        raise ValueError("Signal contains NaN or Inf.")

    # --------------------------------------------------
    # 6. Save processed data
    # --------------------------------------------------

    np.save(
        PROCESSED_DIR / "neural_data.npy",
        signals
    )

    metadata = {
        "dataset": "Allen Visual Coding Neuropixels",
        "session_id": SESSION_ID,
        "probe_id": probe_id,
        "signal_type": "LFP",
        "sampling_rate_hz": sampling_rate,
        "num_channels": int(signals.shape[0]),
        "num_samples": int(signals.shape[1]),
        "duration_seconds": float(
            timestamps[-1] - timestamps[0]
        ),
        "channel_ids": channel_ids,
        "synthetic_channels": False,
        "units": "volts"
    }

    with open(
        PROCESSED_DIR / "metadata.json", "w"
    ) as f:
        json.dump(metadata, f, indent=4)

    # --------------------------------------------------
    # 7. Print summary
    # --------------------------------------------------

    print("\nDataset prepared successfully!")
    print("------------------------------")
    print("Channels:", signals.shape[0])
    print("Samples:", signals.shape[1])
    print("Sampling rate:", sampling_rate, "Hz")
    print("Signal shape:", signals.shape)
    print("Saved to:", PROCESSED_DIR)


if __name__ == "__main__":
    main()
