"""Recorded input/provenance for the runtime study, outside timed regions."""
import json
from pathlib import Path

import numpy as np

from src.pipeline.detection import calibrate_thresholds
from experiments.stress_test import expand_channels
from experiments.runtime_measurement import sha256

ROOT = Path(__file__).resolve().parents[1]


def prepare_data(channels, count, batch_samples=6, root=ROOT):
    if channels < 1 or count < 1 or batch_samples < 1:
        raise ValueError("Positive channels, batch count, and sample count required")
    data_path = root / "data/processed/neural_data.npy"
    meta_path = data_path.with_name("metadata.json")
    meta = json.loads(meta_path.read_text())
    source = np.load(data_path, mmap_mode="r")
    if (source.ndim != 2 or source.dtype != np.float32 or
            list(source.shape) != [meta["num_channels"], meta["num_samples"]] or
            len(meta["channel_ids"]) != source.shape[0] or meta["synthetic_channels"]):
        raise ValueError("Dataset metadata/array mismatch or synthetic source")
    fs = float(meta["sampling_rate_hz"])
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid sampling rate")
    calibration = int(fs * 5)
    stop = calibration + count * batch_samples
    if stop > source.shape[1]:
        raise ValueError("Not enough post-calibration recorded samples")
    thresholds = calibrate_thresholds(source[:, :calibration])
    data, thresholds, kind = expand_channels(source[:, calibration:stop], thresholds, channels, seed=42)
    if not np.isfinite(data).all() or not np.isfinite(thresholds).all():
        raise ValueError("Nonfinite data")
    # Prebuild contiguous batches identically for both architectures; no slicing in timing.
    batches = [np.ascontiguousarray(data[:, i*batch_samples:(i+1)*batch_samples]) for i in range(count)]
    provenance = {"metadata": meta, "data_sha256": sha256(data_path), "metadata_sha256": sha256(meta_path),
                  "source_channels": source.shape[0], "channels": channels, "channel_type": kind,
                  "synthetic_channels": channels > source.shape[0], "expansion_seed": 42,
                  "expansion_samples": count * batch_samples, "calibration_samples": calibration,
                  "batch_samples": batch_samples, "batch_payload_bytes": batches[0].nbytes,
                  "input_sha256": __import__('hashlib').sha256(b''.join(b.tobytes() for b in batches)).hexdigest(),
                  "thresholds_sha256": __import__('hashlib').sha256(thresholds.tobytes()).hexdigest()}
    return batches, thresholds, provenance
