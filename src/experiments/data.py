"""Input adaptation only; numerical algorithms remain in the original modules."""
import hashlib
from pathlib import Path

import numpy as np

from experiments.stress_test import expand_channels
from src.pipeline.detection import calibrate_thresholds
from .errors import ExperimentError


def array_digest(arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(array.tobytes(order="C"))
    return h.hexdigest()


def prepare_input(validated, data_dir):
    c, e = validated.config, validated.effective
    source = np.load(Path(data_dir)/"neural_data.npy", mmap_mode="r", allow_pickle=False)
    calibration = e["calibration_samples"]
    count, size = e["batches"], e["batch_samples"]
    baseline = source[:, :calibration]
    segment = source[:, calibration:calibration+count*size]
    if not np.isfinite(baseline).all() or not np.isfinite(segment).all():
        raise ExperimentError("invalid_dataset", "Nonfinite calibration or experiment samples")
    thresholds = calibrate_thresholds(baseline)
    expanded, thresholds, kind = expand_channels(segment, thresholds, c.channels, seed=c.seed)
    batches = [np.ascontiguousarray(expanded[:, i*size:(i+1)*size]) for i in range(count)]
    provenance = {**validated.dataset, "channel_type": kind, "synthetic_channels": c.synthetic_channels,
                  "channels": c.channels, "seed": c.seed, "calibration_samples": calibration,
                  "expansion_samples": count*size, "batch_payload_bytes": batches[0].nbytes,
                  "input_sha256": array_digest(batches), "thresholds_sha256": array_digest([thresholds]),
                  "extension": "seeded circular shifts of recorded channels" if c.synthetic_channels else None}
    return batches, thresholds, provenance
