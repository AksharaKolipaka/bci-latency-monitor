
import numpy as np

from src.pipeline.sequential import process_batch


def test_sequential_pipeline():
    # Four channels, six samples each
    batch = np.array([
        [0, 0, 5, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 4, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ], dtype=np.float32)

    thresholds = np.ones(4, dtype=np.float32) * 3

    result, metrics = process_batch(
        batch=batch,
        batch_id=0,
        thresholds=thresholds,
    )

    assert result["batch_id"] == 0
    assert result["total_events"] == 2
    assert result["active_channels"] == 2
    assert result["classification"] == "HIGH_ACTIVITY"
    assert result["command"] == "SIMULATED_TRIGGER"

    assert metrics["processing_ms"] >= 0
    assert metrics["detection_ms"] >= 0
    assert metrics["decoding_ms"] >= 0
    assert metrics["output_ms"] >= 0
