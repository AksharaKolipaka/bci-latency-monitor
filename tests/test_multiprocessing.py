
import numpy as np

from src.pipeline.sequential import process_batch
from src.pipeline.multiprocessing_pipeline import (
    run_multiprocessing_pipeline,
)


def test_multiprocessing_matches_sequential():
    rng = np.random.default_rng(42)

    # 4 channels, 20 samples: four 5-sample batches
    signals = rng.normal(
        0, 1, (4, 20)
    ).astype(np.float32)

    thresholds = np.ones(4, dtype=np.float32) * 1.5

    expected = []

    for batch_id in range(4):
        start = batch_id * 5
        end = start + 5

        result, _ = process_batch(
            signals[:, start:end],
            batch_id,
            thresholds,
        )

        expected.append(result)

    metrics, outputs = run_multiprocessing_pipeline(
        signals=signals,
        sampling_rate=100,
        batch_samples=5,
        thresholds=thresholds,
        duration_seconds=0.2,
    )

    assert len(metrics) == 4
    assert len(outputs) == 4

    assert outputs.to_dict("records") == expected

    assert (metrics["end_to_end_ms"] >= 0).all()

    assert metrics["batch_id"].tolist() == [0, 1, 2, 3]
