import json
from pathlib import Path

import numpy as np
import pytest

from experiments.runtime_controls import Pipeline, operation
from experiments.runtime_data import prepare_data
from experiments.runtime_measurement import (TIMESTAMPS, derive_records, summarize,
                                             validate_ids, write_json)
from src.pipeline.sequential import process_batch


@pytest.fixture(scope="module")
def paired():
    rng = np.random.default_rng(11)
    batches = [rng.normal(size=(4, 6)).astype(np.float32) for _ in range(8)]
    thresholds = np.ones(4, dtype=np.float32)
    results = {}
    for arch in ("sequential", "multiprocessing"):
        with Pipeline(arch, thresholds, timeout=20) as p:
            warm, _, _ = p.run(batches[:2])
            df, outputs, summary = p.run(batches)
            results[arch] = (df, outputs, summary, p.startup, warm)
    return batches, thresholds, results


def test_common_collector_boundary_and_equivalence(paired):
    batches, thresholds, results = paired
    expected = [process_batch(b, i, thresholds)[0] for i, b in enumerate(batches)]
    for df, outputs, summary, startup, warm in results.values():
        assert outputs == expected
        assert (df.collector_received_ns >= df.output_end_ns).all()
        np.testing.assert_allclose(df.response_latency_ms,
            (df.collector_received_ns-df.scheduled_ns)/1e6, atol=1e-10)
        assert summary["batches"] == len(batches)


def test_decomposition(paired):
    for df, *_ in paired[2].values():
        np.testing.assert_allclose(df.response_latency_ms,
            df.scheduling_delay_ms+df.compute_ms+df.coordination_ms, atol=1e-9)
        assert (np.diff(df[TIMESTAMPS].to_numpy(), axis=1) >= 0).all()


def test_startup_and_warmup_are_excluded(paired):
    for df, _, summary, startup, warm in paired[2].values():
        assert startup["startup_started_ns"] <= startup["ready_ns"]
        assert startup["ready_ns"] < warm.scheduled_ns.min()
        assert warm.collector_received_ns.max() < summary["start_ns"]
        assert df.scheduled_ns.min() == summary["start_ns"]


@pytest.mark.parametrize("ids,count", [([0, 0], 2), ([0], 2), ([1, 2], 2), ([0, 1, 2], 2)])
def test_missing_duplicate_batches_rejected(ids, count):
    with pytest.raises(ValueError, match="batch identifiers"):
        validate_ids(ids, count)


def test_deadline_equality_and_throughput():
    rows = [{"batch_id": i, "scheduled_ns": 100, "arrival_ns": 100,
             "collector_received_ns": 100+ns} for i, ns in enumerate([5_000_000, 150_000_000, 150_000_001])]
    df = derive_records(rows, 3, detailed=False)
    assert df.miss_5ms.tolist() == [False, True, True]
    assert df.miss_150ms.tolist() == [False, False, True]
    s = summarize(df, 100)
    assert s["elapsed_seconds"] == pytest.approx(.150000001)
    assert s["completion_batches_sec"] == pytest.approx(3/.150000001)
    assert s["miss_rate_5ms_pct"] == pytest.approx(200/3)


def test_clock_order_rejected():
    with pytest.raises(ValueError, match="timing boundaries"):
        derive_records([{"batch_id": 0, "scheduled_ns": 10, "arrival_ns": 9,
                         "collector_received_ns": 20}], 1, False)


@pytest.mark.parametrize("workload", ["passthrough", "payload"])
def test_controls_and_payload_variation(workload):
    for channels in (2, 17):
        batch = np.arange(channels*6, dtype=np.float32).reshape(channels, 6)
        thresholds = np.ones(channels, dtype=np.float32)
        answers = []
        for arch in ("sequential", "multiprocessing"):
            with Pipeline(arch, thresholds, timeout=20) as p:
                df, outputs, _ = p.run([batch]*3, workload)
            answers.append(outputs)
        assert answers[0] == answers[1]
        if workload == "payload":
            assert answers[0][0]["payload_bytes"] == channels*6*4
        else:
            assert answers[0][0]["command"] == "NO_TRIGGER"
    if workload == "payload":
        assert operation(0, batch, 0, thresholds, workload, 1) is batch
        assert operation(1, batch, 0, thresholds, workload, 1) is batch


def test_boundary_only_preserves_outputs_and_serializes(tmp_path):
    b = np.ones((2, 6), dtype=np.float32)
    with Pipeline("multiprocessing", np.ones(2, dtype=np.float32)) as p:
        _, full, _ = p.run([b]*4)
        df, reduced, summary = p.run([b]*4, detailed=False)
    assert reduced == full
    df.to_csv(tmp_path / "metrics.csv", index=False)
    write_json(tmp_path / "outputs.json", reduced)
    write_json(tmp_path / "summary.json", summary)
    assert json.loads((tmp_path / "outputs.json").read_text()) == reduced
    assert "compute_ms" not in df
    with pytest.raises(ValueError):
        write_json(tmp_path / "bad.json", {"v": float('nan')})


def test_work_scaling_preserves_original():
    batch = np.array([[0, 5, 0, 5, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=np.float32)
    thresholds = np.ones(2, dtype=np.float32)
    expected = process_batch(batch, 0, thresholds)[0]
    with Pipeline("sequential", thresholds) as p:
        _, outputs, _ = p.run([batch], work_factor=7)
    assert outputs == [expected]


def test_dataset_provenance_and_synthetic_label(tmp_path):
    root = tmp_path / "data/processed"
    root.mkdir(parents=True)
    a = np.random.default_rng(2).normal(size=(2, 1000)).astype(np.float32)
    np.save(root / "neural_data.npy", a)
    meta = {"sampling_rate_hz": 100., "num_channels": 2, "num_samples": 1000,
            "channel_ids": [10, 20], "synthetic_channels": False, "dataset": "test fixture"}
    write_json(root / "metadata.json", meta)
    for channels, kind in ((2, "real"), (3, "synthetic_extended")):
        batches, thresholds, p = prepare_data(channels, 10, root=tmp_path)
        assert p["channel_type"] == kind
        assert p["synthetic_channels"] == (channels == 3)
        assert p["metadata"] == meta
        assert len(p["data_sha256"]) == 64
        assert batches[0].nbytes == channels*6*4
        np.testing.assert_array_equal(batches[0][:2], a[:, 500:506])
    with pytest.raises(ValueError, match="Not enough"):
        prepare_data(2, 1000, root=tmp_path)
    meta["num_channels"] = 5
    write_json(root / "metadata.json", meta)
    with pytest.raises(ValueError, match="metadata/array"):
        prepare_data(2, 10, root=tmp_path)


def test_invalid_configurations():
    with pytest.raises(ValueError):
        Pipeline("unknown", np.ones(2))
    with Pipeline("sequential", np.ones(2)) as p:
        with pytest.raises(ValueError):
            p.run([])


def test_worker_failure_is_bounded_and_cleaned_up():
    # Incompatible thresholds fail inside detection rather than hanging producer.
    with Pipeline("multiprocessing", np.ones(3), queue_size=1, timeout=10) as p:
        with pytest.raises((RuntimeError, TimeoutError)):
            p.run([np.ones((2, 6), dtype=np.float32)]*64)
        workers = p.workers[:]
    assert all(not w.is_alive() for w in workers)


def test_scaling_analysis_does_not_mix_speeds_or_batch_counts():
    import pandas as pd
    from experiments.analyze_runtime_study import scaling_runs
    base = {"channels": 93, "workload": "neural", "batches": 256,
            "detailed": True, "mode": "paced", "speed": 1}
    rows = [base, {**base, "speed": 4}, {**base, "mode": "unpaced", "speed": 0},
            {**base, "mode": "unpaced", "speed": 0, "batches": 8192},
            {**base, "detailed": False}]
    assert scaling_runs(pd.DataFrame(rows), 256).index.tolist() == [0, 2]
