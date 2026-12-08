"""Validate saved Stage 2 evidence, including completeness and original outputs."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from experiments.runtime_data import prepare_data
from experiments.runtime_measurement import (SCHEMA, derive_records, sha256, summarize,
                                             validate_ids, write_json)
from src.pipeline.sequential import process_batch


def expected_cases(config):
    expected = set()
    for ch in config["channels"]:
        specs = [(w, "paced", s, 1, config["paced_batches"], True)
                 for w in ("passthrough", "neural") for s in (1, 4)]
        specs += [(w, "unpaced", 0, 1, config["throughput_batches"], True)
                  for w in ("passthrough", "neural", "payload")]
        if ch == config["scaling_channels"]:
            if config["scaling_batches"] != config["throughput_batches"]:
                specs += [("neural", "unpaced", 0, 1, config["scaling_batches"], True)]
            specs += [("neural", m, 1 if m == "paced" else 0, f, config["scaling_batches"], True)
                      for f in config["work_factors"] if f != 1 for m in ("paced", "unpaced")]
            specs += [("neural", "unpaced", 0, 1, config["throughput_batches"], False)]
        for w, m, speed, f, n, detailed in specs:
            for rep in range(1, config["repeats"]+1):
                for arch in ("sequential", "multiprocessing"):
                    expected.add((ch, w, m, speed, f, n, detailed, rep, arch))
    return expected


def validate(path):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if config["schema"] != SCHEMA or config["status"] != "completed":
        raise ValueError("Incomplete study or unsupported schema")
    for name, digest in json.loads((path / "source_manifest.json").read_text()).items():
        assert sha256(path / "source" / name) == digest, name
    runs = pd.read_csv(path / "runs.csv")
    keys = ["channels", "workload", "mode", "speed", "work_factor", "batches", "detailed", "repeat", "architecture"]
    assert not runs.duplicated(keys).any()
    assert set(runs[keys].itertuples(index=False, name=None)) == expected_cases(config)
    records = 0
    reference = {}
    input_hashes = {}
    for ch in config["channels"]:
        n = max(config[k] for k in ("paced_batches", "throughput_batches", "compute_batches", "scaling_batches"))
        batches, thresholds, p = prepare_data(ch, n)
        stored = json.loads((path / f"data_ch{ch}.json").read_text())
        assert stored == p
        reference[ch] = [process_batch(b, i, thresholds)[0] for i, b in enumerate(batches)]
        for count in {config["paced_batches"], config["throughput_batches"], config["scaling_batches"]}:
            input_hashes[ch, count] = hashlib.sha256(b''.join(b.tobytes() for b in batches[:count])).hexdigest()
    paired = {}
    for row in runs.to_dict("records"):
        name = row["experiment_id"]
        meta = json.loads((path / f"{name}_summary.json").read_text())
        saved = pd.read_csv(path / f"{name}.csv")
        df = derive_records(saved.to_dict("records"), int(row["batches"]), row["detailed"])
        assert np.isfinite(df.select_dtypes(include="number")).all().all()
        for col in df.select_dtypes(include="number"):
            np.testing.assert_allclose(df[col], saved[col], rtol=1e-10, atol=1e-9, err_msg=name+":"+col)
        for deadline in (5, 150):
            assert np.array_equal(df[f"miss_{deadline}ms"], saved[f"miss_{deadline}ms"])
        summary = summarize(df, int(row["start_ns"]))
        for key, value in summary.items():
            assert np.isclose(meta[key], value, rtol=1e-10, atol=1e-9), (name, key)
            assert np.isclose(row[key], value, rtol=1e-10, atol=1e-9), (name, key)
        assert row["startup_ready_ns"] <= row["warmup_start_ns"] < row["warmup_end_ns"] < row["start_ns"]
        assert df.scheduled_ns.min() == row["start_ns"]
        if row["mode"] == "paced":
            fs = json.loads((path / f"data_ch{row['channels']}.json").read_text())["metadata"]["sampling_rate_hz"]
            expected = np.array([int(row["start_ns"])+round(i*1e9*6/(fs*row["speed"])) for i in range(len(df))])
            assert (np.abs(df.scheduled_ns.to_numpy()-expected) <= 1).all()
        else:
            assert (df.scheduled_ns == row["start_ns"]).all()
        assert row["input_sha256"] == input_hashes[row["channels"], row["batches"]]
        assert row["payload_bytes"] == row["channels"]*6*4
        assert row["channel_type"] == ("real" if row["channels"] <= 93 else "synthetic_extended")
        outputs = json.loads((path / f"{name}_outputs.json").read_text())
        validate_ids([o["batch_id"] for o in outputs], len(df))
        if row["workload"] == "neural":
            assert outputs == reference[row["channels"]][:len(df)]
        elif row["workload"] == "payload":
            assert all(o["payload_bytes"] == row["payload_bytes"] for o in outputs)
        elif row["workload"] == "passthrough":
            assert all(o["command"] == "NO_TRIGGER" and o["total_events"] == 0 for o in outputs)
        key = tuple(row[k] for k in keys if k != "architecture")
        if key in paired:
            assert paired[key] == outputs
        else:
            paired[key] = outputs
        records += len(df)
    checks = json.loads((path / "output_equivalence.json").read_text())
    assert len(checks)*2 == len(runs)
    assert all(c["architectures_equal"] for c in checks)
    compute = pd.read_csv(path / "compute_runs.csv")
    assert len(compute) == len(config["channels"])*config["repeats"]
    assert not compute.duplicated(["channels", "repeat"]).any()
    for row in compute.to_dict("records"):
        name = row["experiment_id"]
        df = pd.read_csv(path / f"{name}.csv")
        validate_ids(df.batch_id.tolist(), config["compute_batches"])
        times = df[["detect_start_ns", "detect_end_ns", "decode_start_ns", "decode_end_ns", "output_start_ns", "output_end_ns"]]
        assert (np.diff(times.to_numpy(), axis=1) >= 0).all()
        for stage, prefix in (("detection", "detect"), ("decoding", "decode"), ("output", "output")):
            np.testing.assert_allclose(df[f"{stage}_ms"], (df[f"{prefix}_end_ns"]-df[f"{prefix}_start_ns"])/1e6, atol=1e-10)
        np.testing.assert_allclose(df.compute_ms, df[["detection_ms", "decoding_ms", "output_ms"]].sum(axis=1), atol=1e-10)
        assert np.isclose(row["mean_compute_ms"], df.compute_ms.mean())
        assert np.isclose(row["p99_compute_ms"], df.compute_ms.quantile(.99))
        assert json.loads((path / f"{name}_outputs.json").read_text()) == reference[row["channels"]][:len(df)]
    startups = json.loads((path / "startup.json").read_text())
    assert len(startups) == len(config["channels"])*config["repeats"]*2
    for s in startups:
        assert np.isclose(s["startup_ms"], (s["ready_ns"]-s["startup_started_ns"])/1e6)
        if s["architecture"] == "multiprocessing":
            assert sorted(r["stage"] for r in s["worker_ready"]) == [0, 1, 2]
            assert all(s["startup_started_ns"] <= r["worker_ns"] <= r["parent_received_ns"] <= s["ready_ns"] for r in s["worker_ready"])
    timers = pd.read_csv(path / "timer_pairs.csv")
    assert len(timers) == 10000*len(config["channels"])*config["repeats"]
    assert (timers.pair_ns >= 0).all()
    result = {"status": "passed", "runs": len(runs), "pipeline_batch_records": records,
              "compute_runs": len(compute), "compute_batch_records": len(compute)*config["compute_batches"],
              "output_pairs": len(checks), "timer_pairs": len(timers), "source_snapshots_verified": True}
    write_json(path / "validation.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    validate(parser.parse_args().run_dir)
