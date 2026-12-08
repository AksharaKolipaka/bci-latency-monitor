"""Reproducible Stage 2 experiments. No API, frontend, or baseline mutation."""
from pathlib import Path
import sys
import os

# Set BEFORE importing NumPy, inherited by spawn workers. Recorded in environment.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
import traceback

import numpy as np
import pandas as pd

from src.pipeline.detection import detect_events
from src.pipeline.decoding import decode_events
from src.pipeline.output import generate_output
from experiments.runtime_controls import Pipeline
from experiments.runtime_data import prepare_data
from experiments.runtime_measurement import SCHEMA, write_json, sha256


def environment():
    def query(key):
        try:
            p = subprocess.run(["sysctl", "-n", key], text=True, capture_output=True)
        except OSError as exc:
            return {"value": None, "error": str(exc)}
        return {"value": p.stdout.strip() if p.returncode == 0 else None,
                "error": p.stderr.strip() if p.returncode else None}
    return {"recorded_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
            "python": sys.version, "implementation": platform.python_implementation(),
            "packages": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "pytest", "matplotlib")},
            "cpu_queries": {k: query(k) for k in ("machdep.cpu.brand_string", "hw.logicalcpu", "hw.physicalcpu", "hw.memsize")},
            "os_cpu_count": os.cpu_count(), "load_average": list(os.getloadavg()),
            "clock": vars(time.get_clock_info("perf_counter")),
            "thread_environment": {k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "multiprocessing_start_method": "spawn", "worker_processes": 3, "queue_capacity": 8}


def compute_only(batches, thresholds):
    # Independent stage-cost measurement: NO replay, queues, or pipeline wrapper.
    rows, outputs = [], []
    for b in batches[:32]:
        generate_output(decode_events(detect_events(b, thresholds)), 0)
    started = time.perf_counter_ns()
    for batch_id, b in enumerate(batches):
        d0 = time.perf_counter_ns()
        events = detect_events(b, thresholds)
        d1 = time.perf_counter_ns()
        c0 = time.perf_counter_ns()
        decoded = decode_events(events)
        c1 = time.perf_counter_ns()
        o0 = time.perf_counter_ns()
        result = generate_output(decoded, batch_id)
        o1 = time.perf_counter_ns()
        rows.append({"batch_id": batch_id, "detect_start_ns": d0, "detect_end_ns": d1,
                     "decode_start_ns": c0, "decode_end_ns": c1, "output_start_ns": o0, "output_end_ns": o1,
                     "detection_ms": (d1-d0)/1e6, "decoding_ms": (c1-c0)/1e6, "output_ms": (o1-o0)/1e6,
                     "compute_ms": ((d1-d0)+(c1-c0)+(o1-o0))/1e6})
        outputs.append(result)
    ended = time.perf_counter_ns()
    df = pd.DataFrame(rows)
    return df, outputs, {"batches": len(batches), "mean_compute_ms": float(df.compute_ms.mean()),
                          "p99_compute_ms": float(df.compute_ms.quantile(.99)),
                          "mean_detection_ms": float(df.detection_ms.mean()),
                          "mean_decoding_ms": float(df.decoding_ms.mean()),
                          "mean_output_ms": float(df.output_ms.mean()),
                          "loop_elapsed_seconds": (ended-started)/1e9}


def run_study(args):
    if args.profile == "pilot":
        channels, repeats, paced_n, throughput_n, compute_n = [93, 1024], 2, 64, 1024, 1024
        factors = [1, 16, 128]
    else:
        channels, repeats, paced_n, throughput_n, compute_n = [16, 64, 93, 256, 512, 1024], 5, 256, 8192, 4096
        factors = [1, 16, 128, 512]
    study_id = args.study_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + args.profile
    if Path(study_id).name != study_id or study_id in (".", ".."):
        raise ValueError("study-id must be a simple directory name")
    output = ROOT / "results/runtime_study" / study_id
    output.mkdir(parents=True, exist_ok=False)
    inventory = {
        str(p.relative_to(ROOT)): {"bytes": p.stat().st_size,
                                  "sha256": sha256(p) if p.suffix != ".nwb" else None}
        for p in ROOT.rglob("*") if p.is_file()
        and not any(x in p.parts for x in (".venv", "__pycache__", ".pytest_cache", ".git", "runtime_study"))
        and p.name != ".DS_Store"}
    write_json(output / "baseline_inventory.json", inventory)
    source = {str(p.relative_to(ROOT)): sha256(p) for parent in ("src", "scripts", "experiments", "tests")
              for p in (ROOT/parent).rglob("*.py")}
    write_json(output / "source_manifest.json", source)
    env = environment()
    if args.hardware_json:
        env["direct_hardware_observation"] = json.loads(Path(args.hardware_json).read_text())
    write_json(output / "environment.json", env)
    # Copy source bytes, not only hashes, so evidence remains reproducible after future edits.
    for name in source:
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    config = {"schema": SCHEMA, "study_id": study_id, "profile": args.profile, "channels": channels,
              "repeats": repeats, "paced_batches": paced_n, "throughput_batches": throughput_n,
              "compute_batches": compute_n, "batch_samples": 6, "warmup_batches": 32,
              "speeds": [1, 4], "work_factors": factors, "scaling_channels": 93,
              "scaling_batches": 256 if args.profile == "main" else 64,
              "queue_capacity": 8, "timeout_seconds_per_run": 120,
              "command": sys.argv, "status": "running"}
    write_json(output / "config.json", config)
    summaries, compute_summaries, checks, startups, timer_rows = [], [], [], [], []
    try:
        for ch in channels:
            n = max(throughput_n, compute_n, paced_n, config["scaling_batches"])
            batches, thresholds, provenance = prepare_data(ch, n)
            write_json(output / f"data_ch{ch}.json", provenance)
            fs = provenance["metadata"]["sampling_rate_hz"]
            # Compute-only outputs used as an independent functional reference.
            reference = [generate_output(decode_events(detect_events(b, thresholds)), i) for i, b in enumerate(batches)]
            input_hashes = {count: hashlib.sha256(b''.join(b.tobytes() for b in batches[:count])).hexdigest()
                            for count in {paced_n, throughput_n, config["scaling_batches"]}}
            specs = [(w, "paced", speed, 1, paced_n, True)
                     for w in ("passthrough", "neural") for speed in (1, 4)]
            specs += [(w, "unpaced", 0, 1, throughput_n, True) for w in ("passthrough", "neural", "payload")]
            if ch == 93:
                if config["scaling_batches"] != throughput_n:
                    specs += [("neural", "unpaced", 0, 1, config["scaling_batches"], True)]
                specs += [("neural", mode, 1 if mode == "paced" else 0, factor, config["scaling_batches"], True)
                          for factor in factors if factor != 1 for mode in ("paced", "unpaced")]
                specs += [("neural", "unpaced", 0, 1, throughput_n, False)]
            for repeat in range(1, repeats+1):
                cdf, cout, csum = compute_only(batches[:compute_n], thresholds)
                assert cout == reference[:compute_n]
                name = f"compute_ch{ch}_rep{repeat}"
                cdf.to_csv(output / f"{name}.csv", index=False)
                write_json(output / f"{name}_outputs.json", cout)
                compute_summaries.append({"experiment_id": name, "channels": ch, "repeat": repeat, **csum})
                for pair in range(10000):
                    t0 = time.perf_counter_ns(); t1 = time.perf_counter_ns()
                    timer_rows.append({"channels": ch, "repeat": repeat, "pair": pair, "pair_ns": t1-t0})
                # Workers persist only within channel/repeat, every condition has separate drain/warmup.
                with Pipeline("sequential", thresholds) as seq, Pipeline("multiprocessing", thresholds) as multi:
                    for arch, session in (("sequential", seq), ("multiprocessing", multi)):
                        startups.append({"channels": ch, "repeat": repeat, "architecture": arch, **session.startup})
                    # Rotate deterministic condition order; alternate architecture order.
                    ordered = specs[repeat % len(specs):] + specs[:repeat % len(specs)]
                    for workload, mode, speed, factor, count, detailed in ordered:
                        outputs_by_arch = {}
                        order = [("sequential", seq), ("multiprocessing", multi)]
                        if repeat % 2 == 0:
                            order.reverse()
                        for arch, session in order:
                            name = f"{workload}_{mode}_ch{ch}_s{speed}_w{factor}_n{count}_{'full' if detailed else 'boundary'}_rep{repeat}_{arch}"
                            print(name, flush=True)
                            warm_start = time.perf_counter_ns()
                            session.run(batches[:32], workload, factor, detailed=detailed)
                            warm_end = time.perf_counter_ns()
                            df, outputs, summary = session.run(batches[:count], workload, factor,
                                1e9*6/(fs*speed) if mode == "paced" else 0, detailed)
                            if workload == "neural" and outputs != reference[:count]:
                                raise ValueError("Neural outputs differ from original functions")
                            outputs_by_arch[arch] = outputs
                            df.insert(0, "experiment_id", name)
                            df.to_csv(output / f"{name}.csv", index=False)
                            write_json(output / f"{name}_outputs.json", outputs)
                            meta = {"experiment_id": name, "schema": SCHEMA, "architecture": arch, "channels": ch,
                                    "channel_type": provenance["channel_type"], "repeat": repeat, "workload": workload,
                                    "mode": mode, "speed": speed, "work_factor": factor, "detailed": detailed,
                                    "payload_bytes": batches[0].nbytes, "input_sha256": input_hashes[count],
                                    "thresholds_sha256": provenance["thresholds_sha256"],
                                    "startup_ready_ns": session.startup["ready_ns"],
                                    "warmup_start_ns": warm_start, "warmup_end_ns": warm_end,
                                    "warmup_batches": 32, **summary}
                            write_json(output / f"{name}_summary.json", meta)
                            summaries.append(meta)
                            pd.DataFrame(summaries).to_csv(output / "runs.csv", index=False)
                        checks.append({"workload": workload, "mode": mode, "speed": speed, "channels": ch,
                                       "work_factor": factor, "repeat": repeat, "detailed": detailed, "batches": count,
                                       "architectures_equal": outputs_by_arch['sequential'] == outputs_by_arch['multiprocessing'],
                                       "matches_original_functions": True if workload == "neural" else None})
                        if not checks[-1]["architectures_equal"]:
                            raise ValueError("Architecture output mismatch")
        pd.DataFrame(compute_summaries).to_csv(output / "compute_runs.csv", index=False)
        pd.DataFrame(timer_rows).to_csv(output / "timer_pairs.csv", index=False)
        write_json(output / "output_equivalence.json", checks)
        write_json(output / "startup.json", startups)
        config["status"] = "completed"
    except BaseException:
        config["status"] = "failed"
        (output / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        config["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "config.json", config)
    print("Study complete:", output, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["pilot", "main"], default="pilot")
    parser.add_argument("--study-id")
    parser.add_argument("--hardware-json", help="Optional current directly observed hardware record")
    run_study(parser.parse_args())
