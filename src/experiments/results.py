"""Reconstructible results, integrity checks and explicitly compatible comparisons."""
from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.runtime_measurement import derive_records, summarize, validate_ids
from .errors import ExperimentError
from .storage import (DEFAULT_STORE, SCHEMA, TIMING, digest, get_job_status,
                      job_path, read_json)


@dataclass(frozen=True)
class EvidenceRecord:
    study_id: str
    run_id: str
    architecture: str
    workload: str
    channels: int
    replay_speed: float
    mode: str
    batch_samples: int
    batches: int
    work_factor: int
    detailed: bool
    channel_type: str
    timing_version: str
    validation_status: str
    metrics: dict
    artifacts: dict
    provenance: dict
    aggregation: str = "per_run"

    def to_dict(self):
        return asdict(self)


def aggregate_runs(runs, deadline_ms, mode):
    metrics = [k for k in runs[0] if k not in ("repeat", "start_ns", "last_collected_ns", "batches")
               and isinstance(runs[0][k], (int, float))]
    across = {}
    for key in metrics:
        values = np.asarray([r[key] for r in runs], dtype=float)
        across[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values)>1 else 0.,
                       "min": float(values.min()), "max": float(values.max()), "count": len(values)}
    return {"schema": SCHEMA, "timing_version": TIMING, "runs": runs,
            "across_repetitions": across, "total_batches": sum(r["batches"] for r in runs),
            "aggregation": "per_run" if len(runs)==1 else "mean_of_run_summaries",
            "percentile_aggregation": "run quantile; across table averages run quantiles, not pooled",
            "selected_deadline_ms": deadline_ms,
            "selected_miss_rate_pct": across[f"miss_rate_{int(deadline_ms)}ms_pct"]["mean"],
            "throughput_kind": "paced_completion_rate" if mode=="paced" else "unpaced_finite_workload_throughput"}


def reconstruct_summary(metrics, execution, deadline_ms, mode, detailed=True):
    expected_count = execution["batches"]
    repeats = execution["repetitions"]
    if len(metrics) != expected_count*repeats or set(metrics["repeat"]) != set(range(1, repeats+1)):
        raise ExperimentError("invalid_results", "Submitted/completed counts or repetitions differ")
    runs = []
    for repeat in range(1, repeats+1):
        saved = metrics[metrics["repeat"]==repeat].sort_values("batch_id").reset_index(drop=True)
        try:
            df = derive_records(saved.to_dict("records"), expected_count, detailed)
            if not np.isfinite(saved.select_dtypes(include="number")).all().all():
                raise ValueError("Nonfinite numeric metrics")
            for col in df.select_dtypes(include="number"):
                np.testing.assert_allclose(df[col], saved[col], atol=1e-9, rtol=1e-10)
            for deadline in (5, 150):
                if not np.array_equal(df[f"miss_{deadline}ms"], saved[f"miss_{deadline}ms"]):
                    raise ValueError("Incorrect software deadline flags")
            run = summarize(df, execution["runs"][repeat-1]["start_ns"])
        except (ValueError, KeyError, AssertionError) as exc:
            raise ExperimentError("invalid_results", "Timing, completeness, or deadline validation failed", {"reason": str(exc)}) from exc
        run["repeat"] = repeat
        runs.append(run)
    return aggregate_runs(runs, deadline_ms, mode)


def _same_numbers(left, right):
    if isinstance(left, dict):
        return set(left)==set(right) and all(_same_numbers(v, right[k]) for k,v in left.items())
    if isinstance(left, list):
        return len(left)==len(right) and all(_same_numbers(a,b) for a,b in zip(left,right))
    if type(left) in (int, float) and type(right) in (int, float):
        return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-9)
    return left==right


@dataclass
class ExperimentResult:
    experiment_id: str
    path: Path
    config: dict
    effective: dict
    manifest: dict
    summary: dict
    validation: dict
    metrics: pd.DataFrame
    outputs: list

    def as_record(self):
        c, e, m = self.config, self.effective, self.manifest
        return EvidenceRecord("neurolab", self.experiment_id, c["architecture"], c["workload"], c["channels"],
            c["replay_speed"] if c["mode"]=="paced" else 0, c["mode"], e["batch_samples"], e["batches"],
            c["work_factor"], True, e["channel_type"], TIMING, "newly_executed_validated",
            {k:v["mean"] for k,v in self.summary["across_repetitions"].items()},
            {"metrics": str(self.path/"metrics.csv"), "summary": str(self.path/"summary.json"),
             "outputs": str(self.path/"outputs.json"), "manifest": str(self.path/"manifest.json")},
            {**m["dataset"], "repetitions": c["repetitions"], "equivalence": self.validation["output_equivalence"]},
            self.summary["aggregation"])


def _load_experiment(experiment_id, *, store=DEFAULT_STORE, deadline_ms=None, precommit=False):
    path = job_path(experiment_id, store)
    status = get_job_status(experiment_id, store=store)
    if status["state"] != "completed" and not (precommit and status["state"]=="running"):
        raise ExperimentError("incomplete_experiment", "Only completed validated jobs expose measurements", {"state":status["state"]})
    manifest = read_json(path/"manifest.json")
    validation = read_json(path/"validation.json")
    if (manifest.get("schema") != SCHEMA or manifest.get("experiment_id")!=experiment_id
            or manifest.get("timing_version") != TIMING or validation.get("status") != "passed"):
        raise ExperimentError("invalid_results", "Unsupported or unvalidated result contract")
    try:
        for name, expected in manifest["artifact_sha256"].items():
            target = (path/name).resolve()
            if not target.is_relative_to(path.resolve()) or digest(target)!=expected:
                raise ValueError("Artifact checksum mismatch: "+name)
        metrics = pd.read_csv(path/"metrics.csv")
        outputs = read_json(path/"outputs.json")
        config = read_json(path/"config.json")
        effective = read_json(path/"effective.json")
        execution = read_json(path/"execution.json")
        saved = read_json(path/"summary.json")
        derived = reconstruct_summary(metrics, execution, config["deadline_ms"], config["mode"])
        if not _same_numbers(derived, saved):
            raise ValueError("Saved summaries differ from per-batch records")
        if len(outputs) != len(metrics):
            raise ValueError("Output count differs from metrics")
        for repeat in range(1, config["repetitions"]+1):
            validate_ids([o["batch_id"] for o in outputs if o["repeat"]==repeat], effective["batches"])
    except (OSError, KeyError, ValueError, AssertionError) as exc:
        raise ExperimentError("invalid_results", "Saved experiment failed integrity validation", {"reason":str(exc)}) from exc
    if deadline_ms is not None:
        if type(deadline_ms) not in (int,float) or deadline_ms not in (5,150):
            raise ExperimentError("invalid_deadline", "Choose 5 or 150 ms")
        derived = reconstruct_summary(metrics, execution, deadline_ms, config["mode"])
    return ExperimentResult(experiment_id, path, config, effective, manifest, derived, validation, metrics, outputs)


def load_experiment(experiment_id, *, store=DEFAULT_STORE, deadline_ms=None):
    """Read and validate completed artifacts; optional deadline selection never runs work."""
    return _load_experiment(experiment_id,store=store,deadline_ms=deadline_ms)


def list_experiments(*, store=DEFAULT_STORE):
    records=[]
    for path in sorted(Path(store).glob("exp_*")):
        if path.is_dir() and (path/"status.json").is_file():
            records.append(get_job_status(path.name, store=store))
    return records


def compare_experiments(experiments, *, store=DEFAULT_STORE, diagnostic=False):
    if len(experiments)<2:
        raise ExperimentError("invalid_comparison", "At least two records are required")
    resolved = [load_experiment(x,store=store) if isinstance(x,str) else x for x in experiments]
    records = [x.as_record() if isinstance(x,ExperimentResult) else x for x in resolved]
    if not all(isinstance(x,EvidenceRecord) for x in records):
        raise ExperimentError("invalid_comparison", "Use experiment IDs, loaded results, or historical EvidenceRecord objects")
    keys = ("timing_version","workload","channels","replay_speed","mode","batch_samples","batches","work_factor","detailed","channel_type","aggregation")
    mismatches=[key for key in keys if len({getattr(r,key) for r in records})!=1]
    for key in ("input_sha256","thresholds_sha256","data_sha256","repetitions"):
        values=[r.provenance.get(key) for r in records]
        if any(v is None for v in values) or len(set(values))!=1:
            mismatches.append("provenance."+key)
    if not all(r.validation_status in ("newly_executed_validated","validated_stage2","validated_historical") for r in records):
        mismatches.append("validation_status")
    if mismatches and not diagnostic:
        raise ExperimentError("incompatible_comparison", "Timing/workload/provenance differ; explicit diagnostic comparison required", {"mismatches":mismatches})
    output_equal=None
    if all(isinstance(x,ExperimentResult) for x in resolved) and not mismatches:
        output_equal=all(x.outputs==resolved[0].outputs for x in resolved[1:])
        if not output_equal:
            raise ExperimentError("output_mismatch", "Matched-input experiment outputs differ")
    return {"diagnostic":bool(diagnostic), "compatible":not mismatches, "mismatches":mismatches,
            "pooled":False, "outputs_equal":output_equal, "records":[r.to_dict() for r in records]}
