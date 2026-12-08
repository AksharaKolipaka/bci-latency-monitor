"""Measured execution implementation, called only by the isolated job worker."""
from pathlib import Path
import os
import time

from .config import ExperimentConfig, validate_config
from .errors import ExperimentError
from .storage import (DEFAULT_DATA, DEFAULT_STORE, ROOT, SCHEMA, TIMING,
                      atomic_json, digest, now, read_json)


def execute_in_worker(path):
    import numpy as np
    import pandas as pd
    from experiments.runtime_controls import Pipeline, operation
    from experiments.runtime_study import environment
    from src.pipeline.sequential import process_batch
    from .data import prepare_input
    from .results import reconstruct_summary

    path = Path(path)
    c = ExperimentConfig.from_dict(read_json(path/"config.json"))
    backend = read_json(path/"backend.json")
    validated = validate_config(c, data_dir=backend["data_dir"])
    submitted = read_json(path/"dataset.json")
    if validated.dataset != submitted:
        raise ExperimentError("dataset_changed", "Dataset changed after configuration validation")
    effective = validated.effective
    atomic_json(path/"effective.json", effective)
    batches, thresholds, provenance = prepare_input(validated, backend["data_dir"])
    atomic_json(path/"dataset.json", provenance)
    # Independent sequential reference outside measured intervals, not a second timed experiment.
    reference=[]
    for i,batch in enumerate(batches):
        if c.workload=="neural":
            result=process_batch(batch,i,thresholds)[0]
        else:
            value=batch
            for stage in range(3):
                value=operation(stage,value,i,thresholds,c.workload,1)
            result=value
        reference.append(result)
    source={}
    for parent in ("src", "experiments"):
        for original in sorted((ROOT/parent).rglob("*.py")):
            relative=original.relative_to(ROOT)
            target=path/"source"/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            content=original.read_bytes()
            target.write_bytes(content)
            source[str(relative)]=digest(target)
    atomic_json(path/"source_manifest.json",source)
    env=environment()
    env["queue_capacity"]=effective["queue_capacity"]
    env["worker_processes"]=effective["worker_processes"]
    env["process_id"]=os.getpid()
    env["process_group_id"]=os.getpgrp()
    atomic_json(path/"environment.json",env)
    execution={"batches":effective["batches"],"repetitions":c.repetitions,"runs":[]}
    frames=[]
    outputs=[]
    startup=[]
    for repeat in range(1,c.repetitions+1):
        with Pipeline(c.architecture,thresholds,queue_size=effective["queue_capacity"] or 8,
                      timeout=c.wall_timeout_seconds) as session:
            warm_start=time.perf_counter_ns()
            warm=[batches[i%len(batches)] for i in range(32)]
            session.run(warm,c.workload,c.work_factor)
            warm_end=time.perf_counter_ns()
            atomic_json(path/"progress.json",{"repeat":repeat,"completed_repetitions":repeat-1,
                        "worker_pids":[p.pid for p in session.workers],"phase":"measurement"})
            frame,actual,summary=session.run(batches,c.workload,c.work_factor,
                1e6*effective["release_interval_ms"] if c.mode=="paced" else 0)
            if actual!=reference:
                raise ExperimentError("output_mismatch","Measured outputs differ from the independent sequential reference")
            if not session.startup["ready_ns"] <= warm_start < warm_end < summary["start_ns"]:
                raise ExperimentError("invalid_timing","Startup/warmup overlap measured work")
            frame.insert(0,"repeat",repeat)
            frames.append(frame)
            outputs.extend({"repeat":repeat,**item} for item in actual)
            execution["runs"].append({"repeat":repeat,"start_ns":summary["start_ns"],
                "submitted":len(batches),"collected":len(actual),"warmup_start_ns":warm_start,"warmup_end_ns":warm_end})
            startup.append({"repeat":repeat,**session.startup})
        # Partial artifacts remain explicitly nonvalidated until parent commits completion.
        pd.concat(frames,ignore_index=True).to_csv(path/"metrics.csv",index=False)
        atomic_json(path/"outputs.json",outputs)
        atomic_json(path/"execution.json",execution)
        atomic_json(path/"startup.json",startup)
    metrics=pd.concat(frames,ignore_index=True)
    summary=reconstruct_summary(metrics,execution,c.deadline_ms,c.mode)
    atomic_json(path/"summary.json",summary)
    validation={"status":"passed","timing_version":TIMING,"submitted":len(outputs),
                "collected":len(metrics),"unique_ids_within_repetition":True,"decomposition_checked":True,
                "output_equivalence":{"verified":True,"reference":"original sequential functions outside timing",
                    "timed_architecture":c.architecture,"batches_checked":len(outputs),
                    "note":"A second architecture is not claimed to have been timed; compare_experiments checks saved paired runs."}}
    atomic_json(path/"validation.json",validation)
    names=["config.json","effective.json","dataset.json","environment.json","source_manifest.json",
           "metrics.csv","outputs.json","execution.json","startup.json","summary.json","validation.json"]
    names.extend("source/"+name for name in source)
    manifest={"schema":SCHEMA,"experiment_id":path.name,"created_utc":now(),"timing_version":TIMING,
              "dataset":provenance,"effective":effective,"artifact_sha256":{name:digest(path/name) for name in names}}
    atomic_json(path/"manifest.json",manifest)
    # Only supervisor may publish the completed state after loading/validating this commit.
    atomic_json(path/"worker_done.json",{"success":True,"experiment_id":path.name})


def run_experiment(config, *, store=DEFAULT_STORE, data_dir=DEFAULT_DATA):
    """Blocking convenience API, isolated execution with the same bounded job runner."""
    from .jobs import LocalJobRunner
    from .results import load_experiment
    with LocalJobRunner(store=store,data_dir=data_dir) as runner:
        experiment_id=runner.submit(config)
        status=runner.wait(experiment_id)
        if status["state"]!="completed":
            error=status.get("error",{"code":"job_failed","message":"Experiment did not complete"})
            raise ExperimentError(error["code"],error["message"],{"experiment_id":experiment_id,**error.get("details",{})})
        return load_experiment(experiment_id,store=store)
