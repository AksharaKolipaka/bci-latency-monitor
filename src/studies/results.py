"""Study coverage and invariant validation; summaries use verified run metrics."""
from collections import defaultdict
import hashlib
import json
import statistics

from src.experiments import (ExperimentError, compare_experiments, load_experiment,
                             load_historical)
from src.experiments.evidence import METRICS
from src.experiments.storage import TIMING, read_json


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _row(cell, result):
    record = result.as_record()
    return {"cell_id":cell["cell_id"], "condition":cell["condition"], "repeat":cell["repeat"],
            "experiment_id":result.experiment_id, "record":record.to_dict(),
            "requested":result.config, "actual":result.effective, "summary":result.summary,
            "dataset":result.manifest["dataset"], "output_hash":_digest(result.outputs),
            "source_manifest_hash":_digest(read_json(result.path/"source_manifest.json")),
            "environment":read_json(result.path/"environment.json"),
            "evidence_ids":{m:f"ev1:new:{result.experiment_id}:{m}" for m in METRICS if m in record.metrics}}


def compile_result(plan, rows, study_id):
    """All primary comparisons must have every planned cell and matched repeat."""
    expected={(c["cell_id"],c["condition"],c["repeat"]) for c in plan["cells"]}
    actual={(r["cell_id"],r["condition"],r["repeat"]) for r in rows}
    if len(rows)!=len(expected) or actual!=expected or len({r["experiment_id"] for r in rows})!=len(rows):
        raise ExperimentError("incomplete_study", "Study coverage is incomplete or duplicated")
    records=[r["record"] for r in rows]
    if any(r["timing_version"]!=TIMING or r["aggregation"]!="per_run" or
           r["validation_status"] not in ("validated_stage2","newly_executed_validated") for r in records):
        raise ExperimentError("incompatible_study", "Primary studies require validated collector-visible evidence")
    # Counts can differ across measurement modes in the registered historical study,
    # never across primary conditions within a mode.
    for mode in {r["mode"] for r in records}:
        chosen=[r for r in records if r["mode"]==mode]
        if len({(r["batch_samples"],r["batches"]) for r in chosen})!=1:
            raise ExperimentError("incompatible_study", "Batching/source duration differs within a measurement mode")
    for field in ("data_sha256","metadata_sha256"):
        hashes={r["dataset"].get(field) for r in rows}
        if len(hashes)!=1 or None in hashes:
            raise ExperimentError("incompatible_study", "Dataset provenance differs or is missing")
        if plan["source"]=="live_engine" and hashes!={plan["dataset"][field]}:
            raise ExperimentError("dataset_changed", "Executed dataset differs from frozen study plan")
    # Same-size channel inputs remain fixed across architecture, speed, work,
    # repetition AND modes. Historical mode arms of different lengths stay separate.
    grouped=defaultdict(list)
    for row in rows:
        record=row["record"]
        grouped[(record["channels"],record["batches"])].append(row)
    for group in grouped.values():
        for key in ("input_sha256","thresholds_sha256"):
            values={r["dataset"].get(key) for r in group}
            if len(values)!=1 or None in values:
                raise ExperimentError("incompatible_study", "Matched input/threshold hashes differ")
    if plan["spec"]["kind"]=="arrival":
        if len({r["dataset"]["input_sha256"] for r in rows})!=1 or len({r["output_hash"] for r in rows})!=1:
            raise ExperimentError("incompatible_study", "Arrival-rate comparison changed inputs or outputs")
    # Useful repeated work and architecture must preserve output semantics. Changing
    # pass-through versus neural or payload size intentionally changes outputs.
    semantic=defaultdict(set)
    for row in rows:
        record=row["record"]
        semantic[(record["channels"],record["workload"],record["batches"])].add(row["output_hash"])
    if any(len(values)!=1 for values in semantic.values()):
        raise ExperimentError("output_mismatch", "Repeated work or architecture changed output semantics")
    if plan["source"]=="live_engine":
        if len({r["source_manifest_hash"] for r in rows})!=1:
            raise ExperimentError("incompatible_study", "Source changed during study execution")
        for field in ("python","implementation","platform","packages","thread_environment","clock"):
            if len({_digest(r["environment"].get(field)) for r in rows})!=1:
                raise ExperimentError("incompatible_study", "Execution environment changed during the comparison")
    groups=defaultdict(list)
    for row in rows:groups[row["condition"]].append(row)
    summaries=[]
    for condition, group in sorted(groups.items()):
        if len(group)!=plan["spec"]["repetitions"] or {r["repeat"] for r in group}!=set(range(1,plan["spec"]["repetitions"]+1)):
            raise ExperimentError("incomplete_study", "Unmatched repetitions")
        names=set.intersection(*(set(r["record"]["metrics"]) for r in group)) & METRICS.keys()
        metrics={}
        for name in sorted(names):
            values=[r["record"]["metrics"][name] for r in group]
            metrics[name]={"mean":statistics.mean(values),"sample_sd":statistics.stdev(values) if len(values)>1 else None,
                "min":min(values),"max":max(values),"n":len(values),"unit":METRICS[name][0],
                "aggregation":"mean_of_run_P99s_not_pooled" if name.startswith("p99_") else "across_run_summaries",
                "evidence_ids":[r["evidence_ids"][name] for r in group]}
        summaries.append({"condition":condition,"settings":{k:v for k,v in group[0]["record"].items()
            if k not in ("metrics","artifacts","provenance","run_id")},
            "metrics":metrics,"maximum_observed_ms":max(r["record"]["metrics"]["max_response_ms"] for r in group),
            "total_batches":sum(r["record"]["batches"] for r in group),
            "miss_counts":{str(d):sum(round(r["record"]["metrics"][f"miss_rate_{d}ms_pct"]*r["record"]["batches"]/100)
                                      for r in group) for d in (5,150)}})
    return {"schema":"neurolab-study-result-v1","study_id":study_id,"source":plan["source"],
            "spec":plan["spec"],"coverage":{"complete":True,"conditions":len(groups),"jobs":len(rows),
                                         "repetitions":plan["spec"]["repetitions"]},
            "timing_version":TIMING,"validation_status":"validated_complete_study",
            "pooled_batches_as_independent_repetitions":False,
            "limitations":["Finite software timing on one machine; no clinical or hard-real-time guarantee.",
                           "Paced completion includes replay waits; unpaced response includes finite backlog.",
                           "Compound intervals do not isolate Python interpretation, serialization or GIL cost."],
            "rows":rows,"conditions":summaries}


def validate_live(plan, assignments, study_id, *, experiment_store):
    rows=[]; pairs=defaultdict(dict)
    for cell in plan["cells"]:
        result=load_experiment(assignments[cell["cell_id"]],store=experiment_store)
        if result.config!=cell["config"] or result.effective!=cell["effective"] or result.config["repetitions"]!=1:
            raise ExperimentError("incompatible_study", "Child settings differ from the frozen plan")
        if not result.validation["output_equivalence"]["verified"]:
            raise ExperimentError("output_mismatch", "Child reference validation did not pass")
        rows.append(_row(cell,result))
        record=result.as_record()
        key=(cell["repeat"],record.workload,record.channels,record.mode,record.replay_speed,record.work_factor)
        pairs[key][record.architecture]=result.experiment_id
    for architectures in pairs.values():
        if set(architectures)=={"sequential","multiprocessing"}:
            report=compare_experiments(list(architectures.values()),store=experiment_store)
            if report["outputs_equal"] is not True:
                raise ExperimentError("output_mismatch", "Architecture pair output equality was not established")
    return compile_result(plan,rows,study_id)


def load_historical_study(spec):
    """Explicit Stage 2 readback; legacy endpoints/diagnostics are not primary studies."""
    from .designs import cells
    spec, planned=cells(spec)
    if spec.batches!=256:
        raise ExperimentError("historical_unavailable", "Registered primary paced/scaling design uses 256 batches")
    rows=[];pairs=defaultdict(list)
    for cell in planned:
        c=cell["config"]
        count=256 if c["mode"]=="paced" or (spec.kind=="overhead" and spec.investigation=="compute") else 8192
        run=(f"{c['workload']}_{c['mode']}_ch{c['channels']}_s{c['replay_speed'] if c['mode']=='paced' else 0}"
             f"_w{c['work_factor']}_n{count}_full_rep{cell['repeat']}_{c['architecture']}")
        record=load_historical("stage2_main",run)
        outputs=read_json(record.artifacts["outputs"])
        rows.append({"cell_id":cell["cell_id"],"condition":cell["condition"],"repeat":cell["repeat"],
            "experiment_id":run,"record":record.to_dict(),"requested":None,
            "actual":{k:getattr(record,k) for k in ("architecture","channels","workload","mode","batch_samples","batches","work_factor","replay_speed")},
            "summary":record.metrics,"dataset":record.provenance,"output_hash":_digest(outputs),
            "source_manifest_hash":None,"environment":None,
            "evidence_ids":{m:f"ev1:stage2:{run}:{m}" for m in METRICS if m in record.metrics}})
        key=(cell["repeat"],record.workload,record.channels,record.mode,record.replay_speed,record.work_factor)
        pairs[key].append((record,outputs))
    for pair in pairs.values():
        if {r.architecture for r,_ in pair}=={"sequential","multiprocessing"}:
            compare_experiments([r for r,_ in pair])
            if pair[0][1]!=pair[1][1]:
                raise ExperimentError("output_mismatch","Saved architecture outputs differ")
    plan={"spec":spec.to_dict(),"source":"validated_stage2","cells":planned}
    study_id="historical_stage2_"+_digest(spec.to_dict())[:24]
    return compile_result(plan,rows,study_id)
