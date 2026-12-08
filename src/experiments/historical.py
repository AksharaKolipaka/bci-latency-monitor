"""Read-only, explicit adapters. Never select a newest folder or regenerate data."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

from experiments.runtime_measurement import derive_records, summarize, validate_ids
from .errors import ExperimentError
from .results import EvidenceRecord
from .storage import ROOT, TIMING, read_json

MIDTERM = "20261108_213032_895943"
CONFOUNDED = {"20261108_210050_854734","20261108_210840_751902"}


def describe_study(study_id):
    if study_id in ("midterm_corrected",MIDTERM):
        return {"study_id":"midterm_corrected","status":"validated_historical",
                "directory":f"results/stress_tests/{MIDTERM}","compatibility":"legacy architecture-specific endpoints; diagnostic comparisons only"}
    if study_id=="stage2_main":
        return {"study_id":study_id,"status":"validated_stage2","directory":"results/runtime_study/stage2_main"}
    if study_id in CONFOUNDED:
        return {"study_id":study_id,"status":"historical_workload_confounded","primary_evidence":False}
    if study_id=="stage2_pilot":
        return {"study_id":study_id,"status":"excluded_stage2_pilot","primary_evidence":False}
    raise ExperimentError("unknown_study","Only explicitly registered historical studies are available")


def _directory(study_id,root):
    info=describe_study(study_id)
    if "directory" not in info:
        raise ExperimentError("excluded_evidence","This historical study is excluded from primary evidence",info)
    directory=Path(root)/info["directory"]
    if not directory.is_dir():
        raise ExperimentError("missing_evidence","Registered historical study is unavailable",info)
    if study_id=="stage2_main":
        config=read_json(directory/"config.json")
        validation=read_json(directory/"validation.json")
        if config.get("status")!="completed" or config.get("schema")!=TIMING or validation.get("status")!="passed" or validation.get("runs")!=500:
            raise ExperimentError("unvalidated_evidence","Stage 2 primary validation receipt is missing or incompatible")
    return directory


def list_historical(study_id="stage2_main",*,section="pipeline",root=ROOT):
    try:
        return _list_historical(study_id,section=section,root=root)
    except (OSError,ValueError,KeyError) as exc:
        raise ExperimentError("invalid_historical_results","Historical index is unavailable or malformed",{"reason":str(exc)}) from exc


def _list_historical(study_id="stage2_main",*,section="pipeline",root=ROOT):
    directory=_directory(study_id,root)
    if study_id in ("midterm_corrected",MIDTERM):
        if section!="pipeline":
            raise ExperimentError("unsupported_section","Midterm adapter exposes the corrected pipeline grid")
        df=pd.read_csv(directory/"summary.csv")
        expected={(a,ch,s,r) for a in ("sequential","multiprocessing") for ch in (16,64,93,256,512,1024) for s in (1,4) for r in (1,2,3)}
        if len(df)!=72 or set(df[["architecture","channels","speed","repeat"]].itertuples(index=False,name=None))!=expected:
            raise ExperimentError("invalid_historical_results","Corrected midterm grid is incomplete")
        return [{"run_id":f"{r['architecture']}_ch{r['channels']}_speed{r['speed']:g}_rep{r['repeat']}",
                 "architecture":r["architecture"],"channels":r["channels"],"speed":r["speed"],"section":section}
                for r in df.to_dict("records")]
    if section in ("pipeline","compute"):
        df=pd.read_csv(directory/("runs.csv" if section=="pipeline" else "compute_runs.csv"))
        if len(df)!=(500 if section=="pipeline" else 30) or df.experiment_id.duplicated().any():
            raise ExperimentError("invalid_historical_results","Stage 2 index coverage or identifiers changed")
        return [{"run_id":r["experiment_id"],"architecture":r.get("architecture","direct"),
                 "channels":r["channels"],"section":section} for r in df.to_dict("records")]
    if section=="startup":
        if len(read_json(directory/"startup.json"))!=60:
            raise ExperimentError("invalid_historical_results","Stage 2 startup index is incomplete")
        return [{"run_id":f"{r['architecture']}_ch{r['channels']}_rep{r['repeat']}",
                 "architecture":r["architecture"],"channels":r["channels"],"section":section}
                for r in read_json(directory/"startup.json")]
    if section=="timer":
        df=pd.read_csv(directory/"timer_pairs.csv")
        if len(df)!=300000 or not (df.groupby(["channels","repeat"]).size()==10000).all():
            raise ExperimentError("invalid_historical_results","Stage 2 timer index is incomplete")
        return [{"run_id":f"timer_ch{ch}_rep{rep}","architecture":"parent","channels":int(ch),"section":section}
                for ch,rep in df.groupby(["channels","repeat"]).groups]
    raise ExperimentError("unsupported_section","Choose pipeline, compute, startup, or timer")


def load_historical(study_id,run_id,*,section="pipeline",root=ROOT):
    if not isinstance(run_id,str) or not re.fullmatch(r"[A-Za-z0-9_]+",run_id):
        raise ExperimentError("invalid_evidence_id","Invalid registered run identifier")
    directory=_directory(study_id,root)
    registered=[r for r in list_historical(study_id,section=section,root=root) if r["run_id"]==run_id]
    if len(registered)!=1:
        raise ExperimentError("unknown_run","No unique registered historical record with that ID")
    try:
        return _load(directory,study_id,run_id,section)
    except (ValueError,KeyError,OSError,AssertionError) as exc:
        raise ExperimentError("invalid_historical_results","Historical record failed read-only integrity checks",{"reason":str(exc)}) from exc


def _load(directory,study_id,run_id,section):
    if study_id in ("midterm_corrected",MIDTERM):
        rows=pd.read_csv(directory/"summary.csv")
        records=list_historical("midterm_corrected",root=directory.parents[2])
        index=next(i for i,r in enumerate(records) if r["run_id"]==run_id)
        row=rows.iloc[index].to_dict()
        raw=pd.read_csv(directory/(run_id+".csv"))
        validate_ids(raw.batch_id.tolist(),624)
        latency=raw.end_to_end_ms
        assert np.isfinite(latency).all() and (latency>=0).all()
        for key,value in (("mean_latency_ms",latency.mean()),("p99_latency_ms",latency.quantile(.99))):
            assert np.isclose(row[key],value)
        for deadline in (5,150):
            assert np.array_equal(raw[f"miss_{deadline}ms"],latency>deadline)
            assert np.isclose(row[f"miss_rate_{deadline}ms"],(latency>deadline).mean()*100)
        numeric={k:float(v) for k,v in row.items() if isinstance(v,(int,float)) and np.isfinite(v)}
        arch=row["architecture"]
        return EvidenceRecord("midterm_corrected",run_id,arch,"neural",int(row["channels"]),float(row["speed"]),"paced",
            int(row["batch_samples"]),624,1,True,row["channel_type"],
            "midterm-sequential-post-return-v1" if arch=="sequential" else "midterm-mp-output-worker-v1",
            "validated_historical",numeric,{"metrics":str(directory/(run_id+".csv")),"summary":str(directory/"summary.csv")},
            {"dataset":"Allen Visual Coding Neuropixels","repetitions":1,"raw_record_rechecked":True,
             "collector_boundary_available":False,"input_hash_available":False})
    if section=="pipeline":
        row=read_json(directory/(run_id+"_summary.json"))
        table=pd.read_csv(directory/"runs.csv")
        indexed=table[table.experiment_id==run_id]
        assert len(indexed)==1
        raw=pd.read_csv(directory/(run_id+".csv"))
        df=derive_records(raw.to_dict("records"),row["batches"],row["detailed"])
        assert np.isfinite(raw.select_dtypes(include="number")).all().all()
        for column in df.select_dtypes(include="number"):
            np.testing.assert_allclose(df[column],raw[column],atol=1e-9,rtol=1e-10)
        calculated=summarize(df,row["start_ns"])
        for key,value in calculated.items():
            assert np.isclose(row[key],value)
            assert np.isclose(indexed.iloc[0][key],value)
        outputs=read_json(directory/(run_id+"_outputs.json"))
        validate_ids([r["batch_id"] for r in outputs],row["batches"])
        data=read_json(directory/f"data_ch{row['channels']}.json")
        provenance={**data,"input_sha256":row["input_sha256"],"thresholds_sha256":row["thresholds_sha256"],
                    "repetitions":1,"raw_record_rechecked":True,"repeat":row["repeat"]}
        return EvidenceRecord("stage2_main",run_id,row["architecture"],row["workload"],row["channels"],row["speed"],
            row["mode"],data["batch_samples"],row["batches"],row["work_factor"],row["detailed"],row["channel_type"],TIMING,
            "validated_stage2",calculated,{"metrics":str(directory/(run_id+".csv")),"summary":str(directory/(run_id+"_summary.json")),
                "outputs":str(directory/(run_id+"_outputs.json"))},provenance)
    if section=="compute":
        table=pd.read_csv(directory/"compute_runs.csv")
        row=table[table.experiment_id==run_id].iloc[0].to_dict()
        raw=pd.read_csv(directory/(run_id+".csv"))
        validate_ids(raw.batch_id.tolist(),int(row["batches"]))
        assert np.isfinite(raw.select_dtypes(include="number")).all().all()
        timestamps=raw[["detect_start_ns","detect_end_ns","decode_start_ns","decode_end_ns","output_start_ns","output_end_ns"]]
        assert (np.diff(timestamps.to_numpy(),axis=1)>=0).all()
        for field,prefix in (("detection_ms","detect"),("decoding_ms","decode"),("output_ms","output")):
            np.testing.assert_allclose(raw[field],(raw[prefix+"_end_ns"]-raw[prefix+"_start_ns"])/1e6,atol=1e-9)
        assert np.isclose(raw.compute_ms.mean(),row["mean_compute_ms"])
        np.testing.assert_allclose(raw.compute_ms,raw[["detection_ms","decoding_ms","output_ms"]].sum(axis=1),atol=1e-9)
        assert np.isclose(raw.compute_ms.quantile(.99),row["p99_compute_ms"])
        ch=int(row["channels"])
        data=read_json(directory/f"data_ch{ch}.json")
        metrics={k:float(v) for k,v in row.items() if k.endswith("_ms")}
        return EvidenceRecord("stage2_main",run_id,"direct","neural",ch,0,"compute_only",6,int(row["batches"]),1,True,
            data["channel_type"],"runtime-compute-only-v1","validated_stage2",metrics,
            {"metrics":str(directory/(run_id+".csv")),"summary":str(directory/"compute_runs.csv")},{**data,"repetitions":1})
    if section=="startup":
        row=next(r for r in read_json(directory/"startup.json") if f"{r['architecture']}_ch{r['channels']}_rep{r['repeat']}"==run_id)
        assert np.isclose(row["startup_ms"],(row["ready_ns"]-row["startup_started_ns"])/1e6)
        data=read_json(directory/f"data_ch{row['channels']}.json")
        return EvidenceRecord("stage2_main",run_id,row["architecture"],"initialization",row["channels"],0,"startup",6,0,1,False,
            data["channel_type"],"runtime-startup-v1","validated_stage2",{"startup_ms":row["startup_ms"]},
            {"summary":str(directory/"startup.json")},{**data,"repetitions":1,"repeat":row["repeat"]})
    match=re.fullmatch(r"timer_ch(\d+)_rep(\d+)",run_id)
    ch,rep=map(int,match.groups())
    all_pairs=pd.read_csv(directory/"timer_pairs.csv")
    pairs=all_pairs[(all_pairs.channels==ch)&(all_pairs["repeat"]==rep)]
    assert len(pairs)==10000 and np.isfinite(pairs.pair_ns).all() and (pairs.pair_ns>=0).all()
    return EvidenceRecord("stage2_main",run_id,"parent","timer_pairs",ch,0,"timer",0,10000,1,False,
        "not_applicable","perf-counter-pair-v1","validated_stage2",
        {"median_pair_ns":float(pairs.pair_ns.median()),"p99_pair_ns":float(pairs.pair_ns.quantile(.99))},
        {"metrics":str(directory/"timer_pairs.csv")},{"repeat":rep,"repetitions":1})
