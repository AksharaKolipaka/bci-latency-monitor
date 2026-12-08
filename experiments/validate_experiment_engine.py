"""Small real-data Stage 3 CLI/API demonstration; never reruns Stage 2 studies."""
from pathlib import Path
from datetime import datetime,timezone
import json
import subprocess
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.experiments import (load_experiment,compare_experiments,get_evidence,
    load_historical,ExperimentError)
from src.experiments.results import reconstruct_summary
from src.experiments.storage import atomic_json,digest,read_json


def main():
    name="demo_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"_"+uuid.uuid4().hex[:8]
    output=ROOT/"results/neurolab_validation"/name
    output.mkdir(parents=True,exist_ok=False)
    ids=[]
    cli=[]
    for architecture in ("sequential","multiprocessing"):
        command=[sys.executable,str(ROOT/"scripts/run_experiment.py"),"--architecture",architecture,
                 "--channels","64","--replay-speed","1","--deadline-ms","5","--duration","0.25"]
        process=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=45)
        (output/(architecture+"_stdout.json")).write_text(process.stdout)
        (output/(architecture+"_stderr.log")).write_text(process.stderr)
        if process.returncode:
            atomic_json(output/"failure.json",{"command":command,"returncode":process.returncode,"stderr":process.stderr})
            raise RuntimeError("Real-data demonstration CLI failed; see "+str(output))
        result=json.loads(process.stdout)
        cli.append(result)
        ids.append(result["experiment_id"])
    a,b=[load_experiment(experiment_id) for experiment_id in ids]
    comparison=compare_experiments(ids)
    assert comparison["outputs_equal"] and comparison["compatible"]
    evidence=[get_evidence(f"ev1:new:{experiment_id}:mean_response_ms") for experiment_id in ids]
    for result in (a,b):
        assert result.summary==reconstruct_summary(result.metrics,read_json(result.path/"execution.json"),5,"paced")
        assert read_json(result.path/"process.json")["cleanup_verified"]
    raw_hash=digest(a.path/"metrics.csv")
    view=load_experiment(a.experiment_id,deadline_ms=150)
    assert view.summary["selected_deadline_ms"]==150 and digest(a.path/"metrics.csv")==raw_hash
    historical=load_historical("stage2_main","neural_paced_ch64_s1_w1_n256_full_rep1_sequential")
    historical_ev=get_evidence(f"ev1:stage2:{historical.run_id}:mean_response_ms")
    legacy=load_historical("midterm_corrected","sequential_ch64_speed1_rep1")
    try:
        compare_experiments([a,legacy])
    except ExperimentError as error:
        rejected=error.to_dict()
    else:
        raise AssertionError("Incompatible legacy comparison was accepted")
    report={"status":"passed","configurations":cli,"comparison":comparison,
            "new_evidence":evidence,"historical_stage2_evidence":historical_ev,
            "legacy_timing_version":legacy.timing_version,"incompatible_comparison_rejection":rejected,
            "summary_reconstruction":True,"deadline_reclassification_without_rerun":True,
            "worker_cleanup_verified":True}
    atomic_json(output/"report.json",report)
    print(json.dumps({"status":"passed","report":str(output/"report.json"),
        "experiments":[{"experiment_id":r["experiment_id"],"mean_response_ms":r["mean_response_ms"],
                        "p99_response_ms":r["mean_of_run_p99_ms"],"batches":r["validated_output_records"],
                        "miss_rate_5ms_pct":r["deadline_miss_rate_pct"]} for r in cli],
        "input_sha256":a.manifest["dataset"]["input_sha256"],"outputs_equal":True},indent=2))


if __name__=="__main__":
    main()
