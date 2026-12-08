"""Small recorded-data study integration check. Never reruns the Stage 2 grid."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from datetime import datetime,timezone
import json
import time
import uuid

from src.studies import StudySpec,StudyCoordinator,load_study,get_study_status
from src.experiments import LocalJobRunner,get_evidence,load_experiment
from src.experiments.storage import atomic_json,digest


def main():
    output=ROOT/"results/redesign_step1_validation"/("real_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"_"+uuid.uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    reports=[]
    with LocalJobRunner(store=output/"experiments") as runner:
        coordinator=StudyCoordinator(runner,study_store=output/"studies",window=4)
        for spec in (StudySpec("arrival",repetitions=2,batches=8),
                     StudySpec("architecture",repetitions=2,batches=8)):
            identifier=coordinator.create(spec,prediction="Uncertain; bounded real-data integration check")
            trace=[]
            timeout=time.monotonic()+60
            while True:
                state=coordinator.advance(identifier)
                trace.append({k:state[k] for k in ("state","counts","completed_conditions","total_conditions")})
                assert state["counts"]["running"]+state["counts"]["queued"]<=4
                if state["state"] in ("completed","failed","cancelled","incomplete"):break
                assert time.monotonic()<timeout
                # Reconstruct only the coordinator, reusing the SAME engine owner.
                coordinator=StudyCoordinator(runner,study_store=output/"studies",window=4)
                time.sleep(.04)
            assert state["state"]=="completed",state["error"]
            result=load_study(identifier,study_store=output/"studies")
            ids=[row["experiment_id"] for row in result["rows"]]
            assert len(set(ids))==result["coverage"]["jobs"]
            evidence=[get_evidence(f"ev1:new:{i}:mean_response_ms",store=runner.store) for i in ids]
            assert all(e["validation_status"]=="newly_executed_validated" for e in evidence)
            first=load_experiment(ids[0],store=runner.store)
            before=digest(first.path/"metrics.csv")
            view=load_experiment(ids[0],store=runner.store,deadline_ms=150)
            assert view.summary["selected_deadline_ms"]==150 and digest(first.path/"metrics.csv")==before
            atomic_json(output/(spec.kind+"_progress.json"),trace)
            reports.append({"kind":spec.kind,"study_id":identifier,"experiment_ids":ids,
                            "coverage":result["coverage"],"conditions":result["conditions"],
                            "evidence":evidence,"deadline_view_without_execution":True})
    # Result restoration works after closing the process owner.
    for report in reports:
        restored=load_study(report["study_id"],study_store=output/"studies")
        assert restored["coverage"]==report["coverage"]
    atomic_json(output/"report.json",{"status":"passed","input":"actual recorded Allen LFP, not a test fixture",
        "machine_load_controlled":False,"purpose":"functional integration, not replacement benchmark evidence",
        "studies":reports})
    print(json.dumps({"status":"passed","report":str(output/"report.json"),
                      "studies":[{"kind":r["kind"],"study_id":r["study_id"],"coverage":r["coverage"]} for r in reports]},indent=2))


if __name__=="__main__":main()
