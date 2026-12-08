"""Local NeuroLab engine CLI; no shell interpolation or UI dependency."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import argparse
import json

from src.experiments import (ExperimentConfig,ExperimentError,run_experiment,
    load_experiment,list_experiments,get_job_status,cancel_job,get_evidence)
from src.experiments.storage import DEFAULT_DATA, DEFAULT_STORE


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    # Preserve the requested simple --architecture ... invocation as a run command.
    commands={"run","list","inspect","status","cancel","evidence"}
    if not argv or argv[0] not in commands:
        argv.insert(0,"run")
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    run=sub.add_parser("run")
    run.add_argument("--data-dir",type=Path,default=DEFAULT_DATA,help="Local directory containing neural_data.npy and metadata.json")
    run.add_argument("--architecture",choices=["sequential","multiprocessing"],default="sequential")
    run.add_argument("--channels",type=int,default=64)
    run.add_argument("--synthetic-channels",action="store_true")
    run.add_argument("--workload",choices=["neural","passthrough","payload"],default="neural")
    run.add_argument("--mode",choices=["paced","unpaced"],default="paced")
    run.add_argument("--replay-speed",type=float,default=1)
    run.add_argument("--deadline-ms",type=float,default=5)
    batch=run.add_mutually_exclusive_group()
    batch.add_argument("--batch-ms",type=float)
    batch.add_argument("--batch-samples",type=int)
    amount=run.add_mutually_exclusive_group()
    amount.add_argument("--duration",type=float,dest="duration_seconds")
    amount.add_argument("--batches",type=int)
    run.add_argument("--repetitions",type=int,default=1)
    run.add_argument("--seed",type=int,default=42)
    run.add_argument("--dataset-source",default="allen_local")
    run.add_argument("--queue-capacity",type=int)
    run.add_argument("--work-factor",type=int,default=1)
    run.add_argument("--wall-timeout-seconds",type=float,default=30)
    for command in ("list","inspect","status","cancel","evidence"):
        p=sub.add_parser(command)
        if command!="list":
            p.add_argument("identifier")
        if command=="inspect":
            p.add_argument("--deadline-ms",type=float)
    for p in sub.choices.values():
        p.add_argument("--store",type=Path,default=DEFAULT_STORE,help="Trusted local result-store directory")
    args=vars(parser.parse_args(argv))
    command=args.pop("command")
    store=args.pop("store")
    try:
        if command=="run":
            data_dir=args.pop("data_dir")
            result=run_experiment(ExperimentConfig(**args),store=store,data_dir=data_dir)
            response={"experiment_id":result.experiment_id,"effective":result.effective,
                "result_directory":str(result.path),"outcome":"completed",
                "mean_response_ms":result.summary["across_repetitions"]["mean_response_ms"]["mean"],
                "mean_of_run_p99_ms":result.summary["across_repetitions"]["p99_response_ms"]["mean"],
                "selected_deadline_ms":result.summary["selected_deadline_ms"],
                "deadline_miss_rate_pct":result.summary["selected_miss_rate_pct"],
                "validated_output_records":result.validation["collected"],"manifest":str(result.path/"manifest.json"),
                "evidence_id":f"ev1:new:{result.experiment_id}:mean_response_ms"}
        elif command=="list":
            response=list_experiments(store=store)
        elif command=="inspect":
            r=load_experiment(args["identifier"],store=store,deadline_ms=args.get("deadline_ms"))
            response={"experiment_id":r.experiment_id,"config":r.config,"effective":r.effective,
                      "summary":r.summary,"validation":r.validation,"manifest":str(r.path/"manifest.json")}
        elif command=="status":
            response=get_job_status(args["identifier"],store=store)
        elif command=="cancel":
            response=cancel_job(args["identifier"],store=store)
        else:
            response=get_evidence(args["identifier"],store=store)
        print(json.dumps(response,indent=2,allow_nan=False))
        return 0
    except ExperimentError as exc:
        print(json.dumps({"error":exc.to_dict()},indent=2),file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
