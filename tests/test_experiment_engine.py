from dataclasses import replace
import json
import subprocess
import sys

import pytest

from src.experiments import (ExperimentConfig,run_experiment,load_experiment,
                            compare_experiments,get_evidence)
from src.experiments.storage import TIMING


@pytest.fixture(scope="module")
def paired_results(tmp_path_factory,engine_data):
    store=tmp_path_factory.mktemp("paired-engine")
    c=ExperimentConfig(channels=64,batches=12,mode="unpaced",repetitions=2)
    a=run_experiment(c,store=store,data_dir=engine_data)
    b=run_experiment(replace(c,architecture="multiprocessing",queue_capacity=2),store=store,data_dir=engine_data)
    return store,a,b


def test_actual_backends_preserve_common_endpoint_and_outputs(paired_results):
    store,a,b=paired_results
    assert a.outputs==b.outputs
    comparison=compare_experiments([a.experiment_id,b.experiment_id],store=store)
    assert comparison["compatible"] and comparison["outputs_equal"]
    for r in (a,b):
        assert r.manifest["timing_version"]==TIMING
        assert r.validation["collected"]==24
        assert set(r.metrics["repeat"])=={1,2}
        assert (r.metrics.collector_received_ns>=r.metrics.output_end_ns).all()
        assert r.summary["throughput_kind"]=="unpaced_finite_workload_throughput"


def test_deadline_reclassification_and_evidence(paired_results):
    store,a,b=paired_results
    before=(a.path/"metrics.csv").read_bytes()
    view=load_experiment(a.experiment_id,store=store,deadline_ms=150)
    assert view.summary["selected_deadline_ms"]==150
    assert (a.path/"metrics.csv").read_bytes()==before
    ev=get_evidence(f"ev1:new:{a.experiment_id}:p99_response_ms",store=store)
    assert ev["units"]=="ms" and ev["timing_version"]==TIMING
    assert ev["aggregation"]=="mean_of_run_summaries"
    assert ev["value"]==a.summary["across_repetitions"]["p99_response_ms"]["mean"]


@pytest.mark.parametrize("workload",["passthrough","payload"])
def test_new_control_jobs(workload,engine_data,tmp_path):
    result=run_experiment(ExperimentConfig(channels=256,synthetic_channels=True,batch_samples=8,
        batches=6,workload=workload,mode="unpaced",architecture="multiprocessing",queue_capacity=1),
        store=tmp_path,data_dir=engine_data)
    assert result.validation["output_equivalence"]["verified"]
    assert result.manifest["dataset"]["synthetic_channels"]
    if workload=="payload":
        assert all(o["payload_bytes"]==256*8*4 for o in result.outputs)


def test_cli_run_list_inspect_and_structured_error(tmp_path,engine_data):
    base=[sys.executable,"scripts/run_experiment.py"]
    p=subprocess.run(base+["--channels","64","--batches","4","--store",str(tmp_path),"--data-dir",str(engine_data)],capture_output=True,text=True,timeout=30)
    assert p.returncode==0,p.stderr
    info=json.loads(p.stdout)
    assert info["validated_output_records"]==4 and info["outcome"]=="completed"
    for command in (["list"],["inspect",info["experiment_id"],"--deadline-ms","150"],
                    ["evidence",info["evidence_id"]]):
        p=subprocess.run(base+command+["--store",str(tmp_path)],capture_output=True,text=True,timeout=15)
        assert p.returncode==0,p.stderr
        json.loads(p.stdout)
    p=subprocess.run(base+["--channels","2048","--store",str(tmp_path),"--data-dir",str(engine_data)],capture_output=True,text=True,timeout=15)
    assert p.returncode==2
    assert json.loads(p.stderr)["error"]["code"]=="invalid_config"
