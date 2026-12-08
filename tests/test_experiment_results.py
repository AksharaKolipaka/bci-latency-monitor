from dataclasses import replace
import json

import pandas as pd
import pytest

from src.experiments import ExperimentError,load_experiment,run_experiment,ExperimentConfig,compare_experiments
from src.experiments.results import reconstruct_summary
from src.experiments.storage import allocate,atomic_json,read_json,set_status


@pytest.fixture
def result(tmp_path,engine_data):
    return run_experiment(ExperimentConfig(batches=5,mode="unpaced"),store=tmp_path,data_dir=engine_data)


def test_exact_summary_reconstruction(result):
    execution=read_json(result.path/"execution.json")
    rebuilt=reconstruct_summary(result.metrics,execution,5,"unpaced")
    assert rebuilt==result.summary
    assert rebuilt["runs"][0]["completion_batches_sec"]==pytest.approx(5/rebuilt["runs"][0]["elapsed_seconds"])


@pytest.mark.parametrize("kind",["missing","duplicate","deadline","nonfinite"])
def test_corrupt_records_rejected(result,kind):
    df=result.metrics.copy()
    if kind=="missing": df=df.iloc[:-1]
    if kind=="duplicate": df.loc[1,"batch_id"]=0
    if kind=="deadline": df.loc[0,"miss_5ms"]=not df.loc[0,"miss_5ms"]
    if kind=="nonfinite": df.loc[0,"response_latency_ms"]=float('nan')
    with pytest.raises(ExperimentError):
        reconstruct_summary(df,read_json(result.path/"execution.json"),5,"unpaced")


def test_checksum_and_immutable_ids(result):
    with pytest.raises(ExperimentError) as error:
        allocate(result.path.parent,result.experiment_id)
    assert error.value.code=="id_exists"
    (result.path/"metrics.csv").write_text((result.path/"metrics.csv").read_text()+"\n")
    with pytest.raises(ExperimentError,match="integrity"):
        load_experiment(result.experiment_id,store=result.path.parent)


def test_incomplete_runs_and_terminal_states(tmp_path):
    experiment_id,path=allocate(tmp_path)
    set_status(path,"queued")
    set_status(path,"failed",error={"code":"test","message":"intentional fixture"})
    with pytest.raises(ExperimentError) as error:
        load_experiment(experiment_id,store=tmp_path)
    assert error.value.code=="incomplete_experiment"
    with pytest.raises(ExperimentError,match="Cannot change"):
        set_status(path,"completed")


def test_paced_unpaced_comparisons_require_explicit_diagnostic(result):
    other=replace(result.as_record(),mode="paced",replay_speed=1)
    with pytest.raises(ExperimentError) as error:
        compare_experiments([result,other])
    assert error.value.code=="incompatible_comparison"
    report=compare_experiments([result,other],diagnostic=True)
    assert report["diagnostic"] and not report["compatible"] and not report["pooled"]


def test_deadline_equality_from_saved_boundaries():
    from experiments.runtime_measurement import derive_records
    df=derive_records([{"batch_id":i,"scheduled_ns":10,"arrival_ns":10,
        "collector_received_ns":10+duration} for i,duration in enumerate((5_000_000,150_000_000,150_000_001))],3,False)
    assert df.miss_5ms.tolist()==[False,True,True]
    assert df.miss_150ms.tolist()==[False,False,True]
