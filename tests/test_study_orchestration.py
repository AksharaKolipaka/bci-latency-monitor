import shutil
import time
import uuid
from pathlib import Path
import pytest

from src.studies import (StudySpec, StudyCoordinator, get_study_status, load_study,
                        list_studies, cancel_study)
from src.experiments import ExperimentConfig,ExperimentError,LocalJobRunner
from src.experiments.storage import allocate,atomic_json,read_json,set_status,cancel_job


class HeldRunner:
    """Explicit orchestration fake; never produces scientific measurements."""
    def __init__(self,store,data_dir):
        self.store=store;self.data_dir=data_dir;self.admitted=[];self.full=False
    def submit(self,config,*,experiment_id=None):
        if self.full:raise ExperimentError("queue_full","Test queue pressure")
        i,path=allocate(self.store,experiment_id=experiment_id)
        atomic_json(path/"config.json",config)
        set_status(path,"queued")
        self.admitted.append(i)
        return i


def test_bounded_idempotent_admission_and_cancellation(tmp_path,engine_data):
    runner=HeldRunner(tmp_path/"runs",engine_data)
    coordinator=StudyCoordinator(runner,study_store=tmp_path/"studies",window=4)
    study=coordinator.create(StudySpec("overhead",investigation="compute"))
    state=coordinator.advance(study)
    assert len(runner.admitted)==4 and state["total_jobs"]==80
    assert coordinator.advance(study)["counts"]["queued"]==4 and len(runner.admitted)==4
    assert cancel_study(study,study_store=coordinator.study_store)["accepted"]
    assert coordinator.advance(study)["state"]=="cancelled"
    assert len(runner.admitted)==4
    for i in runner.admitted:assert (runner.store/i/"cancel.request.json").exists()
    assert "prediction" not in list_studies(study_store=coordinator.study_store)[0]
    with pytest.raises(ExperimentError):load_study(study,study_store=coordinator.study_store)


def test_queue_pressure_waits_without_duplicate_ids(tmp_path,engine_data):
    runner=HeldRunner(tmp_path/"runs",engine_data)
    runner.full=True
    coordinator=StudyCoordinator(runner,study_store=tmp_path/"studies",window=4)
    study=coordinator.create(StudySpec("arrival",repetitions=1,batches=4))
    first=coordinator.advance(study)
    ids=[c["experiment_id"] for c in first["children"].values()]
    assert not runner.admitted and first["counts"]["planned"]==2
    runner.full=False
    assert coordinator.advance(study)["counts"]["queued"]==2
    assert runner.admitted==ids


def test_failure_stops_future_admission(tmp_path,engine_data):
    runner=HeldRunner(tmp_path/"runs",engine_data)
    coordinator=StudyCoordinator(runner,study_store=tmp_path/"studies",window=1)
    study=coordinator.create(StudySpec("channels",repetitions=1,batches=4))
    coordinator.advance(study)
    set_status(runner.store/runner.admitted[0],"failed",error={"code":"fixture_failure"})
    assert coordinator.advance(study)["state"]=="failed"
    assert len(runner.admitted)==1


def test_reserved_id_recovers_after_admission_before_study_save(tmp_path,engine_data):
    runner=HeldRunner(tmp_path/"runs",engine_data)
    coordinator=StudyCoordinator(runner,study_store=tmp_path/"studies",window=1)
    study=coordinator.create(StudySpec("arrival",repetitions=1,batches=4))
    path=coordinator.study_store/study
    metadata=read_json(path/"study.json");plan=read_json(path/"plan.json")
    child=metadata["children"][plan["cells"][0]["cell_id"]]
    child["state"]="admitting"
    atomic_json(path/"study.json",metadata)
    # Model the crash window: engine has accepted the pre-reserved ID.
    runner.submit(plan["cells"][0]["config"],experiment_id=child["experiment_id"])
    recovered=StudyCoordinator(runner,study_store=coordinator.study_store,window=1)
    assert recovered.advance(study)["counts"]["queued"]==1 and len(runner.admitted)==1


def test_partial_allocation_is_incomplete_not_retried(tmp_path,engine_data):
    runner=HeldRunner(tmp_path/"runs",engine_data)
    coordinator=StudyCoordinator(runner,study_store=tmp_path/"studies")
    study=coordinator.create(StudySpec("arrival",repetitions=1,batches=4))
    metadata=read_json(coordinator.study_store/study/"study.json")
    child=next(iter(metadata["children"].values()))
    allocate(runner.store,experiment_id=child["experiment_id"])  # no status/config commit
    assert coordinator.advance(study)["state"]=="incomplete"
    assert not runner.admitted


def test_plan_tampering_and_wrong_store_rejected(tmp_path,engine_data):
    runner=HeldRunner(tmp_path/"runs",engine_data)
    coordinator=StudyCoordinator(runner,study_store=tmp_path/"studies")
    study=coordinator.create(StudySpec("arrival",repetitions=1,batches=4))
    other=StudyCoordinator(HeldRunner(tmp_path/"other",engine_data),study_store=coordinator.study_store)
    with pytest.raises(ExperimentError):other.advance(study)
    path=coordinator.study_store/study/"plan.json"
    content=read_json(path);content["cells"].pop();atomic_json(path,content)
    with pytest.raises(ExperimentError):coordinator.advance(study)


def drain(coordinator,study,timeout=40):
    deadline=time.monotonic()+timeout
    while True:
        status=coordinator.advance(study)
        if status["state"] in ("completed","failed","cancelled","incomplete"):return status
        assert time.monotonic()<deadline
        time.sleep(.03)


def test_real_engine_study_readback_recovery_and_repeat_variation(tmp_path,engine_data):
    # Labeled synthetic TEST FIXTURE; reported real-data demonstration is separate.
    store=tmp_path/"runs";studies=tmp_path/"studies"
    with LocalJobRunner(store=store,data_dir=engine_data) as runner:
        coordinator=StudyCoordinator(runner,study_store=studies,window=1)
        study=coordinator.create(StudySpec("architecture",repetitions=2,batches=4,include_unpaced=False))
        status=drain(coordinator,study)
        assert status["state"]=="completed",status["error"]
        assert len({c["experiment_id"] for c in status["children"].values()})==4
    # No runner needed for complete saved readback.
    result=load_study(study,study_store=studies)
    assert result["coverage"]=={"complete":True,"conditions":2,"jobs":4,"repetitions":2}
    for condition in result["conditions"]:
        metric=condition["metrics"]["p99_response_ms"]
        assert metric["n"]==2 and metric["sample_sd"] is not None
        assert metric["aggregation"]=="mean_of_run_P99s_not_pooled"
    assert all(r["record"]["channel_type"]=="real" for r in result["rows"])  # fixture shape, not reported scientific data
    assert not cancel_study(study,study_store=studies)["accepted"]
    first=result["rows"][0]["experiment_id"]
    with (store/first/"metrics.csv").open("a") as f:f.write("corrupt test fixture")
    with pytest.raises(ExperimentError):load_study(study,study_store=studies)


def test_reserved_engine_id_is_optional_and_immutable(tmp_path,engine_data):
    identifier="exp_"+uuid.uuid4().hex
    with LocalJobRunner(store=tmp_path,data_dir=engine_data) as runner:
        assert runner.submit(ExperimentConfig(batches=2),experiment_id=identifier)==identifier
        assert runner.wait(identifier,timeout=15)["state"]=="completed"
        with pytest.raises(ExperimentError):runner.submit(ExperimentConfig(batches=2),experiment_id=identifier)


def test_active_study_cancellation_reaches_existing_engine(tmp_path,engine_data):
    with LocalJobRunner(store=tmp_path/"runs",data_dir=engine_data) as runner:
        coordinator=StudyCoordinator(runner,study_store=tmp_path/"studies",window=1)
        study=coordinator.create(StudySpec("channels",repetitions=1,batches=600))
        state=coordinator.advance(study)
        first=next(c["experiment_id"] for c in state["children"].values() if c["state"]=="queued")
        deadline=time.monotonic()+15
        while not (runner.store/first/"progress.json").exists():
            assert time.monotonic()<deadline
            time.sleep(.02)
        assert cancel_study(study,study_store=coordinator.study_store)["accepted"]
        assert runner.wait(first,timeout=10)["state"]=="cancelled"
        assert coordinator.advance(study)["state"]=="cancelled"
        assert sum((runner.store/c["experiment_id"]).exists() for c in state["children"].values())==1


def test_saved_cancellation_intent_is_replayed_after_crash(tmp_path,engine_data):
    runner=HeldRunner(tmp_path/"runs",engine_data)
    coordinator=StudyCoordinator(runner,study_store=tmp_path/"studies",window=1)
    study=coordinator.create(StudySpec("channels",repetitions=1,batches=4))
    coordinator.advance(study)
    path=coordinator.study_store/study
    metadata=read_json(path/"study.json")
    metadata.update(state="cancelled",cancel_requested=True)
    atomic_json(path/"study.json",metadata)  # crash before child cancellation request
    identifier=runner.admitted[0]
    assert not (runner.store/identifier/"cancel.request.json").exists()
    assert coordinator.advance(study)["state"]=="cancelled"
    assert (runner.store/identifier/"cancel.request.json").exists()
    assert not cancel_study(study,study_store=coordinator.study_store)["accepted"]
    assert len(runner.admitted)==1


def test_changed_planned_dataset_is_rejected_before_admission(tmp_path,engine_data):
    data=tmp_path/"data"
    shutil.copytree(engine_data,data)
    runner=HeldRunner(tmp_path/"runs",data)
    coordinator=StudyCoordinator(runner,study_store=tmp_path/"studies")
    study=coordinator.create(StudySpec("arrival",repetitions=1,batches=4))
    with (data/"neural_data.npy").open("ab") as file:file.write(b"changed test fixture")
    state=coordinator.advance(study)
    assert state["state"]=="failed" and state["error"]["code"]=="dataset_changed"
    assert not runner.admitted
