import os
import shutil
import time

import pytest

from src.experiments import ExperimentConfig,ExperimentError,LocalJobRunner,load_experiment
from src.experiments.storage import read_json,allocate,atomic_json,set_status,cancel_job


def wait_for(path,seconds=15):
    end=time.monotonic()+seconds
    while not path.exists():
        if time.monotonic()>end: pytest.fail("Expected worker progress was not published")
        time.sleep(.02)


def test_running_and_queued_cancellation_and_cleanup(tmp_path,engine_data):
    with LocalJobRunner(store=tmp_path,data_dir=engine_data,max_queued=1) as runner:
        first=runner.submit(ExperimentConfig(architecture="multiprocessing",batches=600))
        wait_for(tmp_path/first/"progress.json")
        worker_pids=read_json(tmp_path/first/"progress.json")["worker_pids"]
        assert len(worker_pids)==3
        second=runner.submit(ExperimentConfig(batches=4))
        with pytest.raises(ExperimentError) as error:
            runner.submit(ExperimentConfig(batches=4))
        assert error.value.code=="queue_full"
        assert runner.cancel(second)["accepted"]
        assert runner.cancel(first)["accepted"]
        assert runner.wait(first,timeout=10)["state"]=="cancelled"
        assert runner.wait(second,timeout=10)["state"]=="cancelled"
        assert not (tmp_path/second/"process.json").exists()
    info=read_json(tmp_path/first/"process.json")
    assert info["cleanup_verified"]
    for pid in worker_pids:
        with pytest.raises(ProcessLookupError): os.kill(pid,0)
    with pytest.raises(ExperimentError): load_experiment(first,store=tmp_path)


def test_timeout_is_failed_and_cannot_expose_measurements(tmp_path,engine_data):
    with LocalJobRunner(store=tmp_path,data_dir=engine_data) as runner:
        experiment_id=runner.submit(ExperimentConfig(batches=600,wall_timeout_seconds=.05))
        status=runner.wait(experiment_id,timeout=10)
        assert status["state"]=="failed" and status["error"]["code"]=="timeout"
    assert read_json(tmp_path/experiment_id/"process.json")["cleanup_verified"]
    with pytest.raises(ExperimentError): load_experiment(experiment_id,store=tmp_path)


def test_failure_propagates_when_dataset_changes_after_queueing(tmp_path,engine_data):
    data=tmp_path/"data"
    shutil.copytree(engine_data,data)
    store=tmp_path/"results"
    with LocalJobRunner(store=store,data_dir=data) as runner:
        first=runner.submit(ExperimentConfig(batches=600))
        wait_for(store/first/"progress.json")
        second=runner.submit(ExperimentConfig(batches=4))
        with (data/"neural_data.npy").open("ab") as file: file.write(b"changed fixture")
        runner.cancel(first)
        runner.wait(first,timeout=10)
        failed=runner.wait(second,timeout=15)
        assert failed["state"]=="failed"
        assert failed["error"]["code"]=="dataset_changed"
        assert (store/second/"error.json").exists()


def test_store_ownership_close_and_stale_recovery(tmp_path,engine_data):
    experiment_id,path=allocate(tmp_path)
    set_status(path,"queued")
    with LocalJobRunner(store=tmp_path,data_dir=engine_data) as runner:
        assert runner.status(experiment_id)["state"]=="failed"
        assert runner.status(experiment_id)["error"]["code"]=="interrupted_supervisor"
        with pytest.raises(ExperimentError) as error:
            LocalJobRunner(store=tmp_path,data_dir=engine_data)
        assert error.value.code=="runner_busy"
    with pytest.raises(ExperimentError) as error:
        runner.submit(ExperimentConfig())
    assert error.value.code=="runner_closed"


def test_cancellation_wins_before_terminal_commit(tmp_path):
    experiment_id,path=allocate(tmp_path)
    set_status(path,"queued")
    set_status(path,"running")
    assert cancel_job(experiment_id,store=tmp_path)["accepted"]
    assert set_status(path,"completed")["state"]=="cancelled"
    assert not cancel_job(experiment_id,store=tmp_path)["accepted"]


def test_cleanup_does_not_mask_timeout_for_already_exited_group(monkeypatch):
    import signal
    from types import SimpleNamespace
    from src.experiments.jobs import terminate_group
    import src.experiments.jobs as jobs
    def gone_group(pid,sig):
        if sig==signal.SIGKILL: raise PermissionError("already exited")
        if sig==0: raise ProcessLookupError()
    monkeypatch.setattr(jobs.os,"killpg",gone_group)
    monkeypatch.setattr(jobs.time,"sleep",lambda _:None)
    terminate_group(SimpleNamespace(pid=12345,poll=lambda:0,wait=lambda timeout:0))
    def still_alive(pid,sig):
        if sig: raise PermissionError("actual permission failure")
    monkeypatch.setattr(jobs.os,"killpg",still_alive)
    with pytest.raises(PermissionError):
        terminate_group(SimpleNamespace(pid=12345,poll=lambda:0,wait=lambda timeout:0))


def test_unverified_cleanup_stops_new_admission(tmp_path,engine_data,monkeypatch):
    with LocalJobRunner(store=tmp_path,data_dir=engine_data) as runner:
        def unconfirmed(path):
            atomic_json(path/"process.json",{"cleanup_verified":False})
            raise ExperimentError("cleanup_failed","Intentional fixture: no cleanup receipt")
        monkeypatch.setattr(runner,"_execute",unconfirmed)
        experiment_id=runner.submit(ExperimentConfig(batches=4))
        assert runner.wait(experiment_id,timeout=10)["state"]=="failed"
        with pytest.raises(ExperimentError) as error:
            runner.submit(ExperimentConfig(batches=4))
        assert error.value.code=="runner_failed"
