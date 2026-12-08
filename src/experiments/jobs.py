"""One local supervisor per store, one active subprocess, at most four queued jobs."""
import fcntl
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback

from .config import validate_config
from .errors import ExperimentError
from .storage import (DEFAULT_DATA,DEFAULT_STORE,ROOT,TERMINAL,allocate,atomic_json,
                      cancel_job,get_job_status,job_path,read_json,set_status)


def terminate_group(process):
    for sig in (signal.SIGTERM,signal.SIGKILL):
        try:
            os.killpg(process.pid,sig)
        except ProcessLookupError:
            pass
        except PermissionError:
            # On this host a second signal after group exit can report EPERM.
            # Ignore only when signal-0 independently confirms the group is gone.
            if _group_exists(process.pid):
                raise
        if sig==signal.SIGTERM:
            # Give descendants a grace interval even if the leader exits immediately.
            time.sleep(.2)
            # Reap an exited leader before signalling again: a zombie-only group
            # can still appear to exist while rejecting further signals on macOS.
            process.poll()
    process.wait(timeout=3)


def _group_exists(group):
    try:
        os.killpg(group,0)
        return True
    except ProcessLookupError:
        return False


class LocalJobRunner:
    def __init__(self, *, store=DEFAULT_STORE, data_dir=DEFAULT_DATA, max_queued=4):
        if type(max_queued) is not int or not 1<=max_queued<=4:
            raise ExperimentError("invalid_limit","Queue capacity must be 1–4")
        self.store=Path(store).resolve()
        self.data_dir=Path(data_dir).resolve()
        self.store.mkdir(parents=True,exist_ok=True)
        self.owner=(self.store/"runner.lock").open("a")
        try:
            fcntl.flock(self.owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.owner.close()
            raise ExperimentError("runner_busy","Another supervisor already owns this result store") from exc
        self.tasks=queue.Queue(maxsize=max_queued)
        self.lock=threading.Lock()
        self.closed=threading.Event()
        self.faulted=False
        self.pending=set()
        try:
            self._recover()
        except BaseException:
            self.owner.close()
            raise
        self.thread=threading.Thread(target=self._supervise,name="NeuroLabSupervisor",daemon=True)
        self.thread.start()

    def _recover(self):
        for path in self.store.glob("exp_*"):
            if not (path/"status.json").is_file():
                continue
            process_info=read_json(path/"process.json") if (path/"process.json").exists() else None
            if process_info and not process_info.get("cleanup_verified",False) and _group_exists(process_info["pgid"]):
                raise ExperimentError("orphaned_job","Previous process group is still alive; its own watchdog bounds it. Retry after it exits.",{"experiment_id":path.name})
            status=get_job_status(path.name,store=self.store)
            if status["state"] not in TERMINAL:
                set_status(path,"failed",partial_results=(path/"metrics.csv").exists(),error={"code":"interrupted_supervisor",
                    "message":"Previous supervisor ended before completion","details":{}})

    def submit(self, config, *, experiment_id=None):
        validated=validate_config(config,data_dir=self.data_dir)
        with self.lock:
            if self.closed.is_set():
                raise ExperimentError("runner_closed","Runner has been closed")
            if self.faulted:
                raise ExperimentError("runner_failed","Cleanup was not confirmed; close this supervisor before retrying")
            if self.tasks.full():
                raise ExperimentError("queue_full","Local waiting queue is full")
            experiment_id,path=allocate(self.store,experiment_id=experiment_id)
            atomic_json(path/"config.json",validated.config.to_dict())
            atomic_json(path/"effective.json",validated.effective)
            atomic_json(path/"dataset.json",validated.dataset)
            atomic_json(path/"backend.json",{"data_dir":str(self.data_dir)})
            set_status(path,"queued",runner_pid=os.getpid(),partial_results=False,validation_status="not_validated")
            self.pending.add(experiment_id)
            self.tasks.put_nowait(experiment_id)
            return experiment_id

    def _supervise(self):
        while not self.closed.is_set() or not self.tasks.empty():
            try:
                experiment_id=self.tasks.get(timeout=.05)
            except queue.Empty:
                continue
            path=job_path(experiment_id,self.store)
            try:
                self._execute(path)
            except BaseException as exc:
                (path/"supervisor_traceback.log").write_text(traceback.format_exc())
                if get_job_status(experiment_id,store=self.store)["state"] not in TERMINAL:
                    error=exc.to_dict() if isinstance(exc,ExperimentError) else {"code":"supervisor_error","message":str(exc),"details":{}}
                    set_status(path,"failed",error=error,partial_results=(path/"metrics.csv").exists(),validation_status="not_validated")
                receipt=read_json(path/"process.json") if (path/"process.json").exists() else None
                if receipt and not receipt.get("cleanup_verified",False):
                    # Never launch the next job while an earlier process group is unaccounted for.
                    with self.lock:
                        self.faulted=True
                        for queued_id in self.pending-{experiment_id}:
                            cancel_job(queued_id,store=self.store)
            finally:
                with self.lock:
                    self.pending.discard(experiment_id)
                self.tasks.task_done()

    def _execute(self,path):
        if (path/"cancel.request.json").exists():
            set_status(path,"cancelled",partial_results=False,error={"code":"cancelled","message":"Cancelled before execution","details":{}})
            return
        state=set_status(path,"running")
        if state["state"]=="cancelled":
            return
        config=read_json(path/"config.json")
        process=None
        reason=None
        outcome=None
        started=time.monotonic()
        try:
            with (path/"worker.log").open("w") as log:
                process=subprocess.Popen([sys.executable,"-m","src.experiments.worker",str(path)],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                atomic_json(path/"process.json",{"pid":process.pid,"pgid":process.pid,"cleanup_verified":False})
                while process.poll() is None:
                    if (path/"cancel.request.json").exists():
                        reason={"code":"cancelled","message":"Cancellation requested","details":{}}
                        break
                    if time.monotonic()-started>=config["wall_timeout_seconds"]:
                        reason={"code":"timeout","message":"Job exceeded its wall-clock limit","details":{}}
                        break
                    time.sleep(.02)
                if reason or process.returncode!=0:
                    terminate_group(process)
                    if reason is None:
                        reason=read_json(path/"error.json") if (path/"error.json").exists() else {
                            "code":"worker_failed","message":"Worker process exited without validated results","details":{"returncode":process.returncode}}
                    outcome=("cancelled" if reason["code"]=="cancelled" else "failed",
                             {"error":reason,"partial_results":(path/"metrics.csv").exists(),"validation_status":"not_validated"})
                else:
                    from .results import _load_experiment
                    if not read_json(path/"worker_done.json").get("success"):
                        raise ExperimentError("invalid_results","Worker did not commit successful results")
                    _load_experiment(path.name,store=self.store,precommit=True)
                    outcome=("completed",{"partial_results":False,"validation_status":"passed",
                                          "returncode":process.returncode})
        finally:
            if process is not None:
                if process.poll() is None:
                    terminate_group(process)
                # Successful Pipeline contexts join all stage workers before subprocess exit.
                if _group_exists(process.pid):
                    terminate_group(process)
                atomic_json(path/"process.json",{"pid":process.pid,"pgid":process.pid,"returncode":process.returncode,
                            "cleanup_verified":not _group_exists(process.pid)})
        if outcome:
            set_status(path,outcome[0],**outcome[1])

    def status(self,experiment_id):
        return get_job_status(experiment_id,store=self.store)

    def cancel(self,experiment_id):
        return cancel_job(experiment_id,store=self.store)

    def wait(self,experiment_id,timeout=None):
        deadline=time.monotonic()+(timeout if timeout is not None else 610)
        while True:
            status=self.status(experiment_id)
            if status["state"] in TERMINAL:
                # Terminal state is written before the final cleanup receipt; wait for supervisor drain.
                with self.lock:
                    done=experiment_id not in self.pending
                if done:
                    return status
            if time.monotonic()>deadline:
                raise ExperimentError("wait_timeout","Wait expired; job remains managed and can be polled/cancelled")
            time.sleep(.03)

    def close(self):
        with self.lock:
            if self.closed.is_set():
                return
            self.closed.set()
            for experiment_id in self.pending:
                cancel_job(experiment_id,store=self.store)
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise ExperimentError("shutdown_timeout","Supervisor did not finish bounded cleanup; ownership lock retained")
        fcntl.flock(self.owner,fcntl.LOCK_UN)
        self.owner.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
