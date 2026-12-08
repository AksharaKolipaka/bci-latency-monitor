"""Shared, lazy local owner with browser leases; no Streamlit calls from threads."""
import atexit
import threading
import time

from src.experiments import LocalJobRunner, ExperimentError, get_job_status, cancel_job
from src.experiments.storage import DEFAULT_STORE, DEFAULT_DATA


class RunnerService:
    def __init__(self, store=DEFAULT_STORE, data_dir=DEFAULT_DATA, lease_seconds=90):
        self.store, self.data_dir = store, data_dir
        self.lease_seconds = lease_seconds
        self.runner = None
        self.clients = {}
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.watcher = threading.Thread(target=self._watch, daemon=True, name="NeuroLabBrowserLease")
        self.watcher.start()
        atexit.register(self.close)

    def heartbeat(self, owner):
        with self.lock:
            item = self.clients.setdefault(owner, {"seen": time.monotonic(), "jobs": []})
            item["seen"] = time.monotonic()

    def submit(self, owner, config):
        with self.lock:
            if self.stop.is_set():
                raise ExperimentError("runner_closed", "The local runner has closed")
            self.heartbeat(owner)
            if self.runner is None:
                self.runner = LocalJobRunner(store=self.store, data_dir=self.data_dir)
            experiment_id = self.runner.submit(config)
            self.clients[owner]["jobs"].append(experiment_id)
            return experiment_id

    def status(self, experiment_id):
        return get_job_status(experiment_id, store=self.store)

    def cancel(self, owner, experiment_id):
        with self.lock:
            if experiment_id not in self.clients.get(owner, {}).get("jobs", []):
                raise ExperimentError("unknown_session_job", "This session does not own that job")
            return cancel_job(experiment_id, store=self.store)

    def expire(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            for owner in list(self.clients):
                if now - self.clients[owner]["seen"] > self.lease_seconds:
                    for experiment_id in self.clients[owner]["jobs"]:
                        cancel_job(experiment_id, store=self.store)
                    del self.clients[owner]
            if not self.clients and self.runner is not None:
                self.runner.close()
                self.runner = None

    def _watch(self):
        while not self.stop.wait(1):
            try:
                self.expire()
            except (ExperimentError, OSError):
                # UI operations surface actual errors. Never invent a completed result.
                continue

    def close(self):
        with self.lock:
            if self.stop.is_set():
                return
            self.stop.set()
            if self.runner is not None:
                self.runner.close()
                self.runner = None
        if threading.current_thread() != self.watcher:
            self.watcher.join(timeout=2)
