"""Atomic local metadata and immutable experiment directory allocation."""
from datetime import datetime, timezone
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

from .errors import ExperimentError

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE = ROOT / "results/neurolab"
DEFAULT_DATA = ROOT / "data/processed"
SCHEMA = "neurolab-result-v1"
TIMING = "runtime-study-v1"
TERMINAL = {"completed", "failed", "cancelled"}


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ExperimentError("artifact_unavailable", f"Cannot read {Path(path).name}", {"reason": str(exc)}) from exc


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def job_path(experiment_id, store=DEFAULT_STORE):
    if not isinstance(experiment_id, str) or not re.fullmatch(r"exp_[0-9a-f]{32}", experiment_id):
        raise ExperimentError("invalid_id", "Expected an allocated experiment ID")
    base = Path(store).resolve()
    path = base / experiment_id
    if path.is_symlink() or path.resolve().parent != base:
        raise ExperimentError("invalid_id", "Experiment directory must remain inside the store")
    return path


def allocate(store=DEFAULT_STORE, experiment_id=None):
    experiment_id = experiment_id or "exp_" + uuid.uuid4().hex
    path = job_path(experiment_id, store)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise ExperimentError("id_exists", "Experiment IDs are immutable and cannot be reused") from exc
    return experiment_id, path


def get_job_status(experiment_id, *, store=DEFAULT_STORE):
    return read_json(job_path(experiment_id, store) / "status.json")


@contextmanager
def state_lock(path):
    with (path/"state.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)


def set_status(path, state, **fields):
    with state_lock(path):
        return _set_status(path, state, **fields)


def _set_status(path, state, **fields):
    previous = read_json(path / "status.json") if (path / "status.json").exists() else None
    if (path/"cancel.request.json").exists() and state in ("running","completed","failed"):
        state="cancelled"
        fields["error"]={"code":"cancelled","message":"Cancellation requested","details":{}}
        fields["validation_status"]="not_validated"
        fields["partial_results"]=(path/"metrics.csv").exists() or (path/"outputs.json").exists()
    allowed = {None: {"queued"}, "queued": {"running", "failed", "cancelled"},
               "running": {"completed", "failed", "cancelled"}}
    old = previous["state"] if previous else None
    if state not in allowed.get(old, set()):
        raise ExperimentError("invalid_transition", f"Cannot change {old} to {state}")
    history = previous["history"] if previous else []
    timestamp = now()
    record = {**(previous or {}), **fields, "schema": SCHEMA, "experiment_id": path.name,
              "state": state, "updated_utc": timestamp,
              "history": history + [{"state": state, "at_utc": timestamp}]}
    atomic_json(path / "status.json", record)
    return record


def cancel_job(experiment_id, *, store=DEFAULT_STORE):
    path = job_path(experiment_id, store)
    if not path.is_dir():
        raise ExperimentError("unknown_experiment","No experiment with that ID")
    with state_lock(path):
        status = get_job_status(experiment_id, store=store)
        if status["state"] in TERMINAL:
            return {"accepted": False, "state": status["state"], "experiment_id": experiment_id}
        atomic_json(path / "cancel.request.json", {"requested_utc": now(), "experiment_id": experiment_id})
        return {"accepted": True, "state": status["state"], "experiment_id": experiment_id}
