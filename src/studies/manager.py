"""Durable, cooperative admission over the existing LocalJobRunner, not a new runner."""
from pathlib import Path
import hashlib
import json
import re
import uuid

from src.experiments import ExperimentError, validate_config
from src.experiments.storage import (DEFAULT_DATA, DEFAULT_STORE, ROOT, atomic_json, now,
    read_json, digest, state_lock, job_path, get_job_status, cancel_job)
from .designs import StudySpec, cells, plan_study
from .results import validate_live

DEFAULT_STUDIES = ROOT/"results/neurolab_studies"
TERMINAL = {"completed","failed","cancelled","incomplete"}


def _path(study_id, store):
    if not isinstance(study_id,str) or not re.fullmatch(r"study_[0-9a-f]{32}",study_id):
        raise ExperimentError("invalid_study_id","Expected a study UUID")
    base=Path(store).resolve()
    path=base/study_id
    if path.is_symlink() or path.resolve().parent!=base:
        raise ExperimentError("invalid_study_id","Study must remain in its store")
    return path


def _read(path):
    metadata=read_json(path/"study.json")
    if metadata.get("schema")!="neurolab-study-state-v1" or metadata.get("study_id")!=path.name or digest(path/"plan.json")!=metadata.get("plan_sha256"):
        raise ExperimentError("invalid_study","Study plan integrity or schema failed")
    plan=read_json(path/"plan.json")
    _,expected=cells(StudySpec.from_dict(plan["spec"]))
    if [(c["cell_id"],c["condition"],c["repeat"],c["config"]) for c in plan["cells"]] != [
        (c["cell_id"],c["condition"],c["repeat"],c["config"]) for c in expected]:
        raise ExperimentError("invalid_study","Study coverage/configuration differs from its design")
    assignments=metadata["children"]
    ids=[c["experiment_id"] for c in assignments.values()]
    if set(assignments)!={c["cell_id"] for c in expected} or len(set(ids))!=len(ids):
        raise ExperimentError("invalid_study","Child assignment coverage or uniqueness failed")
    for experiment_id in ids:job_path(experiment_id,metadata["experiment_store"])
    return plan,metadata


def _save(path, metadata):
    metadata["updated_utc"]=now()
    atomic_json(path/"study.json",metadata)


def create_study(spec, *, study_store=DEFAULT_STUDIES, experiment_store=DEFAULT_STORE,
                 data_dir=DEFAULT_DATA):
    plan=plan_study(spec,data_dir=data_dir)
    study_id="study_"+uuid.uuid4().hex
    path=_path(study_id,study_store)
    path.mkdir(parents=True,exist_ok=False)
    atomic_json(path/"plan.json",plan)
    metadata={"schema":"neurolab-study-state-v1","study_id":study_id,"state":"planned",
        "created_utc":now(),"updated_utc":now(),
        "plan_sha256":digest(path/"plan.json"),"experiment_store":str(Path(experiment_store).resolve()),
        "data_dir":str(Path(data_dir).resolve()),"cancel_requested":False,"error":None,
        # Reserve immutable child IDs BEFORE engine admission; restart recovery never guesses.
        "children":{c["cell_id"]:{"experiment_id":"exp_"+uuid.uuid4().hex,"state":"planned"}
                    for c in plan["cells"]}}
    _save(path,metadata)
    return study_id


def _observe(plan, metadata):
    children={}
    for cell in plan["cells"]:
        saved=metadata["children"][cell["cell_id"]]
        experiment_id=saved["experiment_id"]
        path=job_path(experiment_id,metadata["experiment_store"])
        if path.exists():
            try:
                status=get_job_status(experiment_id,store=metadata["experiment_store"])
                if read_json(path/"config.json")!=cell["config"]:
                    raise ExperimentError("incompatible_study","Child configuration changed")
                children[cell["cell_id"]]={**saved,**{k:status[k] for k in ("state","error") if k in status}}
            except ExperimentError:
                children[cell["cell_id"]]={**saved,"state":"uncertain"}
        elif saved["state"] in ("planned","admitting","cancelled"):
            children[cell["cell_id"]]={**saved,"state":"cancelled" if metadata["cancel_requested"] else "planned"}
        else:
            children[cell["cell_id"]]={**saved,"state":"uncertain"}
    return children


def _status(plan, metadata):
    counts={s:sum(c["state"]==s for c in metadata["children"].values())
            for s in ("planned","admitting","queued","running","completed","failed","cancelled","uncertain")}
    complete_conditions=sum(all(metadata["children"][c["cell_id"]]["state"]=="completed"
        for c in plan["cells"] if c["condition"]==condition) for condition in range(plan["expected_conditions"]))
    return {"study_id":metadata["study_id"],"state":metadata["state"],"counts":counts,
            "completed_conditions":complete_conditions,"total_conditions":plan["expected_conditions"],
            "completed_jobs":counts["completed"],"total_jobs":plan["expected_jobs"],
            "complete_coverage":counts["completed"]==plan["expected_jobs"],
            "error":metadata["error"],
            "children":metadata["children"],"source":"live_engine","spec":plan["spec"],
            "measurement_validation":"Use load_study before displaying measurements"}


def get_study_status(study_id, *, study_store=DEFAULT_STUDIES):
    path=_path(study_id,study_store)
    plan,metadata=_read(path)
    metadata["children"]=_observe(plan,metadata)
    if any(c["state"]=="uncertain" for c in metadata["children"].values()):
        metadata["state"]="incomplete"
    elif metadata["state"] not in TERMINAL:
        if any(c["state"]=="failed" for c in metadata["children"].values()):
            metadata["state"]="failed"
    return _status(plan,metadata)


def list_studies(*, study_store=DEFAULT_STUDIES):
    output=[]
    for path in sorted(Path(study_store).glob("study_*")):
        if (path/"study.json").is_file():
            output.append(get_study_status(path.name,study_store=study_store))
    return output


def _cancel_unfinished(metadata):
    for child in metadata["children"].values():
        path=job_path(child["experiment_id"],metadata["experiment_store"])
        if child["state"] in ("completed","failed","cancelled"):continue
        if (path/"status.json").is_file():
            cancel_job(child["experiment_id"],store=metadata["experiment_store"])
        else:
            child["state"]="cancelled"


def cancel_study(study_id, *, study_store=DEFAULT_STUDIES):
    path=_path(study_id,study_store)
    with state_lock(path):
        plan,metadata=_read(path)
        if metadata["state"]=="cancelled":
            metadata["children"]=_observe(plan,metadata)
            _cancel_unfinished(metadata)
            _save(path,metadata)
            return {"accepted":False,**_status(plan,metadata)}
        if metadata["state"] in TERMINAL:
            return {"accepted":False,"state":metadata["state"]}
        metadata["children"]=_observe(plan,metadata)
        metadata["cancel_requested"]=True
        metadata["state"]="cancelled"
        _save(path,metadata)  # cancellation wins before any subsequent admission
        _cancel_unfinished(metadata)
        _save(path,metadata)
        return {"accepted":True,**_status(plan,metadata)}


def load_study(study_id, *, study_store=DEFAULT_STUDIES):
    """Read-only, complete coverage and child artifacts revalidated on every load."""
    path=_path(study_id,study_store)
    plan,metadata=_read(path)
    children=_observe(plan,metadata)
    if metadata["state"]!="completed" or metadata["cancel_requested"] or any(c["state"]!="completed" for c in children.values()):
        raise ExperimentError("incomplete_study","Only complete, noncancelled studies expose comparisons")
    if digest(path/"result.json")!=metadata.get("result_sha256"):
        raise ExperimentError("invalid_study","Study result checksum differs")
    rebuilt=validate_live(plan,{k:c["experiment_id"] for k,c in children.items()},study_id,
                          experiment_store=metadata["experiment_store"])
    if rebuilt!=read_json(path/"result.json"):
        raise ExperimentError("invalid_study","Saved study differs from reconstructed child results")
    return rebuilt


class StudyCoordinator:
    """Call advance on UI polling or a CLI loop. Owns no processes or job queue."""
    def __init__(self, runner, *, study_store=DEFAULT_STUDIES, window=1):
        if type(window) is not int or not 1<=window<=4:
            raise ExperimentError("invalid_limit","Study admission window must be 1–4")
        self.runner=runner
        self.study_store=Path(study_store)
        self.window=window

    def create(self, spec):
        return create_study(spec,study_store=self.study_store,experiment_store=self.runner.store,
                            data_dir=self.runner.data_dir)

    def advance(self, study_id):
        path=_path(study_id,self.study_store)
        with state_lock(path):
            plan,metadata=_read(path)
            if Path(metadata["experiment_store"])!=Path(self.runner.store).resolve() or Path(metadata["data_dir"])!=Path(self.runner.data_dir).resolve():
                raise ExperimentError("wrong_runner","Resume using the study's original engine/data store")
            metadata["children"]=_observe(plan,metadata)
            if metadata["state"] in TERMINAL:
                if metadata["cancel_requested"]:
                    # Recover a crash after cancellation intent was saved but before
                    # every existing child received its idempotent cancel request.
                    _cancel_unfinished(metadata)
                    _save(path,metadata)
                return _status(plan,metadata)
            states={c["state"] for c in metadata["children"].values()}
            if states & {"failed","cancelled","uncertain"}:
                metadata["state"]="incomplete" if "uncertain" in states else "failed"
                metadata["error"]={"code":"incomplete_children","message":"A child failed, was cancelled or has uncertain artifacts"}
                _cancel_unfinished(metadata)
            else:
                active=sum(c["state"] in ("queued","running") for c in metadata["children"].values())
                for cell in plan["cells"]:
                    child=metadata["children"][cell["cell_id"]]
                    if child["state"]!="planned" or active>=self.window:continue
                    child["state"]="admitting"
                    _save(path,metadata)
                    try:
                        if validate_config(cell["config"],data_dir=self.runner.data_dir).dataset!=plan["dataset"]:
                            raise ExperimentError("dataset_changed","Dataset changed after the study was planned")
                        returned=self.runner.submit(cell["config"],experiment_id=child["experiment_id"])
                        if returned!=child["experiment_id"]:
                            raise ExperimentError("invalid_child_id","Engine returned an unreserved ID")
                        child["state"]="queued"
                        active+=1
                    except ExperimentError as exc:
                        child["state"]="planned"
                        if exc.code=="queue_full":break  # retry the same reserved ID on a later poll
                        metadata["state"]="failed"
                        metadata["error"]=exc.to_dict()
                        _cancel_unfinished(metadata)
                        break
                    _save(path,metadata)
                if metadata["state"] not in TERMINAL:
                    metadata["state"]="running"
                    if all(c["state"]=="completed" for c in metadata["children"].values()):
                        try:
                            result=validate_live(plan,{k:c["experiment_id"] for k,c in metadata["children"].items()},
                                study_id,experiment_store=metadata["experiment_store"])
                            atomic_json(path/"result.json",result)
                            metadata["result_sha256"]=digest(path/"result.json")
                            metadata["state"]="completed"
                        except (ExperimentError,OSError,ValueError) as exc:
                            metadata["state"]="failed"
                            metadata["error"]=exc.to_dict() if isinstance(exc,ExperimentError) else {
                                "code":"study_validation_failed","message":"Completed child validation failed"}
            _save(path,metadata)
            return _status(plan,metadata)
