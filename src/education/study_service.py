"""Shared engine owner and study leases; no new worker infrastructure."""
import time
from pathlib import Path
import streamlit as st
from src.experiments import LocalJobRunner,ExperimentError
from src.experiments.storage import DEFAULT_STORE,DEFAULT_DATA
from src.studies import StudyCoordinator,cancel_study,get_study_status
from src.studies.manager import DEFAULT_STUDIES
from .service import RunnerService

class StudyService(RunnerService):
    def __init__(self,store=DEFAULT_STORE,data_dir=DEFAULT_DATA,study_store=DEFAULT_STUDIES,lease_seconds=90):
        self.study_store=Path(study_store)
        self.managed={}
        super().__init__(store,data_dir,lease_seconds)

    def _coordinator(self):
        if self.stop.is_set():raise ExperimentError("runner_closed","The local study service is closed")
        if self.runner is None:self.runner=LocalJobRunner(store=self.store,data_dir=self.data_dir)
        return StudyCoordinator(self.runner,study_store=self.study_store,window=1)

    def create(self,owner,spec):
        with self.lock:
            self.heartbeat(owner)
            identifier=self._coordinator().create(spec)
            self.managed[identifier]=owner
            return identifier

    def register(self,owner,identifier):
        with self.lock:
            get_study_status(identifier,study_store=self.study_store)
            self.heartbeat(owner)
            if identifier in self.managed and self.managed[identifier]!=owner:
                raise ExperimentError("study_busy","This study is already managed by another active session")
            self.managed[identifier]=owner

    def tick(self,owner):
        with self.lock:
            self.heartbeat(owner)
            # Complete one study at a time globally, including across page navigation.
            for identifier,assigned in list(self.managed.items()):
                state=get_study_status(identifier,study_store=self.study_store)
                if state["state"] in ("completed","failed","cancelled","incomplete"):continue
                state=self._coordinator().advance(identifier)
                client=self.clients.get(assigned)
                if client is not None:
                    client["jobs"]=list(dict.fromkeys(client["jobs"]+[c["experiment_id"] for c in state["children"].values() if c["state"]!="planned"]))
                return state
            return None

    def cancel_study(self,owner,identifier):
        with self.lock:
            if self.managed.get(identifier)!=owner:raise ExperimentError("unknown_session_job","This session does not own that study")
            return cancel_study(identifier,study_store=self.study_store)

    def expire(self,now=None):
        now=time.monotonic() if now is None else now
        with self.lock:
            stale={owner for owner,item in self.clients.items() if now-item["seen"]>self.lease_seconds}
            for identifier,owner in list(self.managed.items()):
                if owner in stale:
                    cancel_study(identifier,study_store=self.study_store)
                    del self.managed[identifier]
            super().expire(now)

@st.cache_resource(show_spinner=False)
def get_study_service():
    return StudyService()
