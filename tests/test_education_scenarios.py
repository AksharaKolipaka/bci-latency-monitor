"""The registered website content and setup map to controlled scientific designs."""
import pytest
from src.education.site_content import EXPERIMENTS,INVESTIGATIONS,STEPS
from src.education.site_state import lesson,spec_for
from src.studies import conditions
from src.experiments import ExperimentError


def test_current_experiment_registration_has_one_supported_workflow():
    assert list(EXPERIMENTS)==['arrival','channels','architecture','overhead']
    assert len(STEPS)==5 and len(INVESTIGATIONS)==3
    for item in EXPERIMENTS.values():
        assert all(item[name] for name in ('question','intro','concept','hypothesis','learn','fixed'))


@pytest.mark.parametrize('kind',EXPERIMENTS)
def test_current_setup_maps_to_validated_fixed_controls(kind):
    flow=lesson({},kind);spec,configs=conditions(spec_for(kind,flow))
    assert all(c.batch_samples==6 and c.batches==64 for c in configs)
    assert all(c.synthetic_channels==(c.channels>93) for c in configs)
    if kind=='arrival':assert {c.replay_speed for c in configs}=={1,4}
    if kind=='architecture':
        assert {c.architecture for c in configs}=={'sequential','multiprocessing'}
        assert {c.mode for c in configs}=={'paced','unpaced'}


def test_abandoned_session_cancels_only_owned_jobs_and_releases_runner(monkeypatch,tmp_path):
    import src.education.service as module
    cancelled=[]
    class FakeRunner:
        closed=False
        def __init__(self,**kwargs):pass
        def submit(self,config):return 'owned-job'
        def close(self):self.closed=True
    monkeypatch.setattr(module,'LocalJobRunner',FakeRunner)
    monkeypatch.setattr(module,'cancel_job',lambda i,**kwargs:cancelled.append(i))
    service=module.RunnerService(store=tmp_path,lease_seconds=90)
    try:
        service.submit('browser',object());runner=service.runner
        with pytest.raises(ExperimentError):service.cancel('different-browser','owned-job')
        service.expire(now=service.clients['browser']['seen']+91)
        assert cancelled==['owned-job'] and runner.closed and service.runner is None
    finally:service.close()
