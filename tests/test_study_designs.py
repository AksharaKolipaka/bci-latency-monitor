from dataclasses import replace
import pytest
from src.studies import StudySpec, conditions, plan_study
from src.experiments import ExperimentError

@pytest.mark.parametrize("spec,count",[
    (StudySpec("arrival"),10),
    (StudySpec("channels"),15),
    (StudySpec("channels",extended=True),30),
    (StudySpec("channels",extended=True,include_unpaced=True),60),
    (StudySpec("architecture"),20),
    (StudySpec("architecture",include_unpaced=False),10),
    (StudySpec("overhead",investigation="minimal"),20),
    (StudySpec("overhead",investigation="minimal",include_unpaced=True),40),
    (StudySpec("overhead",investigation="payload"),15),
    (StudySpec("overhead",investigation="payload",extended=True),30),
    (StudySpec("overhead",investigation="compute"),80),
])
def test_complete_design_counts_and_engine_bounds(spec,count,engine_data):
    plan=plan_study(spec,data_dir=engine_data)
    assert plan["expected_jobs"]==count
    assert len({c["cell_id"] for c in plan["cells"]})==count
    assert all(c["config"]["repetitions"]==1 for c in plan["cells"])
    assert all(c["config"]["batch_samples"]==6 for c in plan["cells"])
    assert {c["repeat"] for c in plan["cells"]}=={1,2,3,4,5}
    assert len({c["effective"]["original_data_seconds"] for c in plan["cells"]})==1
    for c in plan["cells"]:
        assert c["config"]["synthetic_channels"]==(c["config"]["channels"]>93)


def test_controlled_axes_and_order():
    _,arrival=conditions(StudySpec("arrival"))
    assert {c.replay_speed for c in arrival}=={1,4}
    assert all(c.channels==93 and c.architecture=="sequential" and c.workload=="neural" for c in arrival)
    _,channels=conditions(StudySpec("channels"))
    assert {c.channels for c in channels}=={16,64,93}
    assert all(c.replay_speed==1 and c.mode=="paced" for c in channels)
    _,compute=conditions(StudySpec("overhead",investigation="compute"))
    assert len(compute)==16 and {c.work_factor for c in compute}=={1,16,128,512}


@pytest.mark.parametrize("spec",[
    StudySpec("unknown"), StudySpec("arrival",extended=True), StudySpec("channels",investigation="timer"),
    StudySpec("overhead",investigation="compute_only"), StudySpec("arrival",repetitions=True),
    StudySpec("channels",batches=0), StudySpec("overhead",investigation="compute",include_unpaced=False)
])
def test_unsupported_study_controls_rejected(spec):
    with pytest.raises(ExperimentError):conditions(spec)


def test_resource_limits_apply_to_each_child(engine_data):
    from src.experiments import validate_config,ExperimentConfig
    # The monolithic request is outside engine bounds; the planned split is supported.
    with pytest.raises(ExperimentError):
        validate_config(ExperimentConfig(channels=93,batch_samples=6,batches=256,repetitions=5,work_factor=512),data_dir=engine_data)
    assert len(plan_study(StudySpec("overhead",investigation="compute"),data_dir=engine_data)["cells"])==80
    with pytest.raises(ExperimentError):
        plan_study(StudySpec("overhead",investigation="compute",batches=4096),data_dir=engine_data)
