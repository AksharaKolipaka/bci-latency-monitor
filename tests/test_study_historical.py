import copy
from dataclasses import replace
import pytest

pytestmark = pytest.mark.local_assets

from src.studies import StudySpec,load_historical_study
from src.studies.results import compile_result
from src.experiments import ExperimentError,get_evidence


@pytest.mark.parametrize("spec,conditions,jobs",[
    (StudySpec("arrival",repetitions=2),2,4),
    (StudySpec("channels",repetitions=1),3,3),
    (StudySpec("architecture",repetitions=1),4,4),
    (StudySpec("overhead",investigation="minimal",repetitions=1),4,4),
    (StudySpec("overhead",investigation="payload",repetitions=1),3,3),
    (StudySpec("overhead",investigation="compute",repetitions=1),16,16),
])
def test_registered_historical_coverage_and_labels(spec,conditions,jobs):
    result=load_historical_study(spec)
    assert result["source"]=="validated_stage2"
    assert result["coverage"]["conditions"]==conditions and result["coverage"]["jobs"]==jobs
    assert all(r["requested"] is None for r in result["rows"])
    assert all(r["record"]["timing_version"]=="runtime-study-v1" for r in result["rows"])
    row=result["rows"][0]
    evidence=get_evidence(row["evidence_ids"]["mean_response_ms"])
    assert evidence["value"]==row["record"]["metrics"]["mean_response_ms"]


@pytest.mark.parametrize("fault",["coverage","timing","dataset","inputs","outputs","repeats","aggregation"])
def test_incompatible_or_incomplete_study_never_validated(fault):
    from src.studies.designs import cells
    result=load_historical_study(StudySpec("arrival",repetitions=1))
    spec=result["spec"];_,planned=cells(spec)
    plan={"spec":spec,"source":"validated_stage2","cells":planned}
    rows=copy.deepcopy(result["rows"])
    if fault=="coverage":rows.pop()
    if fault=="aggregation":rows[0]["record"]["aggregation"]="mean_of_run_summaries"
    if fault=="timing":rows[0]["record"]["timing_version"]="legacy"
    if fault=="dataset":rows[0]["dataset"]["data_sha256"]="changed"
    if fault=="inputs":rows[0]["dataset"]["input_sha256"]="changed"
    if fault=="outputs":rows[0]["output_hash"]="changed"
    if fault=="repeats":rows[0]["repeat"]=2
    with pytest.raises(ExperimentError):compile_result(plan,rows,"test-study")


def test_unavailable_historical_count_rejected():
    with pytest.raises(ExperimentError):load_historical_study(StudySpec("channels",batches=8))


def test_equal_length_paced_and_unpaced_inputs_cannot_differ():
    from src.studies.designs import cells
    spec=StudySpec("overhead",investigation="compute",repetitions=1)
    result=load_historical_study(spec)
    _,planned=cells(spec)
    rows=copy.deepcopy(result["rows"])
    for row in rows:
        if row["record"]["mode"]=="unpaced":
            row["dataset"]["input_sha256"]="uniform-but-different-source"
    with pytest.raises(ExperimentError):
        compile_result({"spec":spec.to_dict(),"source":"validated_stage2","cells":planned},rows,"test-study")
