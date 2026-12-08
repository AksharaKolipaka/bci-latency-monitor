from pathlib import Path

import pytest

pytestmark = pytest.mark.local_assets

from src.experiments import ExperimentError,get_evidence,compare_experiments
from src.experiments.historical import describe_study,list_historical,load_historical
from src.experiments.storage import digest


def test_explicit_midterm_adapter_preserves_endpoints():
    rows=list_historical("midterm_corrected")
    assert len(rows)==72
    seq=load_historical("midterm_corrected","sequential_ch64_speed1_rep1")
    multi=load_historical("midterm_corrected","multiprocessing_ch64_speed1_rep1")
    assert seq.timing_version!=multi.timing_version
    assert seq.batches==624
    with pytest.raises(ExperimentError,match="diagnostic"):
        compare_experiments([seq,multi])
    assert not compare_experiments([seq,multi],diagnostic=True)["pooled"]


@pytest.mark.parametrize("section,run_id,metric",[
    ("pipeline","neural_paced_ch64_s1_w1_n256_full_rep1_sequential","mean_response_ms"),
    ("pipeline","passthrough_unpaced_ch64_s0_w1_n8192_full_rep1_multiprocessing","mean_coordination_ms"),
    ("pipeline","payload_unpaced_ch1024_s0_w1_n8192_full_rep1_multiprocessing","completion_batches_sec"),
    ("pipeline","neural_unpaced_ch93_s0_w128_n256_full_rep1_multiprocessing","completion_batches_sec"),
    ("pipeline","neural_unpaced_ch93_s0_w1_n8192_boundary_rep1_sequential","mean_response_ms"),
    ("compute","compute_ch64_rep1","mean_compute_ms"),
    ("startup","multiprocessing_ch64_rep1","startup_ms"),
    ("timer","timer_ch64_rep1","median_pair_ns"),
])
def test_stage2_sections_read_only(section,run_id,metric):
    r=load_historical("stage2_main",run_id,section=section)
    original=Path(r.artifacts.get("metrics",r.artifacts.get("summary")))
    before=digest(original)
    source={"pipeline":"stage2","compute":"stage2-compute","startup":"stage2-startup","timer":"stage2-timer"}[section]
    ev=get_evidence(f"ev1:{source}:{run_id}:{metric}")
    assert ev["value"]==r.metrics[metric]
    assert ev["validation_status"]=="validated_stage2"
    assert Path(ev["source_artifact"]).exists()
    assert digest(original)==before


@pytest.mark.parametrize("study",["stage2_pilot","20261108_210050_854734","20261108_210840_751902"])
def test_excluded_studies_are_classified_not_substituted(study):
    assert not describe_study(study)["primary_evidence"]
    with pytest.raises(ExperimentError) as error:
        load_historical(study,"any_run")
    assert error.value.code=="excluded_evidence"


@pytest.mark.parametrize("reference",[
    "ev1:stage2:../../etc/passwd:mean_response_ms",
    "ev1:unknown:run:mean_response_ms",
    "ev1:stage2:no_such_run:mean_response_ms",
    "ev1:stage2:compute_ch64_rep1:invented_metric",
])
def test_invalid_evidence_ids_cannot_access_paths(reference):
    with pytest.raises(ExperimentError): get_evidence(reference)


def test_compute_and_collector_metrics_cannot_be_compared():
    compute=load_historical("stage2_main","compute_ch64_rep1",section="compute")
    pipeline=load_historical("stage2_main","neural_paced_ch64_s1_w1_n256_full_rep1_sequential")
    with pytest.raises(ExperimentError): compare_experiments([compute,pipeline])
