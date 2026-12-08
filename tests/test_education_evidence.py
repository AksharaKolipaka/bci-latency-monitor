"""Current website measurements use the public study/evidence APIs, not old run history."""
from dataclasses import replace
from pathlib import Path
import time
import numpy as np
import pytest

pytestmark = pytest.mark.local_assets
from src.studies import StudySpec,load_historical_study
from src.experiments import (ExperimentConfig,LocalJobRunner,load_experiment,get_job_status,
    load_historical,get_evidence,compare_experiments,ExperimentError)
from src.experiments.results import EvidenceRecord
from src.education.study_charts import metric_table
from src.education.traces import trace_for


def test_displayed_deadline_metrics_and_sources_match_actual_evidence():
    result=load_historical_study(StudySpec('arrival'))
    table=metric_table(result,5)
    for condition,shown in zip(result['conditions'],table.to_dict('records')):
        rows=[r for r in result['rows'] if r['condition']==condition['condition']]
        records=[r['record'] for r in rows]
        assert shown['Batches (count)']==5*256
        assert shown['Mean response (ms)']==pytest.approx(np.mean([r['metrics']['mean_response_ms'] for r in records]))
        assert shown['Mean run P99 (ms)']==pytest.approx(np.mean([r['metrics']['p99_response_ms'] for r in records]))
        assert shown['Maximum observed (ms)']==max(r['metrics']['max_response_ms'] for r in records)
        row=rows[0];ev=get_evidence(row['evidence_ids']['mean_response_ms'])
        assert ev['value']==row['record']['metrics']['mean_response_ms'] and ev['units']=='ms'
        assert Path(ev['source_artifact']).exists()
        assert len(trace_for(EvidenceRecord(**row['record']),limit=30))==30


def test_local_deadline_reclassification_does_not_depend_on_old_runs(tmp_path,engine_data):
    store=tmp_path/'runs'
    with LocalJobRunner(store=store,data_dir=engine_data) as runner:
        identifier=runner.submit(ExperimentConfig(batches=8,channels=64))
        end=time.monotonic()+20
        while get_job_status(identifier,store=store)['state'] not in ('completed','failed','cancelled') and time.monotonic()<end:
            time.sleep(.05)
        result=load_experiment(identifier,store=store)
        original=(result.path/'metrics.csv').read_bytes()
        viewed=load_experiment(identifier,store=store,deadline_ms=150)
        assert viewed.experiment_id==identifier
        assert original==(viewed.path/'metrics.csv').read_bytes()
        assert len(list(store.glob('exp_*')))==1


def test_primary_and_legacy_timing_endpoints_cannot_be_ranked_together():
    result=load_historical_study(StudySpec('architecture'))
    pair=[EvidenceRecord(**r['record']) for r in result['rows'] if r['repeat']==1 and r['record']['mode']=='paced']
    assert compare_experiments(pair)['compatible']
    legacy=load_historical('midterm_corrected','sequential_ch64_speed1_rep1')
    with pytest.raises(ExperimentError):compare_experiments([pair[0],legacy])
    assert 'post-return' in get_evidence('ev1:midterm:sequential_ch64_speed1_rep1:mean_latency_ms')['timing_version']


@pytest.mark.parametrize('investigation,jobs',[('minimal',20),('payload',15),('compute',80)])
def test_current_investigations_load_complete_registered_conditions(investigation,jobs):
    result=load_historical_study(StudySpec('overhead',investigation=investigation))
    assert len(result['rows'])==jobs and result['coverage']['complete']
    assert all(r['record']['study_id']=='stage2_main' for r in result['rows'])
    if investigation=='compute':
        assert {r['record']['batches'] for r in result['rows']}=={256}
        assert {r['record']['work_factor'] for r in result['rows']}=={1,16,128,512}
        assert {r['record']['mode'] for r in result['rows']}=={'paced','unpaced'}


def test_channel_types_are_preserved_in_the_current_sweep():
    result=load_historical_study(StudySpec('channels',extended=True))
    assert len(result['rows'])==30
    assert all((r['record']['channel_type']=='real')==(r['record']['channels']<=93) for r in result['rows'])


def test_trace_views_are_uncached_and_missing_measurements_are_not_fabricated(tmp_path):
    result=load_historical_study(StudySpec('arrival'))
    original=EvidenceRecord(**result['rows'][0]['record'])
    path=tmp_path/'fixture.csv';path.write_text('batch_id,response_latency_ms\n0,1.0\n')
    record=replace(original,artifacts={'metrics':str(path)})
    assert trace_for(record)['latency_ms'].iloc[0]==1
    path.write_text('batch_id,response_latency_ms\n0,2.0\n')
    assert trace_for(record)['latency_ms'].iloc[0]==2
    path.write_text('batch_id\n0\n')
    with pytest.raises(ExperimentError):trace_for(record)
