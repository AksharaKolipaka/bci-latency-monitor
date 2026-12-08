"""Final website contract, using real recorded inputs for the four live page runs."""
import json,time
from pathlib import Path
from unittest.mock import Mock
import numpy as np
import pytest

pytestmark = pytest.mark.local_assets
from streamlit.testing.v1 import AppTest
from src.education import study_service
from src.education.site_content import EXPERIMENTS
from src.education.site_state import lesson,new_request,spec_for,submit_study
from src.education.recording import load_recording,waveform
from src.education.study_charts import charts,metric_table,findings
from src.education.theme import TOKENS
from src.studies import StudySpec,conditions,load_historical_study,get_study_status,load_study
from src.experiments.storage import DEFAULT_DATA
from src.experiments import get_evidence

ROOT=Path(__file__).resolve().parents[1]
HEADERS=['1. Understand the experiment and hypothesis','2. Set up the experiment','3. Run the experiment','4. See results','5. Analyze results and systems design']

@pytest.fixture
def site(monkeypatch,tmp_path):
    import builtins
    original_import=builtins.__import__
    def no_removed_provider(name,*args,**kwargs):
        if name in ('openai','dotenv') or name.startswith('src.chatbot'):
            raise AssertionError('Removed model provider must not be imported')
        return original_import(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',no_removed_provider)
    service=study_service.StudyService(tmp_path/'experiments',DEFAULT_DATA,tmp_path/'studies',lease_seconds=180)
    monkeypatch.setattr(study_service,'get_study_service',lambda:service)
    app=AppTest.from_file(str(ROOT/'src/education/app.py'),default_timeout=60).run()
    yield app,service
    service.close()


def enter(app,kind):
    app.button(key='open_'+kind).click().run()
    assert not app.exception
    return app




def test_homepage_data_first_three_sections_four_destinations(site):
    app,_=site
    assert [h.value for h in app.header]==['Meet Our Data','How I Process the Data','Choose an Experiment']
    assert len(app.button)==4 and len(app.get('plotly_chart'))==1
    assert not app.sidebar and not app.selectbox and not app.chat_message
    assert app.title[0].value=='Hi! Welcome to NeuroLab.'
    assert not app.exception

@pytest.mark.parametrize('kind',EXPERIMENTS)
def test_navigation_retains_setup_without_a_required_learner_step(site,kind):
    app,_=site;enter(app,kind)
    from src.education.site_content import ARRIVAL_STEPS,OVERHEAD_STEPS
    assert [h.value for h in app.header]==(list(ARRIVAL_STEPS) if kind=='arrival' else list(OVERHEAD_STEPS) if kind=='overhead' else HEADERS)
    assert not app.button(key='run_'+kind).disabled and not app.get('plotly_chart')
    assert not app.radio and not app.get('form')
    text=' '.join(x.value for x in app.markdown)
    if kind in ('arrival','channels','architecture','overhead'):
        assert any('Hypothesis:' in x.value for x in app.info)
        assert not any(b.label=='View Validated Previous Results' for b in app.button)
        assert not any('What Happened?' in x.value for x in app.markdown)
    else:assert 'Hypothesis to investigate' in text
    assert 'What the backend will do' in text
    assert 'prediction' not in text.lower()
    app.selectbox(key='control_'+kind+'_batches').set_value(8).run()
    app.button(key='home_top').click().run();enter(app,kind)
    assert app.selectbox(key='control_'+kind+'_batches').value==8
    assert not app.button(key='run_'+kind).disabled
    assert 'predictions' not in app.session_state['final_'+kind]

@pytest.mark.parametrize('kind',EXPERIMENTS)
def test_actual_recorded_study_from_each_page_and_restore(site,kind):
    app,service=site;enter(app,kind)
    app.selectbox(key='control_'+kind+'_batches').set_value(8).run()
    if kind=='channels':
        app.checkbox(key='control_channels_extended').check().run()
        app.checkbox(key='control_channels_capacity').check().run()
        app.selectbox(key='control_channels_repetitions').set_value(2).run()
    if kind=='architecture':app.selectbox(key='control_architecture_repetitions').set_value(2).run()
    app.button(key='run_'+kind).click().run()
    identifier=app.session_state['final_'+kind]['study_id']
    assert identifier
    app.button(key='home_top').click().run()
    timeout=time.monotonic()+70
    while time.monotonic()<timeout:
        app.run()
        if get_study_status(identifier,study_store=service.study_store)['state'] in ('completed','failed','incomplete'):break
        time.sleep(.08)
    status=get_study_status(identifier,study_store=service.study_store)
    assert status['state']=='completed',status
    assert 'prediction' not in status and 'prediction_context' not in status
    enter(app,kind)
    assert not app.exception and not app.error
    flow=app.session_state['final_'+kind];result=flow['result']
    assert result['study_id']==identifier and result['coverage']['complete']
    assert all(r['dataset']['data_sha256']=='df3b1020d43fb8094a8cd1838da575890ea5ef2aefeda32ef29ac56e4c5fbf54' for r in result['rows'])
    assert len(app.get('plotly_chart')) in ((3,) if kind=='arrival' else (1,2))
    assert not app.button(key='run_'+kind).disabled
    ids=[r['experiment_id'] for r in result['rows']]
    if kind=='arrival':
        app.selectbox(key='control_arrival_deadline').set_value(150).run()
        assert app.session_state['final_arrival']['result']==result
        assert [r['experiment_id'] for r in result['rows']]==ids
        text=' '.join(x.value for x in app.markdown)
        assert 'What Happened?' in text
        for c in result['conditions']:
            assert f"{c['miss_counts']['150']} of {c['total_batches']} responses exceeded 150 ms" in text
    app.run();assert [r['experiment_id'] for r in flow['result']['rows']]==ids
    app.button(key=kind+'_restore').click().run()
    assert app.session_state['final_'+kind]['result']['study_id']==identifier
    assert not app.exception
    ref=result['rows'][0]['evidence_ids']['mean_response_ms']
    assert get_evidence(ref,store=service.store)['value']==result['rows'][0]['record']['metrics']['mean_response_ms']
    assert load_study(identifier,study_store=service.study_store)['coverage']['complete']
    if kind=='architecture':
        assert {c['settings']['mode'] for c in result['conditions']}=={'paced','unpaced'}
        assert all(c['settings']['workload']=='neural' for c in result['conditions'])
        assert result['coverage']['repetitions']==2
        assert [h.value for h in app.subheader if h.value in ('Response Latency · paced','Processing Capacity · unpaced')]==['Response Latency · paced','Processing Capacity · unpaced']
        assert all(c['metrics']['mean_response_ms']['sample_sd'] is not None for c in result['conditions'])
        assert not any(b.label=='View Validated Previous Results' for b in app.button)
    if kind=='channels':
        planned,configs=conditions(spec_for(kind,flow))
        assert result['coverage']['jobs']==len(configs)*planned.repetitions
        assert {c['settings']['mode'] for c in result['conditions']}=={'paced','unpaced'}
        assert any(c['settings']['channel_type']!='real' for c in result['conditions'])
        assert any(h.value=='Separate unpaced processing capacity' for h in app.subheader)
        fig=json.loads(app.get('plotly_chart')[0].proto.spec)
        paced=sorted([c for c in result['conditions'] if c['settings']['mode']=='paced'],key=lambda c:c['settings']['channels'])
        assert fig['data'][0]['y']==[c['metrics']['mean_response_ms']['mean'] for c in paced]
        assert fig['data'][0]['error_y']['array']==[c['metrics']['mean_response_ms']['sample_sd'] for c in paced]
        assert 'diamond-open' in fig['data'][0]['marker']['symbol']
    text=' '.join(x.value for x in list(app.markdown)+list(app.caption))
    assert 'AI Tutor' not in text and 'Tutor unavailable' not in text
    assert not app.chat_message and not app.text_input
    assert all(b.label not in ('Send','Reset conversation') for b in app.button)

@pytest.mark.parametrize('investigation',('minimal','payload','compute'))
def test_guided_live_investigations_and_selection(site,investigation):
    app,service=site;enter(app,'overhead')
    app.button(key='choose_overhead_'+investigation).click().run()
    app.selectbox(key='control_overhead_batches').set_value(8).run()
    if investigation=='payload':app.checkbox(key='control_overhead_extended').check().run()
    if investigation=='minimal':app.checkbox(key='control_overhead_capacity').check().run()
    app.button(key='run_overhead').click().run()
    identifier=app.session_state['final_overhead']['study_id']
    timeout=time.monotonic()+100
    while time.monotonic()<timeout:
        app.run()
        if get_study_status(identifier,study_store=service.study_store)['state'] in ('completed','failed','incomplete'):break
        time.sleep(.08)
    app.run()
    assert not app.exception and not app.error
    result=app.session_state['final_overhead']['result']
    assert result and result['source']=='live_engine' and result['spec']['investigation']==investigation
    spec,configs=conditions(spec_for('overhead',app.session_state['final_overhead']))
    assert result['coverage']['jobs']==len(configs)*spec.repetitions
    expected_charts=3 if investigation=='minimal' else 2
    assert len(app.get('plotly_chart'))==expected_charts
    if investigation=='payload':
        assert all(c['settings']['mode']=='unpaced' and c['settings']['workload']=='payload' for c in result['conditions'])
        assert any(c['settings']['channel_type']!='real' for c in result['conditions'])
        assert any('synthetic payload extensions' in x.value for x in app.caption)
    if investigation=='compute':assert {c['settings']['mode'] for c in result['conditions']}=={'paced','unpaced'}
    # Selecting another arm hides the old evidence, without deleting it or running work.
    other=next(k for k in ('minimal','payload','compute') if k!=investigation)
    app.button(key='choose_overhead_'+other).click().run()
    assert not app.get('plotly_chart')
    assert not app.success
    assert app.session_state['final_overhead']['result']==result
    assert not any('Stages'==h.value for h in app.subheader)
    app.button(key='overhead_restore').click().run()
    assert app.session_state['final_overhead']['investigation']==investigation
    assert app.session_state['final_overhead']['result']['study_id']==identifier
    assert len(app.get('plotly_chart'))==expected_charts and not app.exception


def test_deadline_reclassification_preserves_results_without_running(site):
    from src.education.study_page import accept_result
    from src.education.site_state import selection
    app,_=site;enter(app,'arrival')
    # Saved validated evidence exercises reclassification without an execution request.
    flow=app.session_state['final_arrival']
    accept_result(flow,load_historical_study(StudySpec('arrival')),selection('arrival',flow,True))
    app.run()
    flow=app.session_state['final_arrival'];before=flow['result']
    app.selectbox(key='control_arrival_deadline').set_value(150).run()
    after=app.session_state['final_arrival']
    assert after['result']==before
    assert not any(b.label=='View Validated Previous Results' for b in app.button)
    plot=json.loads(app.get('plotly_chart')[1].proto.spec)
    assert plot['data'][0]['y']==[c['miss_counts']['150'] for c in sorted(before['conditions'],key=lambda c:c['settings']['replay_speed'])]
    a,b=metric_table(before,5),metric_table(before,150)
    assert (a['Misses (count)']>=b['Misses (count)']).all()
    assert not app.button(key='run_arrival').disabled
    assert site[1].runner is None


def test_arrival_spacing_uses_recording_metadata(site,tmp_path,monkeypatch):
    app,service=site
    data=tmp_path/'schedule_metadata';data.mkdir()
    (data/'metadata.json').write_text(json.dumps({'sampling_rate_hz':1000}))
    monkeypatch.setattr(service,'data_dir',data)
    enter(app,'arrival')
    captions=' '.join(x.value for x in app.caption)
    assert '1× = 6.000000 ms' in captions and '4× = 1.500000 ms' in captions
    assert not app.exception and not app.get('plotly_chart')


def test_submission_idempotence_and_failed_reservation():
    flow=lesson({},'arrival')
    service=Mock();service.create.return_value='study_test'
    assert submit_study('arrival',flow,service,'owner')==submit_study('arrival',flow,service,'owner')
    assert service.create.call_count==1
    flow['status']={'state':'completed'};new_request(flow)
    service.create.side_effect=ValueError('safe test failure')
    submit_study('arrival',flow,service,'owner');submit_study('arrival',flow,service,'owner')
    assert service.create.call_count==2 and flow['error']=='safe test failure'


@pytest.mark.parametrize('kind',('arrival','channels','architecture','overhead'))
def test_cancelled_study_never_becomes_measurement(site,kind):
    app,service=site;enter(app,kind);app.button(key='run_'+kind).click().run()
    app.button[ next(i for i,b in enumerate(app.button) if b.label=='Cancel study') ].click().run()
    assert app.session_state['final_'+kind]['result'] is None
    assert app.session_state['final_'+kind]['status']['state']=='cancelled'
    assert not app.get('plotly_chart') and not app.exception


@pytest.mark.parametrize('kind',('arrival','architecture'))
def test_failed_study_visible_no_measurements(site,monkeypatch,kind):
    app,service=site;enter(app,kind)
    # A failed backend readback must never be replaced with plausible charts.
    monkeypatch.setattr(service,'create',Mock(side_effect=ValueError('Controlled failure')))
    app.button(key='run_'+kind).click().run()
    assert app.session_state['final_'+kind]['result'] is None
    assert any('Controlled failure' in e.value for e in app.error)
    assert not app.get('plotly_chart') and not app.exception


def test_waveform_is_recorded_and_converted_units():
    meta,t,y,sha=load_recording();actual=np.load(DEFAULT_DATA/'neural_data.npy',mmap_mode='r')
    np.testing.assert_array_equal(y,actual[0,:250].astype(float)*1e6)
    np.testing.assert_array_equal(t,np.arange(250)/meta['sampling_rate_hz'])
    assert sha=='df3b1020d43fb8094a8cd1838da575890ea5ef2aefeda32ef29ac56e4c5fbf54'
    fig=waveform(meta,t,y);assert fig.layout.font.family=='Figtree, sans-serif'
    assert 'μV' in fig.layout.yaxis.title.text
    np.testing.assert_array_equal(fig.data[0].x,t*1000)
    assert fig.layout.xaxis.title.text=='Time (milliseconds)'




def test_chart_values_aggregation_and_adaptive_findings():
    result=load_historical_study(StudySpec('architecture'))
    figures=charts(result)
    paced=[c for c in result['conditions'] if c['settings']['mode']=='paced']
    assert list(figures[0].data[0].y)==[c['metrics']['mean_response_ms']['mean'] for c in paced]
    assert all(c['metrics']['p99_response_ms']['aggregation']=='mean_of_run_P99s_not_pooled' for c in paced)
    for c in paced:c['metrics']['mean_response_ms']['mean']=1 if c['settings']['architecture']=='multiprocessing' else 2
    assert findings(result).startswith('Multiprocessing had the lower')
    for fig in figures:assert fig.layout.font.family=='Figtree, sans-serif'


def test_synthetic_labels_and_setup_are_explicit():
    flow=lesson({},'channels');flow['extended']=True
    spec,configs=conditions(spec_for('channels',flow))
    assert [c.channels for c in configs]==[16,64,93,256,512,1024]
    assert all(c.synthetic_channels==(c.channels>93) for c in configs)
    result=load_historical_study(StudySpec('channels',extended=True))
    fig=charts(result)[0]
    assert list(fig.data[0].marker.symbol)==['circle']*3+['diamond-open']*3
    assert 'synthetic' in fig.data[0].text[-1]


def contrast(a,b):
    def lum(color):
        cs=[int(color[i:i+2],16)/255 for i in (1,3,5)]
        return sum(w*(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4) for w,v in zip((.2126,.7152,.0722),cs))
    x,y=sorted((lum(a),lum(b)));return (y+.05)/(x+.05)


def test_palette_text_contrast_and_self_hosted_fonts():
    for token in ('sage','light_sage','cream','beige','tan'):
        assert contrast(TOKENS['text'],TOKENS[token])>=4.5
    assert contrast(TOKENS['green'],TOKENS['cream'])>=4.5
    import toml
    config=toml.loads((ROOT/'.streamlit/config.toml').read_text())
    assert config['theme']['baseFontSize']==16
    assert {f['weight'] for f in config['theme']['fontFaces']}=={400,500,600}
    for f in config['theme']['fontFaces']:
        assert (ROOT/'src/education'/f['url'].removeprefix('app/')).is_file()



def test_active_study_disables_historical_load(site):
    app,service=site;enter(app,'overhead')
    # Keep the first submitted child pending so the active guard is deterministic.
    original=service.tick
    service.tick=lambda owner:None
    app.button(key='run_overhead').click().run()
    assert not any(b.label=='View Validated Previous Results' for b in app.button)
    assert app.button(key='run_overhead').disabled
    service.tick=original
    service.cancel_study(app.session_state['study_owner'],app.session_state['final_overhead']['study_id'])








def test_corrupt_status_readback_does_not_crash_page(site,monkeypatch):
    from src.education import study_page
    from src.experiments import ExperimentError
    app,service=site;enter(app,'arrival')
    app.button(key='run_arrival').click().run()
    identifier=app.session_state['final_arrival']['study_id']
    monkeypatch.setattr(study_page,'get_study_status',Mock(side_effect=ExperimentError('invalid_study','Controlled corrupt readback')))
    app.run()
    assert not app.exception and not app.get('plotly_chart')
    assert app.error
    service.cancel_study(app.session_state['study_owner'],identifier)



@pytest.mark.parametrize('diagnostic',('Compute-only','Timer floor','Startup','Instrumentation'))
def test_historical_only_diagnostics_use_registered_sources(site,diagnostic):
    app,_=site;enter(app,'overhead')
    app.selectbox(key='diagnostic_choice').set_value(diagnostic).run()
    app.button(key='load_diagnostic').click().run(timeout=60)
    assert not app.exception and not app.error
    assert any('Actual registered diagnostic source:' in x.value for x in app.caption)
    assert not app.get('plotly_chart')


def test_deliberate_rerun_is_new_but_page_reruns_are_not(site):
    app,service=site;enter(app,'arrival')
    app.selectbox(key='control_arrival_batches').set_value(8).run()
    app.button(key='run_arrival').click().run()
    first=app.session_state['final_arrival']['study_id']
    end=time.monotonic()+45
    while time.monotonic()<end:
        app.run()
        if app.session_state['final_arrival']['result']:break
        time.sleep(.08)
    flow=app.session_state['final_arrival']
    assert flow['result']['study_id']==first
    app.run();app.run()
    assert len(service.managed)==1
    app.button(key='run_arrival').click().run()
    second=app.session_state['final_arrival']['study_id']
    assert second!=first and len(service.managed)==2
    assert any('earlier completed study' in m.value for m in app.info)
    service.cancel_study(app.session_state['study_owner'],second)


def test_active_submission_ignores_a_second_request_token():
    flow=lesson({},'arrival');service=Mock();service.create.return_value='study_test'
    first=submit_study('arrival',flow,service,'owner')
    new_request(flow)
    assert submit_study('arrival',flow,service,'owner') is first
    assert service.create.call_count==1


@pytest.mark.parametrize('kind,investigation,extended,capacity,jobs',[
    ('arrival',None,False,False,2),('channels',None,True,True,12),
    ('architecture',None,False,False,4),('overhead','minimal',False,True,8),
    ('overhead','payload',True,False,6),('overhead','compute',False,False,16)])
def test_setup_declares_the_actual_backend_design(site,kind,investigation,extended,capacity,jobs):
    app,_=site;enter(app,kind)
    if investigation:app.button(key='choose_overhead_'+investigation).click().run()
    if extended:app.checkbox(key='control_'+kind+'_extended').check().run()
    if capacity:app.checkbox(key='control_'+kind+'_capacity').check().run()
    text=' '.join(x.value for x in app.markdown)
    assert f'{jobs} conditions × 1 repetitions = {jobs} live jobs' in text
    assert 'What the backend will do' in text
    assert not app.button(key='run_'+kind).disabled
    assert not app.radio


def test_channel_grids_and_measurements_follow_the_study_spec(site):
    app,_=site;enter(app,'channels')
    _,configs=conditions(spec_for('channels',app.session_state['final_channels']))
    cards=[x.value for x in app.markdown if '<div class="channel-grid"' in x.value]
    assert len(cards)==len(configs)
    for card,c in zip(cards,configs):
        assert card.count('<i></i>')==c.channels
        assert f'{c.channels*c.batch_samples} measurements per batch' in card
    assert not any(b.label=='View Validated Previous Results' for b in app.button)
    assert not any('What Happened?' in x.value for x in app.markdown)


@pytest.mark.parametrize('values,phrase',[
    ([1,2,3],'increased'),([3,2,1],'decreased'),([2,2,2],'stayed equal'),([2,1,3],'without a consistent')])
def test_channel_conclusions_follow_observations_not_an_assumed_ranking(values,phrase):
    from src.education.study_charts import channel_findings,channel_latency,channel_analysis_svg
    result=load_historical_study(StudySpec('channels'))
    chosen=sorted([c for c in result['conditions'] if c['settings']['mode']=='paced'],key=lambda c:c['settings']['channels'])
    for c,v in zip(chosen,values):
        c['metrics']['mean_response_ms']['mean']=v
        c['metrics']['mean_response_ms']['sample_sd']=None
    cards=channel_findings(result)
    assert phrase in cards[0][1]
    assert 'does not isolate' in cards[1][1]
    import xml.etree.ElementTree as ET
    svg=channel_analysis_svg(result)
    ET.fromstring(svg)
    for value in values:assert f'>{value:.4g} ms<' in svg
    fig=channel_latency(chosen,('mean_response_ms',))
    assert fig.data[0].error_y.array is None
    result['coverage']['complete']=False
    assert channel_findings(result)==[]
    assert channel_analysis_svg(result)==''


@pytest.mark.parametrize('latency,capacity,latency_winner,capacity_winner',[
    ((1,2),(20,10),'Sequential responded','Sequential completed'),
    ((2,1),(10,20),'Three processes responded','Three processes completed'),
    ((1,2),(10,20),'Sequential responded','Three processes completed'),
    ((1,1),(10,10),'equal mean response','equal processing capacity')])
def test_architecture_conclusions_separate_latency_and_capacity(latency,capacity,latency_winner,capacity_winner):
    from src.education.study_charts import architecture_findings
    result=load_historical_study(StudySpec('architecture'))
    for c in result['conditions']:
        i=0 if c['settings']['architecture']=='sequential' else 1
        if c['settings']['mode']=='paced':c['metrics']['mean_response_ms']['mean']=latency[i]
        else:c['metrics']['completion_batches_sec']['mean']=capacity[i]
    cards=architecture_findings(result)
    assert latency_winner in cards[0][1] and capacity_winner in cards[1][1]
    assert 'ms' in cards[0][1] and 'paced' in cards[0][1]
    assert 'batches/s' in cards[1][1] and 'unpaced' in cards[1][1]
    assert 'do not isolate' in cards[2][1]
    result['coverage']['complete']=False
    assert architecture_findings(result)==[]


@pytest.mark.parametrize('capacities,expected',[
    ([50,90,150,200],'16×–128×'),
    ([50,50,50,50],'did not exceed'),
    ([200,200,200,200],'No capacity ranking reversal')])
def test_artificial_work_crossover_is_observed_not_assumed(capacities,expected):
    from src.education.study_charts import overhead_findings
    result=load_historical_study(StudySpec('overhead',investigation='compute'))
    factors=sorted({c['settings']['work_factor'] for c in result['conditions']})
    for c in result['conditions']:
        s=c['settings'];is_mp=s['architecture']=='multiprocessing'
        if s['mode']=='unpaced':c['metrics']['completion_batches_sec']['mean']=capacities[factors.index(s['work_factor'])] if is_mp else 100
        else:c['metrics']['mean_response_ms']['mean']=2 if is_mp else 1
    cards=overhead_findings(result)
    assert expected in cards[1][1]
    assert 'none of those tested levels' in cards[2][1] if max(capacities)>100 else 'not observed' in cards[2][1]
    assert 'artificial' in cards[3][1] and 'do not isolate' in cards[3][1]
    result['conditions'].pop()
    assert overhead_findings(result)[0][0]=='Evidence limitation'
    result['coverage']['complete']=False
    assert overhead_findings(result)==[]
