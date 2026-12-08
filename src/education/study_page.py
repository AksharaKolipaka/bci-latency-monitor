"""One five-section lesson layout for all four controlled study designs."""
import json
import plotly.graph_objects as go
import streamlit as st
from src.studies import conditions,list_studies,get_study_status,load_study
from src.experiments import ExperimentError,get_evidence,list_historical,load_historical
from src.experiments.storage import ROOT
from .homepage import navigate
from .site_content import EXPERIMENTS,INVESTIGATIONS,STEPS,ARRIVAL_STEPS,OVERHEAD_STEPS,RESEARCH_QUESTIONS,RESEARCH_HYPOTHESES
from .site_state import lesson,spec_for,selection,new_request,submit_study
from .study_charts import charts,metric_table,findings,bars,arrival_trace,channel_latency,channel_findings,channel_analysis_svg,architecture_findings,overhead_findings
from .theme import TOKENS,figure_style

TERMINAL=('completed','failed','cancelled','incomplete')


def bind(flow,name,key):
    flow[name]=st.session_state[key]


def select_investigation(flow,arm):
    flow['investigation']=arm


def widget(kind,flow,name,label,options=None):
    key='control_'+kind+'_'+name
    st.session_state.setdefault(key,flow[name])
    kwargs=dict(key=key,on_change=bind,args=(flow,name,key))
    if options is None:return st.checkbox(label,**kwargs)
    return st.selectbox(label,options,**kwargs)


def accept_result(flow,result,context):
    if not result['coverage']['complete'] or result['validation_status']!='validated_complete_study':
        raise ValueError('The comparison is incomplete or unvalidated.')
    flow.update(result=result,result_context=context,error=None)


@st.fragment(run_every='1s')
def progress(service,owner,current):
    """Pump the shared bounded coordinator on every page; only real state is shown."""
    try:
        service.tick(owner)
        for kind in EXPERIMENTS:
            flow=lesson(st.session_state,kind)
            identifier=flow.get('study_id')
            if not identifier:continue
            status=get_study_status(identifier,study_store=service.study_store)
            flow['status']=status
            if status['state']=='completed' and (not flow['result'] or flow['result']['study_id']!=identifier):
                result=load_study(identifier,study_store=service.study_store)
                accept_result(flow,result,flow['pending_context'])
                if kind==current:st.rerun()
            if kind!=current:
                continue
            if kind=='overhead':
                arm=status['spec']['investigation']
                st.caption(f"Investigation {INVESTIGATIONS[arm][0][0]} · {status['state']} · {status['completed_jobs']}/{status['total_jobs']} processing runs complete")
            elif kind in ('arrival','channels','architecture'):
                st.caption(f"Experiment {status['state']} · {status['completed_jobs']}/{status['total_jobs']} processing runs complete")
            else:
                st.caption(f"Study {identifier} · {status['state']} · {status['completed_jobs']}/{status['total_jobs']} jobs · {status['completed_conditions']}/{status['total_conditions']} conditions complete")
            if status['state'] not in TERMINAL:
                st.progress(status['completed_jobs']/status['total_jobs'],text='Actual completed jobs')
                if st.button('Cancel study',key='cancel_'+identifier):
                    service.cancel_study(owner,identifier);st.rerun()
            elif status['state']!='completed':
                st.warning(f"Study {status['state']}. No successful comparison was produced. You can run a new explicit attempt below.")
                if status.get('error'):
                    with st.expander('Study error details'):st.json(status['error'])
    except (ExperimentError,OSError,ValueError,KeyError):
        st.error('Study progress could not be verified. No new measurements are displayed. Inspect saved studies or restore the local evidence.')


def saved_studies(kind,flow,service,owner):
    with st.expander('Saved local studies'):
        try:
            items=[s for s in list_studies(study_store=service.study_store) if s['spec']['kind']==kind]
            if not items:
                st.caption('No saved local studies for this experiment yet.');return
            choices={s['study_id']:s for s in items}
            identifier=st.selectbox('Saved study',list(choices),format_func=lambda i:f"{i} · {choices[i]['state']} · {choices[i]['spec'].get('investigation') or kind}",key=kind+'_saved')
            state=choices[identifier]
            if st.button('Restore saved study',key=kind+'_restore'):
                if kind=='overhead':flow['investigation']=state['spec']['investigation']
                if state['state']=='completed':
                    accept_result(flow,load_study(identifier,study_store=service.study_store),{'kind':kind,'spec':state['spec']})
                    flow['study_id']=None
                elif state['state'] not in TERMINAL:
                    service.register(owner,identifier)
                    flow.update(study_id=identifier,pending_context={'kind':kind,'spec':state['spec']})
                else:st.warning('This saved study has no complete validated comparison. Start a new attempt rather than replaying uncertain work.')
                st.rerun()
        except (ExperimentError,OSError,ValueError,KeyError):st.error('Saved study readback failed. No measurements were loaded.')


def setup(kind,flow,service,owner):
    if kind=='overhead':
        arm=flow['investigation'];spec,configs=conditions(spec_for(kind,flow));fixed=configs[0]
        descriptions={
            'minimal':'Compare minimal pass-through with the original neural pipeline in both architectures. Minimal processing still performs dispatch, timing and result handling.',
            'payload':'Move full arrays through the multiprocessing stages without neural decoding. Every run is unpaced; array size changes while samples per channel stay fixed.',
            'compute':'Run both architectures at the tested artificial work levels. Compare paced response latency and separately measured unpaced capacity. Repeating calculations preserves outputs; it does not improve decoding.'}
        st.write(descriptions[arm])
        st.markdown(f'<dl class="data-card"><dt>Controlled setup</dt><dd>{fixed.batch_samples} samples per channel per batch · {fixed.batches} batches per condition · {spec.repetitions} matched repetition(s) · {len(configs)} configured conditions.</dd></dl>',unsafe_allow_html=True)
        if arm=='compute':
            factors=sorted({c.work_factor for c in configs})
            st.caption('Artificial computation levels: '+', '.join(f'{n}×' for n in factors)+'.')
        with st.expander('Advanced Settings & research details'):
            if arm=='payload':
                widget(kind,flow,'extended','Include larger synthetic payloads')
                st.caption('Larger payloads use deterministic time-shifted copies of recorded signals, not additional independently recorded brain channels.')
            if arm=='minimal':
                widget(kind,flow,'capacity','Also measure separate unpaced processing capacity')
                st.caption('Add separate capacity runs without deliberate replay waits; these do not replace the paced response comparison.')
            configuration(kind,flow)
        return
    if kind=='arrival':
        st.write("I’ll keep the brain data and processing steps the same. The main thing I’m changing is how frequently batches are scheduled to arrive.")
        st.markdown('**Choose a deadline**')
        st.write('A deadline is a time limit for receiving a result. If a batch takes longer, it counts as late.')
        widget(kind,flow,'deadline','Deadline (milliseconds)',[5,150])
        st.caption(f"You’ve chosen {flow['deadline']} milliseconds. This changes how results are judged, not how the processing program runs. Changing it reclassifies saved response times without rerunning processing.")
        st.markdown('**What happens when I click Run?**')
        st.write('My program will process the same recorded batches at normal speed and 4× speed, measure how long each result takes to arrive, and count how many exceed your deadline.')
        with st.expander('Advanced Settings'):
            configuration(kind,flow)
        return
    if kind=='channels':
        _,configs=conditions(spec_for(kind,flow))
        fixed=next(c for c in configs if c.mode=='paced')
        st.markdown(f'<dl class="data-card"><dt>What stays the same?</dt><dd>Same {fixed.workload} processing pipeline · {fixed.batch_samples} samples per channel per batch · {fixed.replay_speed:g}× replay speed · {fixed.batches} batches per condition · {fixed.architecture.capitalize()} architecture.</dd></dl>',unsafe_allow_html=True)
        with st.expander('Advanced Settings'):
            widget(kind,flow,'extended','Include larger synthetic channel workloads')
            _,expanded=conditions(spec_for(kind,{**flow,'extended':True}))
            sizes=sorted({c.channels for c in expanded if c.synthetic_channels})
            st.caption('Optional counts: '+', '.join(f'{n:,}' for n in sizes)+'. These use deterministic time-shifted copies of recorded signals: synthetic extensions, not additional recorded brain channels.')
            widget(kind,flow,'capacity','Also measure separate unpaced processing capacity')
            st.caption("Measure how many batches the computer can complete per second when it doesn't have to wait for the recording’s replay schedule. This adds separate unpaced runs; capacity and paced response latency are different measurements.")
            configuration(kind,flow)
        return
    if kind=='architecture':
        spec,configs=conditions(spec_for(kind,flow));fixed=configs[0]
        st.write('Both designs use the same recorded brain signals and the same neural calculations. Only the execution architecture changes within each matched comparison.')
        st.markdown(f'<dl class="data-card"><dt>A fair comparison</dt><dd>{fixed.channels} recorded channels · {fixed.batch_samples} samples per channel per batch · matching input samples and thresholds · {spec.repetitions} matched repetition(s) · sequential versus three-worker execution.</dd></dl>',unsafe_allow_html=True)
        st.caption('Paced runs compare response latency. Separate unpaced runs compare processing capacity; both are included.')
        with st.expander('Advanced Settings'):configuration(kind,flow)
        return


def configuration(kind,flow):
    """Retain actual controls and the complete scientific job plan."""
    a,b=st.columns(2)
    with a:
        widget(kind,flow,'batches','Batches per condition (count)',[8,64,256,512])
        st.caption('A batch groups six consecutive samples per channel. This controls how much of the recording each live job processes; every matched condition uses the same count.')
    with b:
        widget(kind,flow,'repetitions','Matched repetitions (count)',[1,2,3,5])
        st.caption('A repetition reruns each condition independently. More repetitions show across-run variation and increase the number of backend jobs; one run cannot estimate that variation.')
    st.caption('Fixed controls: '+EXPERIMENTS[kind]['fixed'])
    spec,configs=conditions(spec_for(kind,flow))
    st.markdown('**What the backend will do**')
    for text in backend_steps(kind,flow):st.write(text)
    st.write(f'{len(configs)} conditions × {spec.repetitions} repetitions = {len(configs)*spec.repetitions} live jobs, admitted one at a time through the existing runner.')
    st.caption('A single repetition is exploratory and cannot estimate across-run variation.' if kind in ('arrival','channels','architecture','overhead') else 'The default 64-batch, single-repetition run is exploratory. Previous Results instead loads the original validated five-repetition research design and preserves its actual batch counts.')
    with (st.container() if kind in ('arrival','channels','architecture','overhead') else st.expander('Exact conditions and technical configuration')):
        st.dataframe([{'Architecture':c.architecture,'Channels':c.channels,'Input':'synthetic extension' if c.synthetic_channels else 'recorded',
            'Workload':c.workload,'Mode':c.mode,'Replay speed (×)':c.replay_speed if c.mode=='paced' else None,
            'Artificial work (×)':c.work_factor,'Batches':c.batches,'Samples/batch':c.batch_samples} for c in configs],hide_index=True,width='stretch')
        st.write('For each job the runner validates the configuration and data, starts an isolated worker session, excludes startup and warmup from measured response, processes the planned batches, then checks completeness, hashes and output correctness. A complete comparison appears only after every planned job passes validated readback.')
        st.json({'study':spec.to_dict(),'conditions':[c.to_dict() for c in configs]},expanded=False)


def backend_steps(kind,flow):
    shared=['Use the same prepared mouse recording and matched batch counts for the controlled conditions.',
            'Record scheduled-release-to-parent-collector response and stage intervals; save child IDs, outputs, timing versions and evidence references.']
    designs={
        'arrival':'Compare 1× and 4× paced arrival with sequential neural processing on 93 recorded channels. Only arrival rate changes; the analysis deadline labels the saved responses.',
        'channels':'Run sequential neural processing separately at 16, 64 and 93 channels'+(', plus labeled 256, 512 and 1,024-channel synthetic extensions.' if flow['extended'] else '.'),
        'architecture':'Run matched sequential and three-process neural pipelines in paced mode for response latency, then separate unpaced jobs for capacity. Inputs, thresholds and final outputs must match.',
        'minimal':'Run minimal pass-through and original neural work in both architectures. Compare measured computation with compound coordination; the minimal control still performs timing and message handling.',
        'payload':'Transfer full six-sample float32 arrays through the multiprocessing stages at each selected channel count, without neural decoding. All runs are unpaced; payload bytes change with array size.',
        'compute':'Run both architectures at artificial work factors 1×, 16×, 128× and 512×, separately in paced and unpaced modes. Repeating numerical work preserves the decoder output and does not improve accuracy.'}
    arm=flow['investigation'] if kind=='overhead' else kind
    extra=[]
    if flow['capacity'] and (kind=='channels' or (kind=='overhead' and arm=='minimal')):
        extra=['Add a separate unpaced capacity arm for every condition; never interpret paced completion rate as processing capacity.']
    return [designs[arm]]+extra+shared


def run_controls(kind,flow,service,owner):
    if flow.get('study_id'):
        try:flow['status']=get_study_status(flow['study_id'],study_store=service.study_store)
        except (ExperimentError,OSError,ValueError,KeyError):
            flow['status']={'state':'incomplete'}
            flow['error']='The current study status could not be verified. No new results were loaded.'
    active=bool(flow.get('status') and flow['status']['state'] not in TERMINAL)
    st.write("Let’s test both speeds and see how quickly the computer responds." if kind=='arrival' else 'Run each selected channel count and compare performance.' if kind=='channels' else 'Run both designs with matched inputs, then compare response time and capacity separately.' if kind=='architecture' else 'Run the selected controlled investigation. Results appear only after every required job passes validation.')
    if kind in ('arrival','channels','architecture','overhead'):
        labels=('Load Brain Data','Process Both Speeds','Compare Results') if kind=='arrival' else ('Same Brain Data','Run Both Architectures','Compare Performance') if kind=='architecture' else ('Matched Inputs','Run Selected Control','Compare Measurements') if kind=='overhead' else ('Select Channels','Process Brain Data','Compare Performance')
        st.markdown('<div class="flow">'+'<b>→</b>'.join(f'<span>{text}</span>' for text in labels)+'</div>',unsafe_allow_html=True)
        a=st.container()
    else:a,b=st.columns(2)
    clicked=a.button('Run Experiment',key='run_'+kind,type='primary',disabled=active,width='stretch',on_click=new_request,args=(flow,))
    if clicked and not active:
        submit_study(kind,flow,service,owner);st.rerun()
    if flow['error']:st.error(flow['error'])
    progress(service,owner,kind)
    saved_studies(kind,flow,service,owner)


def results(kind,flow,service):
    result=flow['result']
    if kind=='overhead' and result and result['spec']['investigation']!=flow['investigation']:
        st.info('The saved result belongs to another investigation. Run this investigation or restore a matching saved study.');return
    if not result:
        st.info('Run the experiment to compare both speeds. Results will appear here after validation.' if kind=='arrival' else 'Run the experiment to compare channel counts. Your validated results will appear here.' if kind=='channels' else 'Run the experiment to compare both designs. Results appear only after every paced and unpaced run passes validation.' if kind=='architecture' else 'Run the selected investigation to see validated measurements.');return
    if not result['coverage']['complete'] or result['validation_status']!='validated_complete_study':
        st.error('These results have not passed complete comparison validation. No measurements are shown.');return
    if flow.get('study_id') and flow['study_id']!=result['study_id']:
        st.info('Showing an earlier completed study. The latest attempt has not produced a new validated comparison.')
    live=result['source']=='live_engine'; n=result['coverage']['repetitions']
    if kind in ('arrival','channels','architecture','overhead'):
        st.success(f"Experiment Complete · {result['coverage']['conditions']} conditions · {n} repetition{'s' if n!=1 else ''} per condition · {result['coverage']['jobs']} validated processing runs")
        st.caption('Live run on this machine.' if live else 'Restored validated historical research evidence; not a new live run.')
    else:
        st.markdown('**'+('Live exploratory study' if live else 'Validated historical Stage 2 study')+'**')
        st.caption(f"{n} matched repetition{'s' if n!=1 else ''} per condition · {result['coverage']['jobs']} validated runs · {result['coverage']['conditions']} conditions · {result['study_id']}")
    if flow['result_context']!=selection(kind,flow,historical=not live):
        st.info('These results retain their original study settings. The setup now differs; changing controls has not changed or rerun this comparison.')
    if result['spec']['kind']=='overhead':st.caption('Displayed investigation: '+INVESTIGATIONS[result['spec']['investigation']][0])
    if kind=='arrival':
        chosen=sorted(result['conditions'],key=lambda c:c['settings']['replay_speed'])
        st.subheader('Results Summary')
        for col,c in zip(st.columns(2),chosen):
            with col.container(border=True):
                st.metric(f"{c['settings']['replay_speed']}× average response",f"{c['metrics']['mean_response_ms']['mean']:.4g} ms")
        figures=[bars(chosen,['mean_response_ms','p99_response_ms'],kind,'How long did responses take?')]
        counts=[c['miss_counts'][str(flow['deadline'])] for c in chosen]
        misses=go.Figure(go.Bar(x=[f"{c['settings']['replay_speed']}×" for c in chosen],y=counts,text=counts,textposition='outside',marker_color=[TOKENS['green'],TOKENS['brown']]))
        misses.update_yaxes(range=[0,max(1,max(counts)*1.2)],dtick=1 if max(counts)<5 else None)
        figures.append(figure_style(misses,f"Responses later than {flow['deadline']} ms",'Replay speed','Late batches (count)'))
    elif kind=='channels':
        chosen=sorted((c for c in result['conditions'] if c['settings']['mode']=='paced'),key=lambda c:c['settings']['channels'])
        st.subheader('Results Summary · paced response')
        for start in range(0,len(chosen),3):
            group=chosen[start:start+3]
            for col,c in zip(st.columns(len(group)),group):
                with col.container(border=True):
                    st.metric(f"{c['settings']['channels']} channels · {'recorded' if c['settings']['channel_type']=='real' else 'synthetic'}",f"{c['metrics']['mean_response_ms']['mean']:.4g} ms")
        figures=[channel_latency(chosen,('mean_response_ms',))]
        figures[0].update_xaxes(title_text='Number of channels')
        figures[0].update_yaxes(title_text='Mean response latency (ms)')
        st.caption('Mean response: average time from a batch’s scheduled release to its result reaching the main process. P99 summarizes unusually slow responses; repeated runs report the mean of their individual P99s.')
        if any(c['settings']['channel_type']!='real' for c in chosen):
            st.caption('Open diamonds mark synthetic extensions: time-shifted copies of recorded signals, not additional biological recording channels.')
    elif kind=='overhead':
        arm=result['spec']['investigation'];figures=charts(result,flow['deadline'])
        st.subheader({'minimal':'A · Computation and remaining timing','payload':'B · Full-array transfer · unpaced','compute':'C · Artificial computational work'}[arm])
        if arm=='minimal':
            paced=[c for c in result['conditions'] if c['settings']['mode']=='paced']
            figures.insert(1,bars(paced,['mean_response_ms'],kind,'Total response · paced'))
            st.caption('Measured scheduling, stage durations and compound coordination add to software response. Minimal work is not zero-cost work.')
        elif arm=='payload':
            st.caption('Both plots use unpaced runs. Response includes finite backlog; array bytes are the full transferred float32 payload, not extra neural decoding.')
            if any(c['settings']['channel_type']!='real' for c in result['conditions']):st.caption('Open diamonds identify synthetic payload extensions, not independently recorded channels.')
        else:
            st.caption('Artificial repetition of the same numerical work; original outputs remain unchanged. Capacity and paced response are separate comparisons.')
        for fig in figures:
            for trace in fig.data:
                if n==1:
                    trace.error_y=None
                    trace.error_x=None
    else:figures=charts(result,flow['deadline'])
    for index,fig in enumerate(figures):
        if kind=='architecture':
            mode='paced' if index==0 else 'unpaced'
            st.subheader('Response Latency · paced' if mode=='paced' else 'Processing Capacity · unpaced')
            st.write('Response latency measures how long one batch takes, from its scheduled arrival until the main process receives its result.' if mode=='paced' else 'Processing capacity is how many batches the computer can complete per second when the program runs without deliberately waiting between arrivals.')
            chosen={c['settings']['architecture']:c for c in result['conditions'] if c['settings']['mode']==mode}
            for col,arch in zip(st.columns(2),('sequential','multiprocessing')):
                c=chosen[arch];m=c['metrics']
                with col.container(border=True):
                    st.metric('Sequential' if arch=='sequential' else 'Three-process pipeline',f"{m['mean_response_ms']['mean']:.4g} ms" if mode=='paced' else f"{m['completion_batches_sec']['mean']:,.0f} batches/s")
                    if mode=='paced':st.caption(f"Mean run P99: {m['p99_response_ms']['mean']:.4g} ms")
            for trace in fig.data:
                if all(c['metrics']['mean_response_ms' if mode=='paced' else 'completion_batches_sec']['sample_sd'] is None for c in chosen.values()):trace.error_y=None
        st.plotly_chart(fig,width='stretch',config={'displayModeBar':False})
    if result['spec'].get('investigation')=='compute':
        st.caption('Work factors are separate studied levels. The capacity axis uses a log scale: equal vertical steps mean the same multiplicative change. Hover for measured values.')
    if kind=='arrival':
        st.subheader('Three Important Measurements')
        for col,(title,definition,values) in zip(st.columns(3),[
            ('Average Response Time','How long a batch takes on average.',[f"{c['metrics']['mean_response_ms']['mean']:.4g} ms" for c in chosen]),
            ('P99 Response Time','A way to understand unusually slow responses.',[f"{c['metrics']['p99_response_ms']['mean']:.4g} ms" for c in chosen]),
            ('Deadline Misses','Batches that took longer than your chosen deadline.',[f"{c['miss_counts'][str(flow['deadline'])]} of {c['total_batches']}" for c in chosen])]):
            col.markdown(f'<dl class="data-card"><dt>{title}</dt><dd>{definition}<br><br>'+ '<br>'.join(f"{c['settings']['replay_speed']}×: {v}" for c,v in zip(chosen,values))+'</dd></dl>',unsafe_allow_html=True)
    elif kind=='channels':
        st.markdown('**Supporting measurements · paced**')
        st.dataframe([{'Channels':c['settings']['channels'],'Input':'recorded' if c['settings']['channel_type']=='real' else 'synthetic extension','Mean response (ms)':c['metrics']['mean_response_ms']['mean'],'Mean run P99 (ms)':c['metrics']['p99_response_ms']['mean']} for c in chosen],hide_index=True,width='stretch')
        if any(c['settings']['mode']=='unpaced' for c in result['conditions']):
            st.subheader('Separate unpaced processing capacity')
            st.caption('Batches completed per second without deliberate replay waits. This is capacity, not paced response latency.')
            st.plotly_chart(charts(result)[1],width='stretch',config={'displayModeBar':False})
    elif kind=='architecture':
        st.caption('Concurrency can improve processing capacity without reducing individual response latency. The measured outcome depends on the workload and system.')
    elif kind=='overhead':
        st.caption('Detailed statistics, timing definitions and validated evidence are available below.')
    else:
        st.caption('Error bars show across-run sample standard deviation; one run has no estimate of variation. P99 is a per-run percentile: repeated studies show the mean of run P99s, not a pooled P99. Open diamond markers indicate synthetic extensions.')
        st.write('**Latency** is the elapsed time for one batch to reach the parent collector. **P99** describes the slow tail. **Capacity** counts batches completed per second in a separate unpaced run. A fast average does not guarantee every deadline.')
    with st.expander('Measurements, variation and timing details'):
        if kind=='overhead':
            st.caption('Error bars use actual across-run sample standard deviation; one repetition has no variation estimate. P99 is summarized per run and then averaged, not pooled. Paced response and separate unpaced capacity use different measurement modes.')
        if kind=='architecture':
            st.caption('Error bars show measured across-run sample standard deviation when repetitions permit it; a single run has no variation estimate. Repeated P99 values are the mean of each run’s P99, not a pooled percentile. Stage intervals include dispatch, instrumentation and possible preemption; compound coordination does not isolate serialization, the GIL or one runtime cause.')
        if kind=='channels':
            st.caption('Error bars show actual across-run sample standard deviation when repetitions permit it. A single run has no estimate of variation. P99 is computed per run; repeated results show the mean of run P99s, not a pooled percentile. Response runs from scheduled release to receipt by the parent collector.')
            if not any(c['settings']['mode']=='unpaced' for c in result['conditions']):
                st.plotly_chart(charts(result)[1],width='stretch',config={'displayModeBar':False})
        if kind=='arrival':
            st.caption('Response latency runs from scheduled release to receipt by the parent collector. Error bars show across-run sample standard deviation; one run has no variation estimate. P99 values summarize each run; repeated studies show the mean of run P99s, not a pooled percentile. Misses count every batch strictly above the selected deadline.')
            st.plotly_chart(arrival_trace(result,flow['deadline']),width='stretch',config={'displayModeBar':False})
            st.caption('Trace: at most the first 1,000 batches of repetition 1 per speed. Summary and miss counts use all validated repetitions.')
        st.dataframe(metric_table(result,flow['deadline']),hide_index=True,width='stretch')
        st.write('Paced completion rate includes replay waits and is not processing capacity. Unpaced response includes finite backlog. Maximum observed is the maximum across all runs, not a mean of maxima. Stage intervals include dispatch and instrumentation. Compound coordination includes final result delivery; do not add delivery again.')
        st.json(result['conditions'],expanded=False)
    with st.expander('Evidence and provenance'):
        if kind in ('arrival','channels','architecture','overhead'):st.caption(f"Study {result['study_id']} · {n} repetitions · {result['coverage']['jobs']} validated runs")
        st.write('Each row retains the exact settings, dataset hashes, input/threshold hashes, source, child run identifier and resolvable metric evidence IDs. Complete coverage and output equivalence were checked before display.')
        row=st.selectbox('Source run',result['rows'],format_func=lambda r:r['experiment_id'],key=kind+'_source_row')
        refs=list(row['evidence_ids'].values())
        ref=st.selectbox('Measurement evidence ID',refs,key=kind+'_evidence_ref')
        st.code(ref,language=None)
        if st.button('Resolve evidence',key=kind+'_resolve_evidence'):
            try:st.json(get_evidence(ref,store=service.store),expanded=False);st.success('Evidence resolved.')
            except (ExperimentError,OSError,ValueError):st.error('This evidence no longer resolves. Restore the original artifact and reload the study.')
        st.json({k:v for k,v in row.items() if k not in ('summary',)},expanded=False)
        st.download_button('Download validated study JSON',json.dumps(result,indent=2),file_name=result['study_id']+'.json',mime='application/json',key=kind+'_download')


def diagnostics():
    with st.expander('Saved research diagnostics · historical only'):
        st.write('Compute-only, timer-floor, startup and instrumentation measurements have distinct endpoints. They are saved diagnostics, not additional live investigations.')
        if not (ROOT/'results/runtime_study/stage2_main/validation.json').is_file():
            st.info('Saved historical diagnostics are unavailable on this deployment. All four live experiments remain available above.')
            return
        choice=st.selectbox('Diagnostic',['Compute-only','Timer floor','Startup','Instrumentation'],key='diagnostic_choice')
        if st.button('Load validated diagnostic',key='load_diagnostic'):
            try:
                section={'Compute-only':'compute','Timer floor':'timer','Startup':'startup','Instrumentation':'pipeline'}[choice]
                items=list_historical('stage2_main',section=section)
                if choice=='Instrumentation':items=[i for i in items if '_boundary_' in i['run_id']]
                if not items:raise ValueError('No matching registered diagnostic')
                record=load_historical('stage2_main',items[0]['run_id'],section=section)
                st.json(record.to_dict(),expanded=False)
                st.caption('Actual registered diagnostic source: '+record.run_id)
            except (ExperimentError,OSError,ValueError,KeyError):st.error('The registered diagnostic could not be validated.')


def experiment(kind,service,owner):
    flow=lesson(st.session_state,kind); item=EXPERIMENTS[kind]
    st.button('Back to Home',key='home_top',on_click=navigate,args=('home',))
    st.markdown(f'<div class="kicker">EXPERIMENT {item["number"]} · {item["title"]}</div>',unsafe_allow_html=True)
    if kind in ('arrival','channels','architecture','overhead'):
        st.markdown('<div class="guided-page"></div><style>.stMainBlockContainer:has(.guided-page){max-width:900px}.stMainBlockContainer:has(.guided-page) .data-card,.stMainBlockContainer:has(.guided-page) .flow span{border-radius:12px}</style>',unsafe_allow_html=True)
    st.title('Can the Computer Keep Up?' if kind=='arrival' else 'Does More Brain Data Make the Computer Slower?' if kind=='channels' else 'Are Three Processes Faster Than One?' if kind=='architecture' else 'Where Does Processing Time Go?')
    steps=ARRIVAL_STEPS if kind=='arrival' else OVERHEAD_STEPS if kind=='overhead' else STEPS
    if kind=='arrival':
        st.write('My program processes recorded brain signals and produces simulated responses. But what happens when new data arrives faster than the computer can process it?')
    elif kind=='channels':
        st.write('Each channel contains measurements from one recording location in the brain. What happens when my computer has to process more channels at the same time?')
    elif kind=='overhead':
        st.write('Why can multiprocessing hurt or help? Choose a controlled investigation to examine useful calculation, data movement or artificially increased work.')
    st.header(steps[0])
    if kind=='arrival':
        st.write('I compare the same recording at two replay speeds. A batch is a small group of samples from every selected channel; the computer processes each batch and produces a response.')
        _,configs=conditions(spec_for(kind,flow))
        try:
            metadata=json.loads((service.data_dir/'metadata.json').read_text())
            intervals=[c.batch_samples/metadata['sampling_rate_hz']/c.replay_speed*1000 for c in configs]
            window=3*max(intervals)
            for col,c,interval in zip(st.columns(2),configs,intervals):
                col.markdown(f'<dl class="data-card"><dt>{"Normal" if c.replay_speed==1 else "Faster"} Speed ({c.replay_speed:g}×)</dt><dd>One batch scheduled approximately every {interval:.1f} ms.<br>{"Normal-speed replay of the recording." if c.replay_speed==1 else "The same data arrives four times as often."}</dd></dl>',unsafe_allow_html=True)
            st.markdown('**Scheduled arrivals — the same time window**')
            for c,interval in zip(configs,intervals):
                count=min(c.batches,round(window/interval)+1)
                dots=''.join(f'<i style="left:{100*i*interval/window:.4f}%"></i>' for i in range(count))
                st.markdown(f'<div class="arrival-timeline"><strong>{c.replay_speed:g}×</strong><div>{dots}</div></div>',unsafe_allow_html=True)
            st.caption(f'Illustration only: 0–{window:.3f} ms of scheduled time, not measured processing. Intervals from the selected configuration: '+', '.join(f'{c.replay_speed:g}× = {v:.6f} ms' for c,v in zip(configs,intervals))+'.')
        except (OSError,ValueError,KeyError):
            st.error('The recording configuration could not be verified. Arrival spacing is unavailable.')
        st.caption('The original recording, number of batches and calculations stay the same. Only the scheduled replay rate changes; the recording’s sampling rate does not.')
        st.info('Hypothesis: Faster data arrival may cause longer response times or more missed deadlines.')
    elif kind=='channels':
        _,configs=conditions(spec_for(kind,flow))
        recorded=[c for c in configs if c.mode=='paced' and not c.synthetic_channels]
        for col,c in zip(st.columns(len(recorded)),recorded):
            grid='<div class="channel-grid" aria-hidden="true">'+'<i></i>'*c.channels+'</div>'
            col.markdown(f'<dl class="data-card"><dt>{c.channels} recorded channels</dt><dd>{grid}{c.channels*c.batch_samples} measurements per batch<br>{c.channels} channels × {c.batch_samples} samples.</dd></dl>',unsafe_allow_html=True)
        st.write('One processing batch contains consecutive samples from every selected channel. Each rectangle above represents one channel; more channels mean more measurements in each batch.')
        st.info('Hypothesis: More channels may increase processing work, but response time might not grow proportionally.')
        st.write('Scalability describes how a computer’s performance changes as the amount of work increases.')
    elif kind=='architecture':
        st.write('Every batch passes through three stages: detect neural activity, classify activity and generate a simulated output.')
        st.write('A process is a running instance of a program that carries out work. I compare one process doing all three stages with three processes sharing the pipeline, called multiprocessing.')
    elif kind=='overhead':
        for col,(arm,(title,_)) in zip(st.columns(len(INVESTIGATIONS)),INVESTIGATIONS.items()):
            with col.container(border=True):
                st.markdown('**'+title+'**')
                st.write(RESEARCH_QUESTIONS[arm])
                st.button('Selected' if flow['investigation']==arm else 'Investigate '+title[0],key='choose_overhead_'+arm,type='primary' if flow['investigation']==arm else 'secondary',on_click=select_investigation,args=(flow,arm),width='stretch')
        st.subheader(RESEARCH_QUESTIONS[flow['investigation']])
        st.info('Hypothesis: '+RESEARCH_HYPOTHESES[flow['investigation']])
        st.markdown('**Software response = scheduling delay + measured stage durations + compound coordination**')
        for col,(title,text) in zip(st.columns(3),[
            ('Scheduling delay','Time between scheduled release and actual arrival into the processing path.'),
            ('Measured stage durations','Time measured inside detection, classification and output stages.'),
            ('Compound coordination','Input dispatch, gaps between stages and final result delivery.')]):
            col.markdown(f'<dl class="data-card"><dt>{title}</dt><dd>{text}</dd></dl>',unsafe_allow_html=True)
        st.caption('Conceptual terms, not measured proportions. These intervals do not isolate Python interpretation, GIL, serialization or operating-system costs.')
    else:
        st.write(item['intro']);st.write(item['concept'])
        st.markdown('**Hypothesis to investigate**')
        st.write(INVESTIGATIONS[flow['investigation']][1] if kind=='overhead' else item['hypothesis'])
        st.caption('This is a testable systems hypothesis, not a guaranteed result. The validated measurements determine the observed outcome.')
    if kind=='architecture':
        st.subheader('Sequential — One Process')
        st.markdown('<div class="flow"><span>Detect A</span><b>→</b><span>Classify A</span><b>→</b><span>Output A</span><b>→</b><span>Detect B</span></div>',unsafe_allow_html=True)
        st.caption('One process completes batch A before starting batch B.')
        st.subheader('Three-Process Pipeline')
        st.markdown('<div class="overlap-example" aria-label="Concurrent work on three different batches"><div><strong>Process 1 · Detection</strong><span>Detect batch C</span></div><div><strong>Process 2 · Classification</strong><span>Classify batch B</span></div><div><strong>Process 3 · Output</strong><span>Generate output for batch A</span></div></div>',unsafe_allow_html=True)
        st.caption('Same interval, different batches. Each batch follows detection → queue → classification → queue → simulated output → result delivery. A single batch still passes through its stages in order.')
        st.info('Hypothesis: Using three processes may improve how many batches the system finishes per second, but communication between processes may increase the response time for an individual batch.')
    st.header(steps[1]);setup(kind,flow,service,owner)
    st.header(steps[2]);run_controls(kind,flow,service,owner)
    st.header(steps[3])
    results(kind,flow,service)
    st.header(steps[4])
    if kind=='arrival':
        result=flow['result']
        if result and result['coverage']['complete'] and result['validation_status']=='validated_complete_study':
            chosen=sorted(result['conditions'],key=lambda c:c['settings']['replay_speed'])
            a,b=chosen; av,bv=[c['metrics']['mean_response_ms']['mean'] for c in chosen]
            values=' '.join(f"{c['settings']['replay_speed']}×: {c['metrics']['mean_response_ms']['mean']:.4g} ms average; {c['miss_counts'][str(flow['deadline'])]} of {c['total_batches']} responses exceeded {flow['deadline']} ms." for c in chosen)
            for col,(title,text) in zip(st.columns(3),[
                ('What Happened?',values),
                ('Why Does This Matter?','Real-time systems organize incoming work around timing targets. Scheduling and slow responses can matter even when typical responses are quick.'),
                ('Key Takeaway',f"4× arrivals had {'higher' if bv>av else 'lower' if bv<av else 'equal'} average response time in this study. A fast average does not guarantee every deadline is met. This finite run does not establish a universal rule.")]):
                col.markdown(f'<dl class="data-card"><dt>{title}</dt><dd>{text}</dd></dl>',unsafe_allow_html=True)
        else:st.caption('Run and validate the comparison before drawing a conclusion.')
    elif kind=='channels':
        conclusions=channel_findings(flow['result']) if flow['result'] else []
        if conclusions:
            st.subheader(conclusions[0][0])
            st.write(conclusions[0][1])
            st.markdown(channel_analysis_svg(flow['result']),unsafe_allow_html=True)
            st.caption('Paced response latency · shorter bars mean faster responses. Synthetic inputs are time-shifted copies of recorded channels.')
            for col,(title,text) in zip(st.columns(2),conclusions[1:]):
                col.markdown(f'<dl class="data-card"><dt>{title}</dt><dd>{text}</dd></dl>',unsafe_allow_html=True)
        else:st.caption('Run and validate the comparison before drawing a conclusion.')
    elif kind=='architecture':
        conclusions=architecture_findings(flow['result']) if flow['result'] else []
        if conclusions:
            for col,(title,text) in zip(st.columns(3),conclusions):
                col.markdown(f'<dl class="data-card"><dt>{title}</dt><dd>{text}</dd></dl>',unsafe_allow_html=True)
        else:st.caption('Run and validate the comparison before drawing a conclusion.')
    elif kind=='overhead':
        result=flow['result']
        conclusions=overhead_findings(result) if result and result['spec']['investigation']==flow['investigation'] else []
        if conclusions:
            for title,text in conclusions:
                with st.container(border=True):
                    st.markdown('**'+title+'**');st.write(text)
        else:st.caption('A conclusion requires complete, validated evidence for the selected investigation.')
    elif flow['result']:
        st.write(findings(flow['result']))
        st.caption('This interpretation applies to the displayed study and its actual settings. Finite exploratory runs do not establish a universal architecture ranking.')
    else:
        st.write('Run a comparison or load validated previous results, then connect the observed differences to these principles:')
    if kind not in ('arrival','channels','architecture','overhead'):st.write(item['learn'])
    with st.expander('Methodology and scientific limits'):
        if kind in ('channels','architecture','overhead'):
            st.markdown('**Timing definitions**\n\n- Response latency = scheduling delay + measured stage time + compound coordination.\n- Unpaced capacity = completed batches ÷ collector-visible elapsed time. Paced completion includes replay waits; unpaced response includes finite backlog.\n\n**Validation**\n\nMatched input and threshold hashes, complete repetitions and equivalent outputs are required.\n\n**Interpretation limits**\n\n- These finite, single-machine software timings exclude physical acquisition and actuation; they offer no clinical or hard-real-time guarantee.\n- Repetitions describe observed variation, not universal bounds.\n- Compound intervals do not isolate Python, GIL, serialization or operating-system costs.')
        else:
            st.write('Response = arrival scheduling delay + measured stage-duration sum + compound coordination. Throughput = completed batches / finite collector-visible elapsed time. Matched input and threshold hashes, complete repetitions and equivalent outputs are required for the primary comparisons.')
            st.write('These are finite software measurements on one machine, not acquisition-to-actuation timing or a medical safety guarantee. Repetitions describe observed variation, not universal bounds. Compound coordination does not isolate Python interpretation, the GIL, serialization or operating-system costs.')
            if flow['result']:
                for limitation in flow['result']['limitations']:st.write(limitation)
    if kind=='overhead':diagnostics()
    st.button('Back to Home',key='home_bottom',on_click=navigate,args=('home',))
