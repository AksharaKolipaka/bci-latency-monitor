"""Charts and explanations calculated exclusively from validated study summaries."""
import pandas as pd
import plotly.graph_objects as go
from src.experiments.results import EvidenceRecord
from .traces import trace_for
from .theme import figure_style,TOKENS

COLORS=[TOKENS['green'],TOKENS['brown'],'#657056','#9a6641']
LABELS={'mean_detection_ms':'Detection','mean_decoding_ms':'Classification','mean_output_ms':'Simulated output','mean_response_ms':'Mean response','p99_response_ms':'Mean of run P99s',
    'mean_compute_ms':'Stage computation','mean_coordination_ms':'Compound coordination',
    'mean_scheduling_delay_ms':'Arrival scheduling','completion_batches_sec':'Processing capacity'}


def label(c,kind):
    s=c['settings']
    if kind=='arrival':return f"{s['replay_speed']}× arrival"
    if kind=='channels' or s['workload']=='payload':return f"{s['channels']} · {'recorded' if s['channel_type']=='real' else 'synthetic extension'}"
    arch='Sequential' if s['architecture']=='sequential' else 'Multiprocessing'
    if kind=='overhead':return f"{arch} · {'minimal' if s['workload']=='passthrough' else 'neural'}"
    return arch


def bars(chosen,metrics,kind,title,y='Time (ms)',stack=False):
    fig=go.Figure()
    horizontal=kind=='channels' and len(chosen)>3
    labels=[f"{c['settings']['channels']} {'recorded' if c['settings']['channel_type']=='real' else 'synthetic'}" for c in chosen] if horizontal else [label(c,kind) for c in chosen]
    for i,metric in enumerate(metrics):
        values=[c['metrics'][metric]['mean'] for c in chosen]
        error=None if stack else dict(type='data',array=[c['metrics'][metric]['sample_sd'] or 0 for c in chosen],visible=True)
        fig.add_bar(name=LABELS.get(metric,metric),x=values if horizontal else labels,y=labels if horizontal else values,
            orientation='h' if horizontal else 'v',marker_color=COLORS[i],
            error_x=error if horizontal else None,error_y=None if horizontal else error)
    fig.update_layout(barmode='stack' if stack else 'group')
    return figure_style(fig,title,y if horizontal else 'Controlled condition','Channels (count)' if horizontal else y,470 if horizontal else 380)


def lines(chosen,metric,xname,title,xlabel,ylabel):
    fig=go.Figure()
    for i,arch in enumerate(dict.fromkeys(c['settings']['architecture'] for c in chosen)):
        group=sorted([c for c in chosen if c['settings']['architecture']==arch],key=lambda c:c['settings'][xname])
        xs=[c['settings'][xname]*(6*4 if xlabel=='Payload array size (bytes)' else 1) for c in group]
        texts=[('Recorded input' if c['settings']['channel_type']=='real' else 'Synthetic extension') for c in group]
        fig.add_scatter(x=xs,y=[c['metrics'][metric]['mean'] for c in group],mode='lines+markers',
            name=arch.capitalize(),line=dict(color=COLORS[i],dash='solid' if i==0 else 'dash'),
            marker=dict(size=9,symbol=['circle' if c['settings']['channel_type']=='real' else 'diamond-open' for c in group]),
            text=texts,error_y=dict(type='data',array=[c['metrics'][metric]['sample_sd'] or 0 for c in group]),
            hovertemplate='%{x}<br>%{y:.4g}<br>%{text}<extra>%{fullData.name}</extra>')
    return figure_style(fig,title,xlabel,ylabel)


def channel_latency(chosen,metrics=('mean_response_ms','p99_response_ms')):
    fig=go.Figure()
    for i,m in enumerate(metrics):
        fig.add_scatter(x=[c['settings']['channels'] for c in chosen],y=[c['metrics'][m]['mean'] for c in chosen],
            name=LABELS[m],mode='lines+markers',line=dict(color=COLORS[i],dash='solid' if i==0 else 'dash'),
            marker=dict(symbol=['circle' if c['settings']['channel_type']=='real' else 'diamond-open' for c in chosen],size=9),
            text=[label(c,'channels') for c in chosen],hovertemplate='%{text}<br>%{y:.4g} ms<extra>%{fullData.name}</extra>',
            error_y=(dict(type='data',array=[c['metrics'][m]['sample_sd'] for c in chosen])
                if all(c['metrics'][m]['sample_sd'] is not None for c in chosen) else None))
    return figure_style(fig,'Response as the channel count grows · paced','Channels (count; open diamonds are synthetic)','Response latency (ms)')


def channel_findings(result):
    """Describe the observed sweep without assuming monotonic scaling or causation."""
    if not result['coverage']['complete'] or result['validation_status']!='validated_complete_study':return []
    paced=sorted((c for c in result['conditions'] if c['settings']['mode']=='paced'),key=lambda c:c['settings']['channels'])
    values=[c['metrics']['mean_response_ms']['mean'] for c in paced]
    direction=('stayed equal' if len(set(values))==1 else 'increased across the tested counts' if all(a<=b for a,b in zip(values,values[1:])) else 'decreased across the tested counts' if all(a>=b for a,b in zip(values,values[1:])) else 'varied without a consistent increase or decrease')
    return [('What Happened?',f'Mean response {direction}.'),
        ('Why Did It Happen?','More channels add measurements and calculation per batch. Total response also includes scheduling and coordination. This comparison does not isolate which contribution caused the observed pattern.'),
        ('Computer Systems Connection','Scalability compares growing work with observed performance. More calculation does not require proportionally longer total response. These finite runs on one computer do not establish a universal scaling law.')]


def architecture_findings(result):
    """Keep the observed latency and capacity rankings independent."""
    if not result['coverage']['complete'] or result['validation_status']!='validated_complete_study':return []
    groups={mode:{c['settings']['architecture']:c for c in result['conditions'] if c['settings']['mode']==mode} for mode in ('paced','unpaced')}
    latency=[groups['paced'][a]['metrics']['mean_response_ms']['mean'] for a in ('sequential','multiprocessing')]
    capacity=[groups['unpaced'][a]['metrics']['completion_batches_sec']['mean'] for a in ('sequential','multiprocessing')]
    faster='Sequential responded faster on average' if latency[0]<latency[1] else 'Three processes responded faster on average' if latency[1]<latency[0] else 'Both designs had equal mean response'
    more='Sequential completed more batches per second' if capacity[0]>capacity[1] else 'Three processes completed more batches per second' if capacity[1]>capacity[0] else 'Both designs had equal processing capacity'
    return [('Which Design Responded Faster?',f'{faster}: {latency[0]:.4g} ms sequential versus {latency[1]:.4g} ms with three processes, in paced runs.'),
        ('Which Design Processed More Batches?',f'{more}: {capacity[0]:,.0f} versus {capacity[1]:,.0f} batches/s, respectively, in separate unpaced runs.'),
        ('Why Might They Differ?','Different batches can overlap in a pipeline, while queues and result delivery also take work. These measurements do not isolate which cost caused the difference. The observed rankings apply to this study, not every workload.')]


def overhead_findings(result):
    """Answer each controlled research question from its own validated conditions."""
    if not result['coverage']['complete'] or result['validation_status']!='validated_complete_study':return []
    cs=result['conditions']; arm=result['spec']['investigation']
    if arm=='minimal':
        paced=[c for c in cs if c['settings']['mode']=='paced']
        descriptions={key:[] for key in ('Stages','Other intervals','Response')}
        for c in paced:
            s=c['settings'];m=c['metrics'];label=f"{s['architecture'].capitalize()} / {'minimal' if s['workload']=='passthrough' else 'neural'}"
            descriptions['Stages'].append(f"{label}: {m['mean_compute_ms']['mean']:.4g} ms inside stages.")
            descriptions['Other intervals'].append(f"{label}: {m['mean_scheduling_delay_ms']['mean']:.4g} ms scheduling + {m['mean_coordination_ms']['mean']:.4g} ms coordination.")
            descriptions['Response'].append(f"{label}: {m['mean_response_ms']['mean']:.4g} ms total response.")
        return [(title,' '.join(text)) for title,text in descriptions.items()]+[('What this tests','The minimal control retains dispatch, timing and result handling. It tests whether timing persists without most neural calculations; subtraction does not isolate an exact Python or communication cost.')]
    if arm=='payload':
        chosen=sorted(cs,key=lambda c:c['settings']['channels']);a,b=chosen[0],chosen[-1]
        samples=lambda c:c['settings']['channels']*c['settings']['batch_samples']*4
        return [('Payload and capacity',f"From {samples(a):,} to {samples(b):,} array bytes, measured unpaced capacity changed from {a['metrics']['completion_batches_sec']['mean']:,.0f} to {b['metrics']['completion_batches_sec']['mean']:,.0f} batches/s. These are the tested endpoints, not a fitted scaling law."),
            ('Coordination-related timing',f"Mean coordination changed from {a['metrics']['mean_coordination_ms']['mean']:.4g} to {b['metrics']['mean_coordination_ms']['mean']:.4g} ms. Unpaced response includes finite backlog; this is not a paced-latency experiment."),
            ('What this tests','Full arrays move through the multiprocessing stages with minimal calculation. This probes payload sensitivity, not additional neural decoding or an isolated serialization cost. Synthetic extensions are time-shifted copies, not independent recording channels.')]
    factors=sorted({c['settings']['work_factor'] for c in cs}); comparisons=[];wins=[];latency_wins=[];signs=[]
    for factor in factors:
        groups={mode:{c['settings']['architecture']:c for c in cs if c['settings']['work_factor']==factor and c['settings']['mode']==mode} for mode in ('paced','unpaced')}
        if any(set(group)!={'sequential','multiprocessing'} for group in groups.values()):
            return [('Evidence limitation','Paired paced and unpaced architecture measurements are missing; no crossover conclusion can be drawn.')]
        sq,mp=[groups['unpaced'][arch]['metrics']['completion_batches_sec']['mean'] for arch in ('sequential','multiprocessing')]
        sl,ml=[groups['paced'][arch]['metrics']['mean_response_ms']['mean'] for arch in ('sequential','multiprocessing')]
        comparisons.append(f'{factor}×: sequential {sq:,.0f}, three-process {mp:,.0f} batches/s; paced means {sl:.4g} and {ml:.4g} ms, respectively.')
        signs.append((factor,mp-sq))
        if mp>sq:
            wins.append(factor)
            if ml<sl:latency_wins.append(factor)
    switches=[f'{a}×–{b}×' for (a,av),(b,bv) in zip(signs,signs[1:]) if av*bv<0]
    crossover=('A capacity ranking change was observed between tested levels '+', '.join(switches)+'. The exact crossover point was not measured.' if switches else 'No capacity ranking reversal was observed between adjacent tested levels; this does not establish an exact crossover threshold.')
    return [('Measured comparisons',' '.join(comparisons)),
        ('Did throughput cross over?',('Three processes had higher capacity at '+', '.join(f'{v}×' for v in wins)+'. ' if wins else 'Three processes did not exceed sequential capacity at any tested level. ')+crossover),
        ('Did higher capacity mean lower latency?',('Among levels with higher three-process capacity, lower three-process paced latency also occurred at '+(', '.join(f'{v}×' for v in latency_wins) if latency_wins else 'none of those tested levels')+'.' if wins else 'There was no level with higher three-process capacity in this study, so that tradeoff was not observed.')),
        ('Interpretation limits','Repeated numerical work is artificial workload scaling, not improved neural decoding. Overlap and coordination can contribute to tradeoffs, but these finite software timings do not isolate an exact Python, GIL, serialization or operating-system cost.')]


def channel_analysis_svg(result):
    """Compact, accessible comparison using only validated paced means."""
    if not channel_findings(result):return ''
    chosen=sorted((c for c in result['conditions'] if c['settings']['mode']=='paced'),key=lambda c:c['settings']['channels'])
    maximum=max(c['metrics']['mean_response_ms']['mean'] for c in chosen)
    rows=[]
    for index,c in enumerate(chosen):
        y=66+index*44; value=c['metrics']['mean_response_ms']['mean']
        recorded=c['settings']['channel_type']=='real';color=TOKENS['green'] if recorded else TOKENS['brown']
        rows.append(f'<text x="16" y="{y}">{c["settings"]["channels"]}</text><text x="100" y="{y}" fill="{color}">{"Recorded" if recorded else "Synthetic"}</text><rect x="215" y="{y-15}" width="{180*value/maximum if maximum else 0:.3f}" height="18" rx="4" fill="{color}"/><text x="484" y="{y}" text-anchor="end">{value:.4g} ms</text>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 {86+44*(len(chosen)-1)}" role="img" aria-labelledby="channel-analysis-title" style="display:block;width:100%;max-width:540px;margin:0 auto;height:auto;font-family:Figtree,sans-serif;font-size:17px;fill:{TOKENS["text"]}"><title id="channel-analysis-title">Validated mean response latency by channel count; smaller bars mean shorter response times.</title><rect width="500" height="100%" rx="12" fill="{TOKENS["light_sage"]}"/><g font-size="14" font-weight="600"><text x="16" y="28">Channels</text><text x="100" y="28">Input</text><text x="484" y="28" text-anchor="end">Mean response</text></g>{"".join(rows)}</svg>'


def arrival_trace(result,deadline):
    fig=go.Figure()
    # A representative first repetition per condition; metrics still include all runs.
    for i,row in enumerate(r for r in result['rows'] if r['repeat']==1):
        raw=trace_for(EvidenceRecord(**row['record']),limit=1000)
        fig.add_scatter(x=raw['batch_id'],y=raw['latency_ms'],mode='lines',name=f"{row['record']['replay_speed']}× · repeat 1",
                       line=dict(color=COLORS[i],dash='solid' if i==0 else 'dash'))
    fig.add_hline(y=deadline,line_dash='dot',line_color=TOKENS['text'],annotation_text=f'{deadline} ms analysis threshold')
    return figure_style(fig,'Individual-batch response · first repetition','Batch (index)','Collector-visible response (ms)')


def charts(result,deadline=5):
    kind=result['spec']['kind']; investigation=result['spec']['investigation']
    paced=[c for c in result['conditions'] if c['settings']['mode']=='paced']
    capacity=[c for c in result['conditions'] if c['settings']['mode']=='unpaced']
    if kind=='arrival':return [bars(paced,['mean_response_ms','p99_response_ms'],kind,'Response latency · paced'),arrival_trace(result,deadline)]
    if kind=='channels':return [channel_latency(paced),
        lines(capacity,'completion_batches_sec','channels','Processing capacity · unpaced','Channels (count; open diamonds are synthetic)','Capacity (batches/s)') if capacity else
        bars(paced,['mean_detection_ms','mean_decoding_ms','mean_output_ms'],kind,'Measured stages · paced')]
    if kind=='architecture':return [bars(paced,['mean_response_ms','p99_response_ms'],kind,'Response latency · paced'),
        bars(capacity,['completion_batches_sec'],kind,'Processing capacity · unpaced','Capacity (batches/s)')]
    if investigation=='minimal':
        primary=bars(paced,['mean_scheduling_delay_ms','mean_compute_ms','mean_coordination_ms'],kind,'Where the measured response time goes · paced',stack=True)
        return [primary]+([bars(capacity,['completion_batches_sec'],kind,'Processing capacity · unpaced','Capacity (batches/s)')] if capacity else [])
    if investigation=='payload':
        fig=go.Figure()
        for i,metric in enumerate(('mean_response_ms','mean_coordination_ms')):
            fig.add_scatter(x=[c['settings']['channels']*6*4 for c in capacity],
                y=[c['metrics'][metric]['mean'] for c in capacity],name=LABELS[metric],mode='lines+markers',
                line=dict(color=COLORS[i],dash='solid' if i==0 else 'dash'),
                marker=dict(size=9,symbol=['circle' if c['settings']['channel_type']=='real' else 'diamond-open' for c in capacity]),
                error_y=dict(type='data',array=[c['metrics'][metric]['sample_sd'] or 0 for c in capacity]))
        figure_style(fig,'Full-array transfer · unpaced','Payload array size (bytes)','Response / coordination (ms)')
        return [fig,lines(capacity,'completion_batches_sec','channels','Payload sensitivity · unpaced','Payload array size (bytes)','Capacity (batches/s)')]
    capacity_fig=lines(capacity,'completion_batches_sec','work_factor','Artificial repeated work · unpaced','Studied artificial work factor (×)','Capacity (batches/s; log scale)')
    response_fig=lines(paced,'mean_response_ms','work_factor','Individual-batch response · paced','Studied artificial work factor (×)','Response latency (ms)')
    for fig in (capacity_fig,response_fig):fig.update_xaxes(type='category',categoryorder='array',categoryarray=sorted({c['settings']['work_factor'] for c in capacity}))
    capacity_fig.update_yaxes(type='log',dtick=1,tickformat='~s')
    return [capacity_fig,response_fig]


def metric_table(result,deadline=5):
    rows=[]
    for c in result['conditions']:
        s=c['settings']; m=c['metrics']; n=c['total_batches']; misses=c['miss_counts'][str(deadline)]
        rows.append({'Condition':label(c,result['spec']['kind']),'Mode':s['mode'],'Artificial work (×)':s['work_factor'],
            'Mean response (ms)':m['mean_response_ms']['mean'],'Mean run P99 (ms)':m['p99_response_ms']['mean'],
            'Maximum observed (ms)':c['maximum_observed_ms'],'Misses (count)':misses,'Batches (count)':n,
            f'Miss rate above {deadline} ms (%)':100*misses/n,'Stage compute (ms)':m['mean_compute_ms']['mean'],
            'Coordination (ms)':m['mean_coordination_ms']['mean'],'Capacity (batches/s)':m['completion_batches_sec']['mean'],
            'Run count':m['mean_response_ms']['n'],'Response SD (ms)':m['mean_response_ms']['sample_sd']})
    return pd.DataFrame(rows)


def findings(result):
    """Describe observed direction, never a universal prewritten winner."""
    cs=result['conditions']; kind=result['spec']['kind']
    if kind=='arrival':
        a,b=sorted(cs,key=lambda c:c['settings']['replay_speed'])
        av,bv=(c['metrics']['mean_response_ms']['mean'] for c in (a,b))
        return f'At 1×, mean response was {av:.4g} ms; at 4×, it was {bv:.4g} ms. Faster arrival had '+('higher' if bv>av else 'lower' if bv<av else 'equal')+' mean response in this study. Compare the misses and slow tail before judging reliability.'
    if kind=='channels':
        paced=sorted((c for c in cs if c['settings']['mode']=='paced'),key=lambda c:c['settings']['channels'])
        a,b=paced[0],paced[-1]; av,bv=(c['metrics']['mean_response_ms']['mean'] for c in (a,b))
        return f"Across {a['settings']['channels']} to {b['settings']['channels']} channels, mean response changed from {av:.4g} to {bv:.4g} ms. These endpoints do not establish a linear scaling law. Open diamond markers indicate synthetic extensions."
    if kind=='overhead' and result['spec']['investigation']=='payload':
        return 'These arrays are transferred in full; this is a payload-size investigation, not extra neural decoding. Unpaced response includes waiting behind other batches. The table separates it from measured coordination and capacity.'
    if kind=='overhead' and result['spec']['investigation']=='minimal':
        parts=[]
        for arch in ('sequential','multiprocessing'):
            group={c['settings']['workload']:c for c in cs if c['settings']['mode']=='paced' and c['settings']['architecture']==arch}
            a=group['passthrough']['metrics']['mean_coordination_ms']['mean']
            b=group['neural']['metrics']['mean_coordination_ms']['mean']
            parts.append(f'{arch.capitalize()} compound coordination was {a:.4g} ms with minimal processing and {b:.4g} ms with neural work.')
        return ' '.join(parts)+' The minimal control still performs dispatch, timing and message handling. This comparison does not isolate an exact interpretation, serialization or GIL cost.'
    factor=128 if kind=='overhead' and result['spec']['investigation']=='compute' else 1
    group=[c for c in cs if c['settings']['mode']=='paced' and c['settings']['work_factor']==factor and c['settings']['workload']=='neural']
    if len(group)!=2:return 'Compare the measured stage sums with compound coordination. The minimal control still performs timing, dispatch and message handling; subtracting it does not isolate one runtime mechanism.'
    seq=next(c for c in group if c['settings']['architecture']=='sequential'); mp=next(c for c in group if c['settings']['architecture']=='multiprocessing')
    a,b=(c['metrics']['mean_response_ms']['mean'] for c in (seq,mp))
    winner='Sequential' if a<b else 'Multiprocessing' if b<a else 'Neither architecture'
    text=f'{winner} had the lower mean paced response here: sequential {a:.4g} ms and multiprocessing {b:.4g} ms.'
    unpaced=[c for c in cs if c['settings']['mode']=='unpaced' and c['settings']['work_factor']==factor and c['settings']['workload']=='neural']
    if len(unpaced)==2:
        values={c['settings']['architecture']:c['metrics']['completion_batches_sec']['mean'] for c in unpaced}
        text+=f" Separate unpaced capacity was {values['sequential']:.4g} batches/s sequential and {values['multiprocessing']:.4g} batches/s multiprocessing. Capacity counts completed batches per second; latency times one batch's response."
    if factor!=1:text+=' This comparison uses artificial 128× repeated numerical work. It does not improve decoding accuracy.'
    return text
