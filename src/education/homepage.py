"""Data-first landing page, with exactly four experiment destinations."""
import streamlit as st
import json
from .recording import load_recording,waveform
from .site_content import EXPERIMENTS


def navigate(kind):
    st.session_state['page']=kind


def home():
    st.markdown('<div class="kicker">COMP 690 Final Project</div>',unsafe_allow_html=True)
    st.title('Hi! Welcome to NeuroLab.')
    st.write('Brain-computer interfaces (BCIs) use electrical signals from the brain to help computers generate commands. But how quickly can a computer process those signals, and what happens when it takes too long?')
    st.markdown('For my COMP 690 final project, I built a neural-signal processing system that measures **response latency, processing speed and timing delays**.')
    st.write('I created NeuroLab to share my findings and help you explore how computer systems handle brain data through four interactive experiments.')
    st.header('Meet Our Data')
    st.subheader('Where does brain data come from?')
    st.markdown('Our brain contains billions of cells called **neurons**. These cells communicate using electrical and chemical signals. When neurons are active, they create tiny electrical changes that scientists can measure.')
    st.markdown('Researchers at the **Allen Institute** recorded these electrical signals from the brains of mice using thin devices called **Neuropixels probes**. These probes contain many tiny recording sites that measure electrical activity at different locations inside the brain.')
    st.markdown("The recordings are part of the Allen Institute’s **Visual Coding Neuropixels dataset**, which helps researchers study how the brain processes visual information.")
    st.write('For NeuroLab, I selected one minute of these real recordings as input to my software. Rather than recording new brain activity, I replay existing data to test how quickly my program can process it.')
    st.subheader('Understanding our recording')
    for col,(title,detail) in zip(st.columns(3),[
        ('93<br>Channels','A channel is one stream of electrical measurements from a recording location. The program processes signals from 93 locations.'),
        ('~1,250<br>Samples per second','A sample is one measurement at one moment. Each channel has about 1,250 samples per second: its sampling rate.'),
        ('60 sec<br>Recording length','One minute of real, previously recorded activity. The program replays it to simulate data arriving over time; it is not collected live.')]):
        col.markdown(f'<dl class="data-card"><dt>{title}</dt><dd>{detail}</dd></dl>',unsafe_allow_html=True)
    st.subheader('A Real Brain Signal')
    st.write("This graph shows a small portion of electrical activity recorded from a mouse’s brain. The dataset has 93 channels, but we’re looking at just one to understand an individual brain signal.")
    try:
        meta,times,values,sha=load_recording()
        st.plotly_chart(waveform(meta,times,values),width='stretch',config={'displayModeBar':False})
        st.markdown('**How to read the graph**\n\n| Part | What it means |\n|---|---|\n'
            '| **Time (x-axis)** | When the signal was measured, in milliseconds. One millisecond is one-thousandth of a second. |\n'
            '| **Voltage (y-axis)** | The strength and direction of the measured electrical signal, in microvolts. One microvolt is one-millionth of a volt. |\n'
            '| **Signal line** | Connects the measurements; each point represents one sample. |\n'
            '| **Peaks and dips** | Increases and decreases in the electrical voltage near the recording site. |')
        st.markdown('**What should you notice?** The electrical signal keeps changing, even over a very short period.')
        st.markdown('**Why does this matter?** My program analyzes these measurements to detect signal activity and generate a simulated response. In the experiments that follow, we’ll investigate how quickly the computer can complete that processing.')
        with st.expander('Recording source & technical details'):
            st.markdown('**Source:** Allen Institute · **Recorded from:** mouse brain · **Signal type:** local field potential (LFP).\n\nLFP reflects electrical activity associated with nearby populations of neurons. A peak is not necessarily a single neuron firing, and the graph does not directly reveal thoughts.')
            st.markdown('[Allen Institute dataset](https://brain-map.org/our-research/circuits-behavior/visual-coding) · [AllenSDK data access documentation](https://allensdk.readthedocs.io/en/latest/_static/examples/nb/ecephys_data_access.html)')
            provenance={'dataset':meta['dataset'],'session_id':meta['session_id'],'probe_id':meta['probe_id'],
                'channel_1_id':meta['channel_ids'][0],'sampling_rate_hz':meta['sampling_rate_hz'],
                'duration_seconds':meta['duration_seconds'],'shape':[93,meta['num_samples']],
                'format':'NumPy .npy','dtype':'float32','stored_units':meta['units'],'data_sha256':sha}
            st.markdown('**Session:** '+str(meta['session_id'])+' · **Probe:** '+str(meta['probe_id']))
            st.write(f"Exact sampling rate: {meta['sampling_rate_hz']} Hz. Recording shape: 93 channels × {meta['num_samples']} samples. Stored as float32 volts in a NumPy file; displayed as microvolts.")
            st.caption('The provenance download includes recording identifiers, exact sampling rate, dimensions, format, units and the data-file SHA-256 checksum.')
            st.download_button('Download recording provenance',json.dumps(provenance,indent=2),file_name='recording_provenance.json',mime='application/json',key='recording_provenance')
    except (OSError,ValueError,KeyError):
        st.error('The local recorded data could not be verified. Restore the prepared dataset to see its waveform.')
    st.header('How I Process the Data')
    st.write('I use the same recorded brain data in every experiment. Instead of processing the entire recording at once, I split it into small batches.')
    st.markdown('Each batch contains **6 samples per selected channel**: about **4.8 milliseconds of recorded brain activity**.')
    st.subheader('From Brain Recording to Measured Result')
    st.markdown('<div class="flow overview-flow" aria-label="From recording to performance measurements">'
        '<span><strong>Recorded Brain Data</strong><small>Real LFP signals from the Allen Institute dataset.</small></span><b aria-hidden="true">→</b>'
        '<span><strong>Split Into Small Batches</strong><small>6 samples per selected channel; ≈ 4.8 ms of recorded time.</small></span><b aria-hidden="true">→</b>'
        '<span><strong>Processing Pipeline</strong><small>Detect activity → Classify activity → Simulated output.</small></span><b aria-hidden="true">→</b>'
        '<span><strong>System Architecture</strong><small>Sequential or multiprocessing.</small></span><b aria-hidden="true">→</b>'
        '<span><strong>Performance Measurements</strong><small>Latency, throughput and deadline misses.</small></span></div>',unsafe_allow_html=True)
    st.subheader('What happens inside the pipeline?')
    st.markdown('<div class="flow pipeline-cards" aria-label="Three processing stages">'
        '<span><strong>1. Detect Neural Activity</strong><small>I check each channel for signals that cross a calibrated threshold.</small><small><strong>Output:</strong> Event counts per channel.</small></span><b aria-hidden="true">→</b>'
        '<span><strong>2. Classify Neural Activity</strong><small>I label a batch high activity if at least 10% of selected channels show events; otherwise, low activity.</small><small><strong>Output:</strong> High or low activity.</small></span><b aria-hidden="true">→</b>'
        '<span><strong>3. Generate a Simulated Output</strong><small>I convert the activity label into a simple software response.</small><small><strong>Output:</strong> Trigger or no trigger.</small></span></div>',unsafe_allow_html=True)
    st.markdown('`HIGH_ACTIVITY` → `SIMULATED_TRIGGER` · `LOW_ACTIVITY` → `NO_TRIGGER`')
    st.subheader('Two Architectures I Compare')
    st.markdown('| Sequential | Multiprocessing |\n|---|---|\n'
        '| One process runs all three stages. | Three processes split the stages. |\n'
        '| One batch finishes before the next is processed. | Different batches can occupy different stages at the same time. |\n'
        '| No inter-process stage queues. | More concurrency, with queue and communication work. |')
    st.markdown('**Sequential — one batch at a time**\n\nDetect A → Classify A → Output A → Detect B')
    st.markdown('**Multiprocessing — different batches can overlap**')
    st.markdown('<div class="overlap-example" aria-label="Three processes working on different batches concurrently">'
        '<div><strong>Detection process</strong><span>Detect C</span></div>'
        '<div><strong>Classification process</strong><span>Classify B</span></div>'
        '<div><strong>Output process</strong><span>Output A</span></div></div>',unsafe_allow_html=True)
    st.caption('Each row shows a different process working during the same interval. A, B and C are different batches; this is an illustration, not a measured timing trace.')
    st.subheader("What I Measure")
    st.markdown('| Metric | Meaning |\n|---|---|\n'
        '| **Response latency** | How long one batch takes, from its scheduled release until its result reaches the parent collector (the main process receiving results). |\n'
        '| **Throughput** | Batches completed per second, measured in a separate run without paced arrivals. |\n'
        '| **Deadline misses** | Batches whose response latency exceeds the chosen time limit. |')
    st.write('I use these measurements to study how arrival speed, channel count and execution architecture affect performance.')
    with st.expander('Technical details: processing and timing'):
        st.markdown('**Detection and calibration.** Before timing begins, I calibrate one threshold per channel from a baseline segment using median absolute deviation (MAD). Calibration is not repeated inside each timed batch.')
        st.latex(r'\mathrm{MAD}=\mathrm{median}(|x-\mathrm{median}(x)|),\qquad T=\max(3\times1.4826\times\mathrm{MAD},\epsilon_{\mathrm{float32}})')
        st.write('Detection compares the absolute signal amplitude with the channel threshold. It counts the start of each above-threshold excursion within a batch, including an above-threshold first sample, rather than counting every above-threshold sample as a separate event.')
        st.markdown('**Classification.** A channel is active if its event count is greater than zero. If at least **10% of selected channels** are active, the batch is `HIGH_ACTIVITY`; otherwise it is `LOW_ACTIVITY`.')
        st.markdown('**Simulated output.** `HIGH_ACTIVITY` → `SIMULATED_TRIGGER`; `LOW_ACTIVITY` → `NO_TRIGGER`. This is a simple activity rule, not thought decoding or a medical decision.')
        st.markdown('| Additional timing | Meaning |\n|---|---|\n'
            '| **Computation time** | Sum of measured intervals inside the three processing stages. |\n'
            '| **Coordination time** | Input dispatch, gaps between stages and final result delivery; a compound interval, not an isolated communication cost. |')
        st.write('Response timing runs from scheduled release to receipt by the parent collector. Initial scheduling delay is reported separately from computation and coordination. Throughput comes from separate unpaced capacity runs. These software timings exclude physical signal acquisition and actuation, and do not isolate an exact Python interpreter overhead.')
    st.header('Choose an Experiment')
    st.write("Explore four questions about computer systems performance.")
    for pair in (list(EXPERIMENTS.items())[:2],list(EXPERIMENTS.items())[2:]):
        for col,(kind,item) in zip(st.columns(2),pair):
            with col.container(border=True):
                st.markdown(f'<div class="card-label">EXPERIMENT {item["number"]}</div><div class="small-title">{item["title"]}</div>',unsafe_allow_html=True)
                st.write(item['question'])
                st.button(f'Explore Experiment {item["number"]}',key='open_'+kind,on_click=navigate,args=(kind,),width='stretch')
