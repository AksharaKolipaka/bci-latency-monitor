# NeuroLab

**COMP 690 — Systems Principles**

NeuroLab is an interactive Streamlit application that explores how computer systems process neural signals. It replays a recorded mouse brain signal through activity detection, classification, and simulated output, then measures latency, throughput, and deadline misses.

The project compares a sequential pipeline with a multiprocessing pipeline and examines how arrival rate, channel count, computation, and coordination affect performance.

## Experiments

| Experiment | Question |
|---|---|
| Processing Speed and Deadlines | How do 1× and 4× arrival rates affect latency and deadline misses? |
| Number of Brain Channels | How does channel count affect processing time? |
| Sequential vs. Parallel Processing | How do the two architectures compare in response latency and throughput? |
| Where Does Processing Time Go? | How do computation, payload size, and repeated work affect performance? |

Each experiment introduces a hypothesis, provides setup controls, runs the pipeline, and presents measurements and analysis.

## Getting started

Use **Python 3.11** on macOS or Linux. Windows users need WSL2 because the process runner uses POSIX process groups and file locking.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Prepare the recording

The prepared recording and its metadata are included so the application can run immediately after installation:

```text
data/processed/
├── metadata.json
└── neural_data.npy
```

The recording is a 60-second excerpt from the Allen Visual Coding Neuropixels dataset: session `715093703`, probe `810755797`, 93 channels, and 75,000 samples. The array contains `float32` local field potential (LFP) measurements in volts, sampled at approximately 1,250 Hz.

To prepare a new excerpt, install `allensdk==2.16.2` in a separate Python 3.10 environment, then run these commands from the project root using that environment:

```sh
python scripts/prepare_data.py
python experiments/validate_data.py
```

Preparation downloads several GB and writes both processed files. Preserve any existing validated recording before running it, and check the resulting probe and metadata before comparing it with historical evidence.

### Start the application

From the application environment:

```sh
python -m streamlit run src/education/app.py --server.port 8502
```

Open [localhost:8502](http://localhost:8502). New experiments save their results locally under `results/`.

## Streamlit Community Cloud

Deploy from [Streamlit Community Cloud](https://share.streamlit.io) with these settings:

| Setting | Value |
|---|---|
| Repository | `AksharaKolipaka/bci-latency-monitor` |
| Branch | `main` |
| Main file path | `src/education/app.py` |
| Python version (Advanced settings) | `3.11` |

The repository includes the recording, dependencies, theme and fonts. Docker and API credentials are not required. All four live experiments run on the hosting machine; their timings reflect that machine's resources and load. Keep the default workload for an initial demonstration, then test larger settings within the host's resource limits.

Original historical research archives are excluded. Their optional diagnostic controls display an availability notice when those archives are absent. New experiment history is temporary and may be lost when the hosted app restarts; download study JSON from the results page to retain it.

## Tests

Run the tests that use synthetic fixtures without downloading the recording or restoring historical results:

```sh
python -m pytest tests -q -m "not local_assets"
```

The `local_assets` test modules cover the recording-backed website and historical evidence. To run the full suite in the original local environment, restore the recording, local Streamlit configuration, and these complete evidence directories:

```text
results/runtime_study/stage2_main/
results/stress_tests/20261108_213032_895943/
```

```sh
python -m pytest tests -q
```

Synthetic test fixtures are separate from the recorded data used for research measurements.

## Project structure

| Path | Purpose |
|---|---|
| `src/education/` | Streamlit interface, charts, and experiment workflow |
| `src/pipeline/` | Detection, classification, and simulated output stages |
| `src/experiments/` | Experiment configuration, execution, storage, and evidence APIs |
| `src/studies/` | Controlled comparisons and study orchestration |
| `src/monitoring/` | Diagnostic dashboard and metrics |
| `scripts/` | Data preparation and command-line runners |
| `experiments/` | Research benchmarks, analysis, and validators |
| `tests/` | Pipeline, backend, study, and interface tests |

## Measurement scope

Response latency is measured from a batch's scheduled release until its result reaches the parent collector. Throughput is measured separately in unpaced runs. These software measurements exclude physical signal acquisition and actuation.

Channel counts above 93 use deterministic, time-shifted extensions of the recorded channels. Repeated computation adds artificial workload. Reported aggregate P99 values average per-run P99s rather than pooling samples. Coordination measurements combine several sources of overhead and do not isolate an exact Python or GIL cost.

The output is simulated; the project does not control a physical device or establish clinical or hard real-time guarantees.

Bundled Figtree fonts retain their [SIL Open Font License](src/education/static/fonts/OFL.txt).
