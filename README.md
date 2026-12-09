# NeuroLab

**COMP 690 — Systems Principles · Final project artifact**

[Live website](https://neurolab-comp690.streamlit.app/) · [Source repository](https://github.com/AksharaKolipaka/bci-latency-monitor)

NeuroLab investigates how arrival rate, channel count, and computational workload affect neural-signal processing latency and throughput, and when a three-process pipeline outperforms sequential execution. It replays recorded mouse local field potential (LFP) signals through **activity detection → classification → simulated output**.

The sequential architecture executes all three stages in one process. The multiprocessing architecture overlaps different batches across three worker processes, using bounded queues and a parent collector. Both execute the same neural functions and use a common collector-visible response endpoint.

| Interactive experiment | Controlled question |
|---|---|
| 1. Arrival Rate and Deadlines | How do 1× and 4× replay affect response latency and deadline misses? |
| 2. Number of Brain Channels | How does channel count affect processing time and scalability? |
| 3. Sequential vs. Multiprocessing | How do paced response latency and separate unpaced capacity compare? |
| 4. Computation and Data Transfer | What changes with minimal processing, full-array transfer, and artificial repeated computation? |

**Website versus report study.** The website is an educational interface that runs new, short comparisons: by default, 64 six-sample batches and one repetition per condition. The report uses the preserved **Stage 2 main study**, with 500 pipeline runs, five repetitions, separate controls, and the configuration below. Website jobs start fresh worker sessions per child job; the research collector reuses workers across drained conditions within each channel/repetition. The website's default runs do not recreate the full research protocol or its original numbers.

## 1. Artifact contents and reviewer access

| Available in a fresh Git checkout | Separate local/submission artifacts |
|---|---|
| Source, tests, pinned direct dependencies, Streamlit configuration, fonts, and the prepared recording plus metadata | Original `results/runtime_study/stage2_main/`, corrected pilot, other historical results, and `docs/` |

The GitHub repository is currently private: a reviewer needs repository access or a supplied source archive. The website is public. **Original research results and technical documentation are not tracked in Git, and this repository does not currently provide an archive download URL.** A fresh clone can launch the website, run new studies, and generate new figures; verifying the report's original measurements requires the companion evidence archive. Section 8 lists the submission items still needed.

## 2. Quick start

Use **Python 3.11** on macOS or Linux; Windows users need WSL2 because the job runner uses POSIX process groups and `fcntl` file locking. Run all commands from the repository root unless stated otherwise.

```sh
git clone https://github.com/AksharaKolipaka/bci-latency-monitor.git
cd bci-latency-monitor
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/validate_data.py
python -m streamlit run src/education/app.py --server.address 127.0.0.1 --server.port 8502
```

Open [localhost:8502](http://localhost:8502), choose an experiment, and click **Run Experiment**. No API key, database, Docker setup, or recording download is needed. Keep the browser open while a study runs; progress polling advances the coordinator, and abandoned sessions can be cancelled by the browser lease. Stop the server with `Ctrl+C`.

[requirements.txt](requirements.txt) pins NumPy 1.23.5, pandas 1.5.3, Matplotlib 3.10.9, pytest 9.2.0, Streamlit 1.65.0, and Plotly 7.1.0. These are direct dependency pins, not a complete transitive environment lock. Python 3.11 is the verified application runtime; the original report measurements used CPython 3.10.22. For a closer historical environment, use Python 3.10 in a separate clone with the same dependency file. AllenSDK is needed only for optional offline data preparation.

### Recording and provenance

Both [neural_data.npy](data/processed/neural_data.npy) and [metadata.json](data/processed/metadata.json) are tracked. The array file is 27,900,128 bytes (about 27.9 MB); it contains 93 × 75,000 `float32` values in volts.

| Property | Preserved value |
|---|---|
| Dataset / signal | Allen Visual Coding Neuropixels / mouse LFP |
| Session / probe | `715093703` / `810755797` |
| Sampling rate / timestamp span | 1249.997948247518 Hz / 59.99929848299721 seconds |
| Recording array SHA-256 | `df3b1020d43fb8094a8cd1838da575890ea5ef2aefeda32ef29ac56e4c5fbf54` |
| Metadata SHA-256 | `302a4e77a646d59ad2f76907346b0084c0708271ea35155e5d0080fbaccb78bc` |

The data validator checks shape, sampling consistency, finite values, channel variation, and batch cadence. To additionally check exact recording identity:

```sh
python - <<'PY'
import hashlib
from pathlib import Path
expected = {
    "neural_data.npy": "df3b1020d43fb8094a8cd1838da575890ea5ef2aefeda32ef29ac56e4c5fbf54",
    "metadata.json": "302a4e77a646d59ad2f76907346b0084c0708271ea35155e5d0080fbaccb78bc",
}
for name, checksum in expected.items():
    assert hashlib.sha256((Path("data/processed") / name).read_bytes()).hexdigest() == checksum, name
print("Recording and metadata hashes match the report inputs.")
PY
```

**Optional re-download/preparation:** do this only if investigating the upstream preparation procedure. It requires Python 3.10, network access, and several GB for AllenSDK's raw session/LFP cache. Use a disposable second clone so preparation cannot overwrite the submitted recording:

```sh
NEUROLAB_DATA_WORK="$(mktemp -d)"
git clone https://github.com/AksharaKolipaka/bci-latency-monitor.git "$NEUROLAB_DATA_WORK/source"
python3.10 -m venv "$NEUROLAB_DATA_WORK/venv"
"$NEUROLAB_DATA_WORK/venv/bin/python" -m pip install allensdk==2.16.2
"$NEUROLAB_DATA_WORK/venv/bin/python" "$NEUROLAB_DATA_WORK/source/scripts/prepare_data.py"
"$NEUROLAB_DATA_WORK/venv/bin/python" "$NEUROLAB_DATA_WORK/source/experiments/validate_data.py"
```

[prepare_data.py](scripts/prepare_data.py) uses `EcephysProjectCache`, loads session `715093703`, selects the first probe with LFP data, takes approximately the first 60 seconds, transposes to channel-major order, and writes the array and metadata. Check that the selected probe is `810755797` and compare both hashes before treating a re-download as identical evidence. Raw inputs are not needed for ordinary reproduction from the included excerpt. The optional upstream download is not part of the setup verification described below.

## 3. Source guide: report design and methods

| Report component | Implementation and important symbols | Design/method correspondence |
|---|---|---|
| Activity detection and calibration | [detection.py](src/pipeline/detection.py): `calibrate_thresholds`, `detect_events` | Per-channel MAD thresholds; count starts of absolute-amplitude excursions within each batch. |
| Classification and output | [decoding.py](src/pipeline/decoding.py): `decode_events`; [output.py](src/pipeline/output.py): `generate_output` | At least 10% active channels yields `HIGH_ACTIVITY` and `SIMULATED_TRIGGER`; otherwise `LOW_ACTIVITY` / `NO_TRIGGER`. |
| Common benchmark and sequential path | [runtime_controls.py](experiments/runtime_controls.py): `Pipeline.run`, `apply_stage`, `receive_result`; [sequential.py](src/pipeline/sequential.py): `process_batch` | Report timing uses the common harness; `process_batch` supplies an independent functional reference, not a replacement timing endpoint. |
| Multiprocessing and IPC | [runtime_controls.py](experiments/runtime_controls.py): `Pipeline.__init__`, `worker`, `put`, collector thread | `spawn`, three stage workers, four bounded data/result queues, ready/error queues, backpressure and checked cleanup. |
| Replay, timing and metrics | [runtime_controls.py](experiments/runtime_controls.py): `Pipeline.run`, `receive_result`; [runtime_measurement.py](experiments/runtime_measurement.py): `derive_records`, `summarize`, `validate_ids` | Absolute scheduled releases, monotonic nanosecond timestamps, collector response, decomposition, deadlines and finite-work completion rate. |
| Input preparation and extension | [prepare_data.py](scripts/prepare_data.py): `main`; [runtime_data.py](experiments/runtime_data.py): `prepare_data`; [stress_test.py](experiments/stress_test.py): `expand_channels` | Excluded calibration and contiguous batch construction; recorded subsets and seed-42 shifted synthetic channels. |
| Workload and payload controls | [runtime_controls.py](experiments/runtime_controls.py): `operation`; [runtime_study.py](experiments/runtime_study.py): `compute_only` | `neural`, minimal `passthrough`, full-array `payload`, repeated unchanged-input work, and separate direct-stage computation. |
| Full research configuration and collection | [runtime_study.py](experiments/runtime_study.py): `run_study`, `environment` | Pilot/main grids, balanced ordering, worker reuse, warmup, raw records, provenance and source snapshots. |
| Individual experiment execution | [config.py](src/experiments/config.py): `ExperimentConfig`, `validate_config`; [jobs.py](src/experiments/jobs.py): `LocalJobRunner`; [engine.py](src/experiments/engine.py): `execute_in_worker` | Validated settings, isolated child jobs, limits, cancellation, saved measurements and manifests. |
| Validation and comparative studies | [validate_runtime_study.py](experiments/validate_runtime_study.py): `expected_cases`, `validate`; [experiment results](src/experiments/results.py): `load_experiment`; [study results](src/studies/results.py): `compile_result`, `validate_live` | Complete condition coverage, recomputed metrics, matched inputs, outputs, source and environment. |
| Statistics and publication figures | [analyze_runtime_study.py](experiments/analyze_runtime_study.py): `scaling_runs`, `analyze` | Run-level aggregation, sample SD, matched scaling comparisons, paired capacity ratios and nine PNGs. |
| Website and backend integration | [app.py](src/education/app.py), [study_page.py](src/education/study_page.py), [study_charts.py](src/education/study_charts.py), [site_state.py](src/education/site_state.py); [designs.py](src/studies/designs.py): `StudySpec`, `conditions`; [manager.py](src/studies/manager.py): `StudyCoordinator`; [study_service.py](src/education/study_service.py): `StudyService` | Explained setup → explicit run → real progress → validated results → analysis; frozen comparative designs and bounded admission. |

The retained [original multiprocessing module](src/pipeline/multiprocessing_pipeline.py), `src/monitoring/`, and older runners support earlier baseline work. Use the Stage 2 commands below for report reproduction; their collector-visible endpoints must not be replaced by legacy metrics.

## 4. Controlled research configuration

The authoritative original settings are in `results/runtime_study/stage2_main/config.json`, with machine/package details in `environment.json` and per-channel provenance in `data_ch*.json`. These paths require the companion archive.

| Setting | Main profile | Smaller pilot profile |
|---|---|---|
| Channels | 16, 64, 93 recorded; 256, 512, 1024 synthetic-expanded | 93 recorded; 1024 synthetic-expanded |
| Execution repetitions | 5 | 2 |
| Paced / ordinary unpaced / direct-compute batches per run | 256 / 8192 / 4096 | 64 / 1024 / 1024 |
| Artificial work factors | 1, 16, 128, 512 | 1, 16, 128 |
| Artificial scaling channels / batches | 93 / 256 in both modes | 93 / 64 in both modes |
| Batch size / calibration | 6 samples per channel / first `int(fs × 5)` = 6249 samples | Same |
| Replay speeds | 1× and 4× for baseline paced conditions; scaling uses 1×; capacity is unpaced | Same |
| Warmup / multiprocessing queues | 32 excluded batches per condition/architecture / capacity 8 per data queue | Same |
| Random seed / deadline classifications | 42 for synthetic shifts / response strictly greater than 5 or 150 ms | Same |
| Per-run timeout / workers | 120 seconds / three `spawn` workers plus parent | Same |
| Expected pipeline runs / batch records | 500 / 1,635,840 | 80 / 32,000 |
| Expected direct-compute runs / records | 30 / 122,880 | 4 / 4096 |
| Equal-output architecture pairs / timer pairs | 250 / 300,000 | 40 / 40,000 |

The main study includes minimal and neural paced conditions at both speeds; minimal, neural and payload unpaced conditions; matched 93-channel scaling; and full-versus-boundary-only instrumentation controls. Historical `runs.csv` uses `speed=0` for unpaced runs; the newer individual-job CLI uses `--mode unpaced` with neutral `--replay-speed 1`.

Inputs, calibration, expansion and batching are prepared before timed processing. In the main study the prepared post-calibration segment has 8192 × 6 samples, and shorter conditions use its prefixes. Synthetic expansion depends on segment length: the same seed alone does not make pilot, website and main-study synthetic batches identical. Workers persist within a channel/repetition, conditions rotate deterministically, architecture order reverses on even repetitions, and each condition is warmed and drained separately.

**Original environment:** Apple M5; 10 logical and 10 physical cores; 16 GiB RAM; macOS 26.6.2 build 25G83; CPython 3.10.22; NumPy 1.23.5; pandas 1.5.3; Matplotlib 3.10.9; pytest 9.2.0. These values come from the saved environment's direct hardware observation; restricted `sysctl` queries are recorded as failed queries. The collector requests one native thread through `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and `NUMEXPR_NUM_THREADS` before numerical imports. Startup and warmup are recorded separately and excluded from batch-response distributions.

### Recorded time and storage

| Preserved study | Recorded collection interval | Current saved directory size |
|---|---:|---:|
| `stage2_pilot_checked` | 16.05 seconds | About 17.1 MB (16.3 MiB) |
| `stage2_main` | 417.34 seconds (6 min 57 s) | About 799.4 MB (762.4 MiB) |

Intervals are **measured from `environment.json:recorded_utc` to `config.json:finished_utc`**, excluding earlier inventory capture and later validation/analysis. Sizes include saved source, measurements and generated analysis. These are observations from the original host, not runtime promises. As a planning estimate, allow at least 1 GB free disk for a new main-study directory, or 2 GB when also keeping a separate original-evidence recheck copy, plus the checkout/environment. Peak RAM and minimum hardware were not profiled; the original 16 GiB machine is the reference. Timing and resource use on other machines may differ substantially.

## 5. Reproduce measurements, validation and figures

Activate the quick-start environment first. For numerical figures, use local execution rather than a resource-limited hosted session. The commands below create new evidence and do not reuse `stage2_main` or `stage2_pilot_checked` IDs. Never pass a historical hardware-observation JSON as if it described a new machine; `--hardware-json` is optional and should contain only a fresh observation.

### A. Run a new main study, or choose the pilot

**Complete report configuration:**

```sh
NEUROLAB_STUDY="reproduction_main_$(date -u +%Y%m%dT%H%M%SZ)"
python experiments/runtime_study.py --profile main --study-id "$NEUROLAB_STUDY"
```

**Smaller smoke/pilot study instead:**

```sh
NEUROLAB_STUDY="reproduction_pilot_$(date -u +%Y%m%dT%H%M%SZ)"
python experiments/runtime_study.py --profile pilot --study-id "$NEUROLAB_STUDY"
```

Run the next two commands after either profile, in the same shell:

```sh
python experiments/validate_runtime_study.py --run-dir "results/runtime_study/$NEUROLAB_STUDY"
python experiments/analyze_runtime_study.py --run-dir "results/runtime_study/$NEUROLAB_STUDY"
```

The collector refuses an existing study directory, snapshots current source and records the environment. Validation must finish with `"status": "passed"` and the profile's expected counts before analysis. A failed/incomplete directory retains status and failure details; do not relabel it as completed evidence. The initially rejected historical `stage2_pilot` is excluded; the validated reference pilot is `stage2_pilot_checked`.

Analysis writes `across_repetitions.csv`, `compute_across_repetitions.csv`, `crossover_pairs.csv`, `analysis.json`, `analysis_source.py`, and nine PNGs under `figures/`. Each run's raw CSV, output JSON and summary JSON remain available. These fresh results support the same controlled comparisons, but their numeric values need not equal the report's measurements.

### B. Validate original saved measurements and regenerate their figures safely

First obtain the complete companion `results/runtime_study/stage2_main/` archive and place it at that path. Summary CSVs alone are insufficient: the validator also needs per-run traces/outputs, channel provenance, configuration and source snapshots. No download command is supplied because an archive URL has not been published.

**Both validation and analysis write files.** Work on a copy to preserve original receipts, summary tables, figures and archived analysis code:

```sh
NEUROLAB_RECHECK="$(mktemp -d)"
cp -R results/runtime_study/stage2_main "$NEUROLAB_RECHECK/stage2_main"
python experiments/validate_runtime_study.py --run-dir "$NEUROLAB_RECHECK/stage2_main"
python experiments/analyze_runtime_study.py --run-dir "$NEUROLAB_RECHECK/stage2_main"
```

Expect 500 pipeline runs, 1,635,840 pipeline records, 30 computation-only runs, 250 output pairs and nine figures. Regenerated products are under `$NEUROLAB_RECHECK/stage2_main/`; the source archive is untouched. The current plotting script matches the preserved `analysis_source.py` byte-for-byte at this README update. Identical plot recipes and input tables reproduce the plotted statistics; image bytes can vary with fonts/library versions.

Original-archive sanity checks: ordinary 93-channel/1× mean response is **0.967814 ms sequential / 1.469370 ms multiprocessing**. Mean paired MP/sequential capacity ratios are **0.883888 at factor 16** and **1.202348 at factor 128**, bracketing the observed capacity crossover. These checks apply to reanalysis of the saved measurements; new timing runs are not required to match them.

### C. Run an individual new experiment

For a quick backend check without collecting the full grid:

```sh
python scripts/run_experiment.py run --architecture multiprocessing --channels 93 \
  --batch-samples 6 --batches 64 --mode paced --replay-speed 1 \
  --repetitions 1 --queue-capacity 8
python scripts/run_experiment.py list
```

This saves a new `results/neurolab/exp_<uuid>/` with `metrics.csv`, `outputs.json`, `summary.json`, `validation.json`, dataset/environment/source records and `manifest.json`. It is one condition, not a complete comparative study. The CLI also accepts `--data-dir` and `--store` for explicit input/output directories. Website comparisons save child jobs there and study plans/state/results in `results/neurolab_studies/study_<uuid>/`.

### D. Automated tests

The following works from a fresh clone without historical archives:

```sh
python -m pytest tests -q -m "not local_assets"
```

To additionally test the real recording, navigation and live execution through every website experiment:

```sh
python -m pytest tests/test_final_website.py -q \
  -k 'homepage_data_first or actual_recorded_study_from_each_page_and_restore or guided_live_investigations_and_selection'
```

The full suite also requires complete original `results/runtime_study/stage2_main/` and `results/stress_tests/20261108_213032_895943/` directories, including the corrected legacy baseline needed by historical-adapter tests:

```sh
python -m pytest tests -q
```

The `local_assets` marker applies to entire website/historical test modules. Synthetic fixtures are used only for software tests, not for reported neural measurements. Fresh-clone core tests and a newly collected pilot/validation/analysis were checked for this README update; original main-study validation and figure regeneration were checked on a temporary copy. The full main collection was not rerun merely to edit documentation.

## 6. Report-to-artifact map

The paths below refer to the **original** `results/runtime_study/stage2_main/` companion archive. For a reproduction, substitute the newly generated study directory. Use the shared analysis command in Section 5 rather than separate plotting commands for each row.

| Report item | Implementation or command | Expected output |
|---|---|---|
| Experiment 1: Arrival Rate and Deadlines | `neural`, paced, 93 channels, factor 1, speeds 1/4; report's sequential comparison, with MP also retained | [runs.csv](results/runtime_study/stage2_main/runs.csv), per-run response/deadline fields, [across_repetitions.csv](results/runtime_study/stage2_main/across_repetitions.csv), [05_deadlines.png](results/runtime_study/stage2_main/figures/05_deadlines.png) |
| Experiment 2: Number of Brain Channels | Neural paced 1×, factor 1, all six channel counts; recorded/synthetic labels retained | `runs.csv`, `data_ch16.json` through `data_ch1024.json`, `across_repetitions.csv`, [01_latency_channels.png](results/runtime_study/stage2_main/figures/01_latency_channels.png) |
| Experiment 3: Sequential vs. Multiprocessing | Matched neural architectures, paced 256-batch response and separate unpaced 8192-batch capacity | `runs.csv`, [output_equivalence.json](results/runtime_study/stage2_main/output_equivalence.json), `across_repetitions.csv`, figures `01`, `08`, `09` |
| Experiment 4: Computation and Data Transfer | `operation` controls: minimal vs. neural, full-array payload, artificial factors 1/16/128/512; separate `compute_only` | [compute_runs.csv](results/runtime_study/stage2_main/compute_runs.csv), [compute_across_repetitions.csv](results/runtime_study/stage2_main/compute_across_repetitions.csv), `runs.csv`, figures [03_passthrough_vs_neural.png](results/runtime_study/stage2_main/figures/03_passthrough_vs_neural.png), [04_payload_sensitivity.png](results/runtime_study/stage2_main/figures/04_payload_sensitivity.png), `06` |
| Figure 1: Workload crossover | `scaling_runs`: 93-channel neural work, 256 matched batches; unpaced capacity and paced 1× response | [06_workload_crossover.png](results/runtime_study/stage2_main/figures/06_workload_crossover.png), [crossover_pairs.csv](results/runtime_study/stage2_main/crossover_pairs.csv), [analysis.json](results/runtime_study/stage2_main/analysis.json) |
| Figure 2: Latency decomposition | Original neural work, 93 channels, paced 1×, factor 1; means of scheduling, stage and compound coordination intervals | [08_latency_decomposition.png](results/runtime_study/stage2_main/figures/08_latency_decomposition.png), `across_repetitions.csv`, `analysis.json:primary_93ch_1x` |
| Appendix Figure A1: Unpaced processing capacity | Neural unpaced, factor 1, 8192 batches, detailed timestamps, all channel counts | [09_unpaced_capacity.png](results/runtime_study/stage2_main/figures/09_unpaced_capacity.png), `runs.csv`, `across_repetitions.csv` |
| Appendix Figure A2: Computation-only duration versus paced response | Direct original stage calls vs. ordinary neural paced 1× response at each channel count | [02_computation_vs_response.png](results/runtime_study/stage2_main/figures/02_computation_vs_response.png), `compute_runs.csv`, `compute_across_repetitions.csv`, `across_repetitions.csv` |
| Interactive website | `python -m streamlit run src/education/app.py --server.port 8502`; or the public website | Recording waveform, four live experiment flows, validated charts, study JSON download and local job/study artifacts |

For exact raw evidence, take `experiment_id` from `runs.csv`. Each ID joins `<id>.csv`, `<id>_summary.json` and `<id>_outputs.json`. For example, `neural_paced_ch93_s1_w1_n256_full_rep1_sequential` identifies a primary latency run; `neural_unpaced_ch93_s0_w128_n256_full_rep1_multiprocessing` identifies a scaling-capacity run. Computation runs use `compute_ch93_rep1.csv` and `compute_ch93_rep1_outputs.json`, with their summaries in `compute_runs.csv`. Additional diagnostics are in `startup.json` and `timer_pairs.csv`; figure `07_run_variability.png` displays repeated-run variation.

Figure labels above follow the final-submission mapping requested for this guide. The older local Section 6 draft instead numbers `01_latency_channels.png`, `06_workload_crossover.png`, and `08_latency_decomposition.png` as Figures 1–3. Match the final report's captions to these stable filenames before submission.

## 7. Validation, statistics and interpretation

- **Equivalent work and outputs:** the research collector checks neural results against direct calls to the original functions and compares matched sequential/MP outputs. Saved validation reconstructs those outputs, checks payload metadata/minimal-output semantics, and verifies input/threshold hashes. Source snapshots preserve the collection code; manifests check their bytes.
- **IDs and completeness:** batches must have exactly the IDs `0..N-1`, with no missing/duplicate IDs. The validator reconstructs the entire expected condition/repetition grid, not just the most recent result. It also checks direct-compute, startup, timer and architecture-pair coverage. Website results require complete validated child-job readback.
- **Timing:** `perf_counter_ns()` measures scheduled release through first receipt by the parent collector, including MP result delivery. Per-batch timestamps must be finite and ordered. Response must equal scheduling delay + measured stage durations + compound coordination. Startup/warmup must precede measured start; derived summaries, completion rates and strict deadline flags are recomputed from raw records. A boundary-only sensitivity run has no stage decomposition.
- **Statistics:** summaries aggregate independent execution repetitions. P99 values are **means of run-level P99s**, not pooled percentiles. Error bars, where used, show between-run sample standard deviation, not confidence intervals. Scaling ratios pair MP/sequential capacities within the same factor/repetition; only matched batch counts and 1× paced baselines enter the crossover comparison.
- **Scope and variability:** replay timings depend on hardware, OS scheduling/sleep behavior, Python and numerical libraries, process startup, CPU load and thermal/cache state. Identical inputs/configurations do not imply identical performance. Repetitions reuse the same recording, and synthetic channels are correlated shifted copies, not new biological measurements. Artificial repetition increases work without improving decoding. Compound coordination does not isolate Python, the GIL, serialization, or a single causal overhead. These are finite software measurements, excluding acquisition and physical actuation; they establish neither clinical validity nor hard real-time guarantees.

## 8. Companion documentation and remaining submission prerequisites

These existing documents are **local companion files, currently excluded from Git**. Their relative links work only when the full submission includes `docs/`; they do not currently resolve in a GitHub-only checkout. Read the README and code for current installation/deployment behavior, since some documents describe earlier maintenance states.

| Document | Purpose |
|---|---|
| [Timing methodology](docs/TIMING_METHODOLOGY.md) | Endpoint definitions, exclusions, replay, controls and uncertainty |
| [Runtime study](docs/PYTHON_RUNTIME_STUDY.md) | Original environment, protocol, findings and nine figures |
| [Backend guide](docs/BACKEND.md) | Job/study lifecycle, storage, evidence APIs and validation |
| [Research summary](docs/RESEARCH_SUMMARY.md) | Study accounting, original verification and known exclusions |
| [Website guide](docs/NEUROLAB_FINAL_WEBSITE_REDESIGN.md) | Four experiment flows, controls, charts and screenshots |
| [System design evidence](docs/COMP690_SYSTEM_DESIGN_HANDOFF.md) | Detailed implementation-to-design/methodology mapping |
| [Results evidence](docs/COMP690_RESULTS_ANALYSIS_HANDOFF.md) | Raw-data filters, numerical audit and figure recipes |

Before submission, provide reviewer access to the private repository; distribute the original main-study evidence and these companion docs through an accessible archive or include them in the submission; include the corrected midterm archive if the full historical test suite is required; and reconcile report figure numbering with the table above. The original archived measurements/configurations must remain unchanged. The dependency file pins direct packages only; a complete historical transitive lock is not included.

Bundled Figtree fonts retain their [SIL Open Font License](src/education/static/fonts/OFL.txt).
