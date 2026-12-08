"""Stable allowlisted evidence references, never caller-supplied filesystem paths."""
import math
import re

from .errors import ExperimentError
from .storage import DEFAULT_STORE,ROOT

METRICS={
    "mean_response_ms":("ms","Mean scheduled-release to parent collector response"),
    "p50_response_ms":("ms","Median scheduled-release to parent collector response"),
    "p95_response_ms":("ms","95th percentile scheduled-release to collector response"),
    "p99_response_ms":("ms","99th percentile scheduled-release to collector response"),
    "max_response_ms":("ms","Maximum scheduled-release to collector response"),
    "completion_batches_sec":("batches/s","Whole finite workload completed through the collector per measured second"),
    "mean_compute_ms":("ms","Mean sum of measured stage intervals; includes dispatch/runtime/instrumentation"),
    "p99_compute_ms":("ms","P99 of independently measured stage-duration sums"),
    "mean_scheduling_delay_ms":("ms","Mean producer arrival minus scheduled release; not pure OS cost"),
    "mean_coordination_ms":("ms","Mean compound handoff/transfer/scheduling intervals, including result delivery"),
    "mean_result_delivery_ms":("ms","Mean output-complete to parent collector interval"),
    "mean_output_complete_latency_ms":("ms","Diagnostic output-complete endpoint, excluding result delivery"),
    "miss_rate_5ms_pct":("percent","Percentage of the same response trace strictly above 5 ms"),
    "miss_rate_150ms_pct":("percent","Percentage of the same response trace strictly above 150 ms"),
    "mean_latency_ms":("ms","Legacy architecture-specific software latency; not collector-visible response"),
    "p99_latency_ms":("ms","Legacy architecture-specific software latency P99"),
    "miss_rate_5ms":("percent","Legacy software-latency trace strictly above 5 ms"),
    "miss_rate_150ms":("percent","Legacy software-latency trace strictly above 150 ms"),
    "throughput_batches_sec":("batches/s","Legacy paced completion rate through its original finish endpoint"),
    "startup_ms":("ms","Session construction/readiness duration, separate from steady state"),
    "median_pair_ns":("ns","Median observed back-to-back monotonic clock-pair interval"),
    "p99_pair_ns":("ns","P99 observed back-to-back monotonic clock-pair interval"),
}
for _stage in ("detection","decoding","output","input_coordination","decode_coordination","output_coordination"):
    METRICS["mean_"+_stage+"_ms"]=("ms",f"Mean {_stage.replace('_',' ')} interval under the stated timing contract")


def evidence_id(source,run_id,metric):
    return f"ev1:{source}:{run_id}:{metric}"


def get_evidence(reference,*,store=DEFAULT_STORE,root=ROOT):
    if not isinstance(reference,str) or not re.fullmatch(r"ev1:[a-z0-9-]+:[A-Za-z0-9_]+:[A-Za-z0-9_]+",reference):
        raise ExperimentError("invalid_evidence_id","Expected ev1:<registered-source>:<run-id>:<metric>")
    _,source,run_id,metric=reference.split(":")
    if metric not in METRICS:
        raise ExperimentError("unknown_metric","Metric is not in the evidence registry")
    if source=="new":
        from .results import load_experiment
        record=load_experiment(run_id,store=store).as_record()
    else:
        from .historical import load_historical
        sections={"stage2":"pipeline","stage2-compute":"compute","stage2-startup":"startup","stage2-timer":"timer"}
        if source=="midterm":
            record=load_historical("midterm_corrected",run_id,root=root)
        elif source in sections:
            record=load_historical("stage2_main",run_id,section=sections[source],root=root)
        else:
            raise ExperimentError("unknown_evidence_source","Evidence source is not registered")
    if metric not in record.metrics or not math.isfinite(record.metrics[metric]):
        raise ExperimentError("unavailable_metric","This measurement was not recorded for that run/contract")
    units,definition=METRICS[metric]
    return {"evidence_id":reference,"study_id":record.study_id,"run_id":record.run_id,
            "source_artifact":record.artifacts.get("summary",record.artifacts.get("metrics")),
            "raw_artifact":record.artifacts.get("metrics"),"architecture":record.architecture,
            "workload":record.workload,"channels":record.channels,"replay_speed":record.replay_speed,
            "mode":record.mode,"metric":metric,"value":record.metrics[metric],"units":units,
            "definition":definition,"timing_version":record.timing_version,
            "validation_status":record.validation_status,"aggregation":record.aggregation,
            "provenance":record.provenance}
