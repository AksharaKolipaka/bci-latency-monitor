"""Strict, versioned settings; only options implemented by the local backend."""
from dataclasses import asdict, dataclass
import math
from pathlib import Path

from .errors import ExperimentError
from .storage import DEFAULT_DATA, digest, read_json

CONFIG_SCHEMA = "neurolab-config-v1"
LIMITS = {"channels": 1024, "batch_samples": 128, "batches": 4096, "repetitions": 5,
          "total_records": 20000, "work_factor": 512, "stage_evaluations": 2_000_000,
          "queue_capacity": 32, "wall_timeout_seconds": 120, "estimated_bytes": 512*1024**2}


@dataclass(frozen=True)
class ExperimentConfig:
    schema: str = CONFIG_SCHEMA
    architecture: str = "sequential"
    workload: str = "neural"
    mode: str = "paced"
    channels: int = 64
    synthetic_channels: bool = False
    batch_samples: int | None = None
    batch_ms: float | None = None
    replay_speed: float = 1.0
    deadline_ms: float = 5.0
    batches: int | None = None
    duration_seconds: float | None = None
    repetitions: int = 1
    seed: int = 42
    dataset_source: str = "allen_local"
    queue_capacity: int | None = None
    work_factor: int = 1
    wall_timeout_seconds: float = 30.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ExperimentError("invalid_config", "Configuration must be an object")
        try:
            return cls(**value)
        except TypeError as exc:
            raise ExperimentError("invalid_config", "Unknown configuration field", {"reason": str(exc)}) from exc


@dataclass(frozen=True)
class ValidatedConfig:
    config: ExperimentConfig
    effective: dict
    dataset: dict

    def to_dict(self):
        return {"requested": self.config.to_dict(), "effective": self.effective, "dataset": self.dataset}


def _fail(field, message):
    raise ExperimentError("invalid_config", message, {"field": field})


def _integer(field, value, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        _fail(field, f"{field} must be an integer in [{lower}, {upper}]")


def _number(field, value, lower=0, upper=float("inf")):
    if type(value) not in (int, float) or not math.isfinite(value) or not lower < value <= upper:
        _fail(field, f"{field} must be finite and in ({lower}, {upper}]")


def validate_config(config, *, data_dir=DEFAULT_DATA):
    if isinstance(config, dict):
        config = ExperimentConfig.from_dict(config)
    if not isinstance(config, ExperimentConfig):
        _fail("config", "Expected ExperimentConfig or a configuration object")
    c = config
    if c.schema != CONFIG_SCHEMA:
        _fail("schema", "Unsupported configuration schema")
    for field, allowed in (("architecture", ("sequential", "multiprocessing")),
                           ("workload", ("neural", "passthrough", "payload")),
                           ("mode", ("paced", "unpaced")), ("dataset_source", ("allen_local",))):
        if getattr(c, field) not in allowed:
            _fail(field, f"Unsupported {field}; choose {allowed}")
    _integer("channels", c.channels, 1, LIMITS["channels"])
    _integer("repetitions", c.repetitions, 1, LIMITS["repetitions"])
    _integer("seed", c.seed, 0, 2**32-1)
    _integer("work_factor", c.work_factor, 1, LIMITS["work_factor"])
    _number("wall_timeout_seconds", c.wall_timeout_seconds, upper=LIMITS["wall_timeout_seconds"])
    if type(c.synthetic_channels) is not bool or c.synthetic_channels != (c.channels > 93):
        _fail("synthetic_channels", "Explicitly enable synthetic channels above 93; recorded subsets must use false")
    if type(c.replay_speed) not in (int, float) or c.replay_speed not in (1, 4):
        _fail("replay_speed", "Only 1x and 4x replay are supported")
    if type(c.deadline_ms) not in (int, float) or c.deadline_ms not in (5, 150):
        _fail("deadline_ms", "Only 5 and 150 ms classification thresholds are supported")
    if c.mode == "unpaced" and c.replay_speed != 1:
        _fail("replay_speed", "Unpaced execution has no replay speed; use the neutral value 1")
    if c.workload != "neural" and c.work_factor != 1:
        _fail("work_factor", "Repeated computation is supported only for the neural workload")
    if c.architecture == "sequential" and c.queue_capacity is not None:
        _fail("queue_capacity", "Sequential execution has no process queues")
    queue_size = c.queue_capacity if c.queue_capacity is not None else (8 if c.architecture == "multiprocessing" else 0)
    if c.architecture == "multiprocessing":
        _integer("queue_capacity", queue_size, 1, LIMITS["queue_capacity"])
    if c.batch_samples is not None and c.batch_ms is not None:
        _fail("batch_samples", "Choose batch_samples or batch_ms, not both")
    if c.batches is not None and c.duration_seconds is not None:
        _fail("batches", "Choose batches or original-data duration_seconds, not both")
    if c.batch_samples is not None:
        _integer("batch_samples", c.batch_samples, 1, LIMITS["batch_samples"])
    if c.batch_ms is not None:
        _number("batch_ms", c.batch_ms)
    if c.batches is not None:
        _integer("batches", c.batches, 1, LIMITS["batches"])
    if c.duration_seconds is not None:
        _number("duration_seconds", c.duration_seconds)
    directory = Path(data_dir)
    if not (directory / "neural_data.npy").is_file() or not (directory / "metadata.json").is_file():
        raise ExperimentError("missing_dataset", "Expected neural_data.npy and metadata.json in the configured data directory")
    import numpy as np
    try:
        meta = read_json(directory / "metadata.json")
        data = np.load(directory / "neural_data.npy", mmap_mode="r", allow_pickle=False)
        fs = float(meta["sampling_rate_hz"])
        if (not math.isfinite(fs) or not 1200 < fs < 1300 or data.dtype != np.float32 or
                data.ndim != 2 or data.shape != (93, meta["num_samples"]) or
                meta["num_channels"] != 93 or len(meta["channel_ids"]) != 93 or
                len(set(meta["channel_ids"])) != 93 or meta["synthetic_channels"] is not False or
                meta["session_id"] != 715093703 or meta["probe_id"] != 810755797 or
                meta["signal_type"] != "LFP" or meta["units"] != "volts"):
            raise ValueError("Allen array/metadata provenance mismatch")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ExperimentError("invalid_dataset", "Invalid recorded Allen dataset", {"reason": str(exc)}) from exc
    if c.batch_ms is not None and c.batch_ms > 1000*LIMITS["batch_samples"]/fs:
        _fail("batch_ms", "Requested batch window exceeds supported sample limit")
    if c.duration_seconds is not None and c.duration_seconds > (data.shape[1]-int(fs*5))/fs:
        _fail("duration_seconds", "Requested duration exceeds post-calibration recording")
    sample_count = c.batch_samples or max(1, round(fs*(c.batch_ms if c.batch_ms is not None else 5)/1000))
    _integer("derived batch_samples", sample_count, 1, LIMITS["batch_samples"])
    count = c.batches if c.batches is not None else (int(c.duration_seconds*fs)//sample_count if c.duration_seconds is not None else 200)
    _integer("derived batches", count, 1, LIMITS["batches"])
    calibration = int(fs*5)
    needed = count*sample_count
    if calibration < 1 or calibration+needed > data.shape[1]:
        _fail("duration_seconds", "Requested complete batches exceed post-calibration recorded samples")
    if c.synthetic_channels and needed < 2:
        _fail("batches", "Synthetic time shifts require at least two source samples")
    if count*c.repetitions > LIMITS["total_records"]:
        _fail("repetitions", "Total batch-record limit exceeded")
    evaluations=(count+32)*c.repetitions*c.work_factor*3+count*3
    if evaluations > LIMITS["stage_evaluations"]:
        _fail("work_factor", "Total stage-evaluation limit exceeded")
    estimated = int(data.nbytes + 3*c.channels*needed*4 + 4*queue_size*c.channels*sample_count*4 + count*c.repetitions*2048)
    if estimated > LIMITS["estimated_bytes"]:
        _fail("channels", "Conservative job memory estimate exceeds 512 MiB")
    effective = {"channels": c.channels, "channel_type": "synthetic_extended" if c.synthetic_channels else "real",
                 "batch_samples": sample_count, "batches": count, "calibration_samples": calibration,
                 "original_data_seconds": needed/fs, "original_window_ms": 1000*sample_count/fs,
                 "release_interval_ms": 1000*sample_count/(fs*c.replay_speed) if c.mode == "paced" else None,
                 "sampling_rate_hz": fs, "queue_capacity": queue_size, "worker_processes": 3 if queue_size else 0,
                 "warmup_batches": 32, "estimated_bytes": estimated,
                 "estimated_stage_evaluations": evaluations,
                 "seed_application": "synthetic circular shifts" if c.synthetic_channels else "no random operations in recorded subsets",
                 "throughput_kind": "paced_completion_rate" if c.mode == "paced" else "unpaced_finite_workload_throughput",
                 "rounding_policy": "complete batches; max(1, round(fs * batch_ms / 1000)) when using milliseconds"}
    provenance = {"source": c.dataset_source, "metadata": meta,
                  "data_sha256": digest(directory/"neural_data.npy"),
                  "metadata_sha256": digest(directory/"metadata.json")}
    return ValidatedConfig(c, effective, provenance)
