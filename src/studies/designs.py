"""Frozen comparative designs over the unchanged numerical algorithms."""
from dataclasses import asdict, dataclass, replace

from src.experiments import ExperimentConfig, ExperimentError, validate_config
from src.experiments.storage import DEFAULT_DATA

KINDS = ("arrival", "channels", "architecture", "overhead")
RECORDED = (16, 64, 93)
EXTENDED = (256, 512, 1024)


@dataclass(frozen=True)
class StudySpec:
    kind: str
    investigation: str | None = None  # overhead: minimal, payload or compute
    repetitions: int = 5
    batches: int = 256
    extended: bool = False
    include_unpaced: bool | None = None
    schema: str = "neurolab-study-spec-v1"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        try:
            return cls(**value)
        except (TypeError, ValueError) as exc:
            raise ExperimentError("invalid_study", "Unknown or malformed study specification") from exc


def conditions(spec):
    """Deterministic condition generation; no file I/O or execution."""
    if isinstance(spec, dict):
        spec = StudySpec.from_dict(spec)
    if not isinstance(spec, StudySpec) or spec.schema != "neurolab-study-spec-v1" or spec.kind not in KINDS:
        raise ExperimentError("invalid_study", "Unsupported study kind or schema")
    if type(spec.repetitions) is not int or not 1 <= spec.repetitions <= 5:
        raise ExperimentError("invalid_study", "Choose one to five matched repetitions")
    if type(spec.batches) is not int or not 1 <= spec.batches <= 4096:
        raise ExperimentError("invalid_study", "Choose one to 4096 identical batches")
    if type(spec.extended) is not bool or (spec.include_unpaced is not None and type(spec.include_unpaced) is not bool):
        raise ExperimentError("invalid_study", "Extension and capacity selections must be booleans")
    if spec.kind != "overhead" and spec.investigation is not None:
        raise ExperimentError("invalid_study", "Only overhead has a sub-investigation")
    if spec.extended and not (spec.kind == "channels" or (spec.kind == "overhead" and spec.investigation == "payload")):
        raise ExperimentError("invalid_study", "Synthetic extension is only a channel/payload sweep control")
    if spec.kind == "overhead" and spec.investigation not in ("minimal", "payload", "compute"):
        raise ExperimentError("invalid_study", "Choose minimal, payload or compute investigation")
    if spec.include_unpaced is not None and (spec.kind == "arrival" or
            (spec.kind == "overhead" and spec.investigation in ("payload", "compute"))):
        raise ExperimentError("invalid_study", "This design already fixes its measurement modes")
    base = ExperimentConfig(channels=93, batch_samples=6, batches=spec.batches,
                            repetitions=1, replay_speed=1, deadline_ms=5, wall_timeout_seconds=30)
    result = []
    def add(**values):
        config = replace(base, **values)
        result.append(replace(config, synthetic_channels=config.channels > 93,
            queue_capacity=8 if config.architecture == "multiprocessing" else None))
    capacity = spec.include_unpaced if spec.include_unpaced is not None else spec.kind == "architecture"
    modes = ("paced", "unpaced") if capacity else ("paced",)
    if spec.kind == "arrival":
        for speed in (1, 4): add(replay_speed=speed)
    elif spec.kind == "channels":
        for mode in modes:
            for channels in RECORDED + (EXTENDED if spec.extended else ()):
                add(channels=channels, mode=mode)
    elif spec.kind == "architecture":
        for mode in modes:
            for architecture in ("sequential", "multiprocessing"):
                add(architecture=architecture, mode=mode)
    elif spec.investigation == "minimal":
        for mode in modes:
            for workload in ("passthrough", "neural"):
                for architecture in ("sequential", "multiprocessing"):
                    add(architecture=architecture, workload=workload, mode=mode)
    elif spec.investigation == "payload":
        for channels in RECORDED + (EXTENDED if spec.extended else ()):
            add(architecture="multiprocessing", workload="payload", mode="unpaced", channels=channels)
    else:
        for factor in (1, 16, 128, 512):
            for mode in ("paced", "unpaced"):
                for architecture in ("sequential", "multiprocessing"):
                    add(architecture=architecture, mode=mode, work_factor=factor)
    return spec, result


def cells(spec):
    """One existing job per condition/repetition; reverse order on even repeats."""
    spec, configs = conditions(spec)
    output = []
    indexed = list(enumerate(configs))
    for repeat in range(1, spec.repetitions + 1):
        for index, config in indexed if repeat % 2 else reversed(indexed):
            output.append({"cell_id":f"condition_{index:02d}_repeat_{repeat}",
                           "condition":index, "repeat":repeat, "config":config.to_dict()})
    return spec, output


def plan_study(spec, *, data_dir=DEFAULT_DATA):
    spec, output = cells(spec)
    cache = {}
    for cell in output:
        key = cell["condition"]
        if key not in cache:
            cache[key] = validate_config(cell["config"], data_dir=data_dir)
        validated = cache[key]
        cell["effective"] = validated.effective
    dataset = next(iter(cache.values())).dataset
    if any(v.dataset != dataset for v in cache.values()):
        raise ExperimentError("dataset_changed", "Dataset changed while planning the comparison")
    return {"schema":"neurolab-study-plan-v1", "spec":spec.to_dict(), "source":"live_engine",
            "cells":output, "dataset":dataset,
            "expected_conditions":len(cache), "expected_jobs":len(output),
            "repetition_unit":"independent engine job, with fresh startup and excluded warmup",
            "order":"condition order reverses on even study repetitions"}
