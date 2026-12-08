import json
import pytest

from src.experiments import ExperimentConfig,ExperimentError,validate_config
from src.experiments.data import prepare_input


def test_serialization_and_derived_settings(engine_data):
    c=ExperimentConfig(channels=64,duration_seconds=.2,batch_ms=5,replay_speed=4)
    assert ExperimentConfig.from_dict(json.loads(json.dumps(c.to_dict())))==c
    v=validate_config(c,data_dir=engine_data)
    assert v.effective["batch_samples"]==6
    assert v.effective["batches"]==41
    assert v.effective["release_interval_ms"]==pytest.approx(1.2)
    assert v.effective["queue_capacity"]==0
    assert v.dataset["metadata"]["dataset"]=="explicit test fixture"


@pytest.mark.parametrize("settings",[
    {"schema":"unknown"},{"architecture":"threads"},{"workload":"compute_only"},
    {"dataset_source":"random"},{"channels":0},{"channels":1025},{"channels":64.0},
    {"channels":True},{"channels":256},{"synthetic_channels":True},
    {"batches":0},{"batches":float("inf")},{"repetitions":6},{"repetitions":True},
    {"seed":-1},{"replay_speed":2},{"replay_speed":float("nan")},{"deadline_ms":10},
    {"deadline_ms":True},{"mode":"unpaced","replay_speed":4},
    {"queue_capacity":8},{"architecture":"multiprocessing","queue_capacity":0},
    {"architecture":"multiprocessing","queue_capacity":33},
    {"workload":"payload","work_factor":2},{"work_factor":0},{"work_factor":513},
    {"batch_samples":6,"batch_ms":5},{"batch_samples":0},{"batch_samples":129},
    {"batch_ms":float("nan")},{"batch_ms":1e308},{"duration_seconds":1e308},
    {"duration_seconds":-1},{"duration_seconds":.0001},{"batches":10,"duration_seconds":1},
    {"wall_timeout_seconds":0},{"wall_timeout_seconds":float("inf")},
    {"repetitions":5,"batches":4096},
])
def test_invalid_settings_rejected(settings,engine_data):
    with pytest.raises(ExperimentError) as error:
        validate_config(ExperimentConfig(**settings),data_dir=engine_data)
    assert error.value.code=="invalid_config"


def test_unknown_option_and_missing_dataset(tmp_path):
    with pytest.raises(ExperimentError,match="Unknown configuration field"):
        ExperimentConfig.from_dict({"gpu":True})
    with pytest.raises(ExperimentError) as error:
        validate_config(ExperimentConfig(),data_dir=tmp_path)
    assert error.value.code=="missing_dataset"


def test_available_length_and_work_limits(engine_data):
    with pytest.raises(ExperimentError,match="recorded samples"):
        validate_config(ExperimentConfig(batches=4096),data_dir=engine_data)
    with pytest.raises(ExperimentError,match="stage-evaluation"):
        validate_config(ExperimentConfig(batches=900,repetitions=2,work_factor=512),data_dir=engine_data)


def test_seeding_synthetic_labels_and_supported_batching(engine_data):
    inputs=[]
    for seed in (42,42,43):
        v=validate_config(ExperimentConfig(channels=256,synthetic_channels=True,batches=24,
                          batch_samples=8,seed=seed,architecture="multiprocessing",queue_capacity=2),data_dir=engine_data)
        batches,thresholds,p=prepare_input(v,engine_data)
        assert batches[0].shape==(256,8)
        assert p["synthetic_channels"] and p["channel_type"]=="synthetic_extended"
        assert p["batch_payload_bytes"]==256*8*4
        assert v.effective["queue_capacity"]==2
        inputs.append(p["input_sha256"])
    assert inputs[0]==inputs[1] and inputs[0]!=inputs[2]


@pytest.mark.parametrize("settings,message",[
    ({"channels":1024,"synthetic_channels":True,"batches":500,"batch_samples":128},"512 MiB"),
    ({"batches":4096,"batch_samples":1,"repetitions":5},"Total batch-record"),
])
def test_memory_and_total_record_limits_before_launch(settings,message,engine_data,tmp_path):
    import numpy as np
    from pathlib import Path
    meta=json.loads((engine_data/"metadata.json").read_text())
    meta["num_samples"]=75000
    (tmp_path/"metadata.json").write_text(json.dumps(meta))
    data=np.lib.format.open_memmap(tmp_path/"neural_data.npy",mode="w+",dtype=np.float32,shape=(93,75000))
    data.flush()
    del data
    with pytest.raises(ExperimentError,match=message):
        validate_config(ExperimentConfig(**settings),data_dir=tmp_path)
