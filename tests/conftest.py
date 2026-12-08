import json
import numpy as np
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "local_assets: requires the recording and/or original historical evidence"
    )


@pytest.fixture(scope="session")
def engine_data(tmp_path_factory):
    """Allen-shaped test fixture; never used for reported real-data demonstrations."""
    directory=tmp_path_factory.mktemp("engine-input")
    values=np.random.default_rng(8).normal(0,.001,(93,12000)).astype(np.float32)
    np.save(directory/"neural_data.npy",values)
    (directory/"metadata.json").write_text(json.dumps({"dataset":"explicit test fixture",
        "session_id":715093703,"probe_id":810755797,"signal_type":"LFP","units":"volts",
        "sampling_rate_hz":1250.,"num_channels":93,"num_samples":12000,
        "channel_ids":list(range(93)),"synthetic_channels":False}))
    return directory
