"""A bounded view of the actual recording; never a generated signal."""
from pathlib import Path
import json
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from src.experiments.storage import DEFAULT_DATA,digest
from .theme import figure_style,TOKENS


@st.cache_data(show_spinner=False)
def recording_view(stamp):
    directory=Path(DEFAULT_DATA)
    meta=json.loads((directory/"metadata.json").read_text())
    data=np.load(directory/"neural_data.npy",mmap_mode="r",allow_pickle=False)
    if data.shape!=(93,meta["num_samples"]) or data.dtype!=np.float32 or meta["units"]!="volts":
        raise ValueError("The recorded dataset does not match its metadata")
    samples=250
    return meta,np.arange(samples)/meta["sampling_rate_hz"],np.asarray(data[0,:samples],dtype=float)*1e6,digest(directory/"neural_data.npy")


def load_recording():
    path=Path(DEFAULT_DATA)
    stamp=tuple((p.stat().st_mtime_ns,p.stat().st_size) for p in (path/"neural_data.npy",path/"metadata.json"))
    return recording_view(stamp)


def waveform(meta,times,values):
    fig=go.Figure(go.Scatter(x=np.asarray(times)*1000,y=values,mode="lines",line=dict(color=TOKENS["green"],width=1.6),
        name="Recorded channel 1",hovertemplate="Time %{x:.2f} ms<br>%{y:.2f} μV<extra>Channel 1</extra>"))
    return figure_style(fig,"A small slice of recorded channel 1","Time (milliseconds)","Voltage (microvolts, μV)",245)
