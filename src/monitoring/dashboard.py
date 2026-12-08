
from pathlib import Path
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
LIVE_DIR = ROOT / "results" / "live"

st.set_page_config(
    page_title="BCI Latency Monitor",
    layout="wide",
)

# --------------------------------------------------
# Dashboard introduction
# --------------------------------------------------

st.title("BCI Latency Monitor")

st.caption(
    "Real-Time Performance Monitoring for Brain-Computer "
    "Interface Pipelines | COMP 690"
)

st.markdown(
    """
    A **Brain-Computer Interface (BCI)** translates neural
    signals into commands that a computer can understand.

    This dashboard monitors the processing time of a
    simulated BCI pipeline as it replays neural data.

    **Our goal:** Understand how pipeline architecture,
    processing delays, and timing constraints affect
    the ability of a BCI system to respond on time.
    """
)

with st.expander("How does a BCI processing pipeline work?"):
    st.markdown(
        """
        A BCI processing pipeline typically involves
        several steps:

        1. **Neural data acquisition:** Collect electrical
           signals from neural recording channels.

        2. **Scheduling:** Wait until the processing system
           is ready to handle incoming data.

        3. **Detection:** Identify relevant neural events
           or features in the recorded signals.

        4. **Decoding:** Translate the detected neural
           activity into a prediction or command.

        5. **Output:** Produce the final system response.

        Each step takes time. Together, they determine
        the system's **end-to-end latency**.

        A BCI must balance accurate processing with
        timely responses. Even if a pipeline produces
        correct outputs, excessive processing delays
        may make it unsuitable for time-sensitive use.

        This dashboard focuses on the **timing
        performance** of the processing pipeline,
        not the accuracy of neural decoding.
        """
    )

st.divider()

# --------------------------------------------------
# Sidebar: Experiment settings
# --------------------------------------------------

st.sidebar.header("Experiment Settings")

st.sidebar.markdown(
    """
    An **experiment** is one execution of the BCI
    processing pipeline with a particular configuration.

    Different experiments may use different architectures,
    numbers of neural recording channels, or processing
    conditions.

    Select an experiment to inspect its performance.
    """
)

run_files = sorted(
    LIVE_DIR.glob("*.json"),
    reverse=True,
)

if not run_files:
    st.info(
        "No experiments found yet. "
        "Run `scripts/run_live.py` in a separate terminal "
        "to generate live measurements."
    )
    st.stop()

selected_file = st.sidebar.selectbox(
    "Select Experiment Run",
    run_files,
    format_func=lambda p: p.stem,
    help=(
        "Each file represents a recorded or currently running "
        "BCI pipeline experiment. Selecting a run loads "
        "its configuration and processing measurements."
    ),
)

st.sidebar.caption(
    "Each experiment records the processing time of "
    "individual batches of neural data."
)

deadline = st.sidebar.selectbox(
    "Latency Deadline",
    [5, 150],
    format_func=lambda x: f"{x} ms",
    help=(
        "The maximum acceptable processing time for "
        "one batch. A batch exceeding this limit "
        "counts as a deadline miss."
    ),
)

if deadline == 5:
    st.sidebar.info(
        "**5 ms: Strict latency target**\n\n"
        "Tests whether the pipeline can satisfy "
        "a very tight timing constraint."
    )
else:
    st.sidebar.info(
        "**150 ms: Relaxed latency target**\n\n"
        "Tests whether the pipeline can satisfy "
        "a less restrictive timing constraint."
    )

st.sidebar.caption(
    "These are experimental timing targets, "
    "not universal requirements for every BCI."
)

st.sidebar.divider()

st.sidebar.markdown("**Live Monitoring**")

st.sidebar.caption(
    "The dashboard checks for new measurements "
    "every second. Metrics and graphs update "
    "as additional batches are processed."
)


# --------------------------------------------------
# Load experiment data
# --------------------------------------------------

def load_data(info_path):
    info = json.loads(info_path.read_text())

    metrics_path = LIVE_DIR / info["metrics_file"]

    if not metrics_path.exists():
        return info, pd.DataFrame()

    records = []

    with open(metrics_path, "r") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # Skip incomplete lines during live writes.
                continue

    return info, pd.DataFrame(records)


# --------------------------------------------------
# Helper: Explain experiment architecture
# --------------------------------------------------

def explain_architecture(architecture):
    name = str(architecture).lower()

    if "serial" in name or "sequential" in name:
        return (
            "This experiment uses a sequential processing "
            "architecture. Pipeline operations execute "
            "one after another, so later operations must "
            "wait for earlier ones to finish."
        )

    if "parallel" in name or "concurrent" in name:
        return (
            "This experiment uses a parallel or concurrent "
            "processing architecture. Some operations may "
            "execute simultaneously or overlap, potentially "
            "reducing waiting time and improving throughput."
        )

    if "pipeline" in name:
        return (
            "This experiment uses a pipelined architecture. "
            "Different stages may work on different batches "
            "at the same time, allowing processing to overlap."
        )

    return (
        "This value identifies the processing architecture "
        "used in the experiment. Its exact behavior depends "
        "on the implementation in the experiment runner."
    )


# --------------------------------------------------
# Live dashboard
# --------------------------------------------------

@st.fragment(run_every="1s")
def render_dashboard():

    info, df = load_data(selected_file)

    # ----------------------------------------------
    # Section 1: Experiment overview
    # ----------------------------------------------

    st.header("1. Experiment Overview")

    st.markdown(
        """
        This section describes **how the selected
        experiment is configured**.

        The configuration helps explain why different
        experiments may have different processing times.
        """
    )

    architecture = info.get("architecture", "Unknown")
    channels = info.get("channels", "Unknown")
    status = info.get("status", "Unknown")

    sampling_rate = info.get("sampling_rate_hz", 0)
    batch_interval = info.get("batch_interval_ms", 0)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Processing Architecture",
            str(architecture),
            help=(
                "Describes how the pipeline organizes "
                "and executes processing operations."
            ),
        )

    with col2:
        st.metric(
            "Neural Channels",
            str(channels),
            help=(
                "Number of neural recording channels "
                "included in the experiment."
            ),
        )

    with col3:
        st.metric(
            "Experiment Status",
            str(status),
            help=(
                "The status reported by the experiment "
                "runner, such as running or completed."
            ),
        )

    with st.expander("What do these experiment settings mean?"):
        st.markdown(
            f"""
            **Processing Architecture: {architecture}**

            {explain_architecture(architecture)}

            **Neural Channels: {channels}**

            A neural channel represents a recording
            location or signal stream.

            More channels generally mean more neural
            data is available for processing. Depending
            on the algorithms and architecture, this
            can increase computational work.

            **Experiment Status: {status}**

            Indicates the state recorded in the
            experiment metadata.

            **Sampling Rate: {sampling_rate:.2f} Hz**

            The number of signal samples recorded
            per second, per channel.

            For example, a sampling rate of 1,000 Hz
            means that each channel produces
            1,000 samples per second.

            **Batch Interval: {batch_interval:.3f} ms**

            The configured time interval between
            consecutive input batches.

            A smaller interval means new batches
            arrive more frequently, leaving less
            time for processing each batch.

            **Selected Deadline: {deadline} ms**

            The maximum end-to-end processing
            time allowed for each batch in
            this dashboard's analysis.
            """
        )

    st.caption(
        f"Sampling Rate: {sampling_rate:.2f} Hz  |  "
        f"Batch Interval: {batch_interval:.3f} ms  |  "
        f"Latency Deadline: {deadline} ms"
    )

    if df.empty:
        st.info(
            "Waiting for the first batch of measurements. "
            "Performance metrics will appear once the "
            "experiment produces data."
        )
        return

    required_columns = [
        "end_to_end_ms",
        "time_seconds",
        "scheduling_delay_ms",
        "detection_ms",
        "decoding_ms",
        "output_ms",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        st.error(
            "The experiment is missing required measurements: "
            + ", ".join(missing)
        )
        return

    df = df.copy()

    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(subset=required_columns)

    if df.empty:
        st.info("Waiting for valid processing measurements.")
        return

    latency = df["end_to_end_ms"]

    miss_count = int((latency > deadline).sum())
    miss_rate = miss_count / len(df) * 100

    elapsed = (
        df["time_seconds"].iloc[-1]
        - df["time_seconds"].iloc[0]
        + batch_interval / 1000
    )

    throughput = len(df) / elapsed if elapsed > 0 else 0

    # ----------------------------------------------
    # Section 2: Performance metrics
    # ----------------------------------------------

    st.divider()
    st.header("2. Overall Pipeline Performance")

    st.markdown(
        """
        These metrics summarize **how quickly the BCI
        pipeline processes neural data** and how
        consistently it meets its timing deadline.

        Lower latency and fewer deadline misses
        generally indicate better timing performance.
        """
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Mean Latency",
            f"{latency.mean():.3f} ms",
            help=(
                "Average end-to-end processing time "
                "across all measured batches. "
                "Lower is generally better."
            ),
        )

        st.caption(
            "Average time required to process "
            "one batch of neural data."
        )

    with col2:
        st.metric(
            "P99 Latency",
            f"{latency.quantile(0.99):.3f} ms",
            help=(
                "99th percentile latency. Approximately "
                "99% of batches have latency at or "
                "below this value."
            ),
        )

        st.caption(
            "Shows how slow processing becomes "
            "for the slowest ~1% of batches."
        )

    with col3:
        st.metric(
            "Deadline Miss Rate",
            f"{miss_rate:.3f}%",
            help=(
                "Percentage of batches whose end-to-end "
                "latency exceeds the selected deadline."
            ),
        )

        st.caption(
            f"Percentage of batches taking longer "
            f"than {deadline} ms."
        )

    with col4:
        st.metric(
            "Replay Throughput",
            f"{throughput:.1f} batches/s",
            help=(
                "Approximate number of batches processed "
                "per second of reported replay time."
            ),
        )

        st.caption(
            "How many batches the replay processes "
            "per second."
        )

    st.metric(
        "Total Processed Batches",
        f"{len(df):,}",
        help=(
            "Total number of valid batch measurements "
            "recorded so far in the selected experiment."
        ),
    )

    with st.expander("How should I interpret these metrics?"):
        st.markdown(
            """
            **Mean Latency**

            Measures typical processing speed.

            Example: A mean latency of 3 ms means
            the average batch takes 3 milliseconds
            to travel through the processing pipeline.

            **P99 Latency**

            Measures performance near the slow
            end of the latency distribution.

            Example: P99 = 8 ms means approximately
            99% of batches finish within 8 ms.

            This is useful because a low average
            latency can hide occasional large delays.

            **Deadline Miss Rate**

            Measures how frequently the pipeline
            violates its timing constraint.

            Example: A 10% miss rate means
            10 out of every 100 batches, on average,
            exceed the selected deadline.

            **Replay Throughput**

            Measures how many batches are processed
            per second of reported replay time.

            Higher throughput means the replay
            processes more batches per second.
            It does not necessarily imply lower
            individual-batch latency.

            **Processed Batches**

            Shows how much measurement data
            has been collected so far.
            """
        )

    # ----------------------------------------------
    # Automatic performance interpretation
    # ----------------------------------------------

    st.subheader("Performance Interpretation")

    p99 = latency.quantile(0.99)

    if miss_count == 0:
        st.success(
            f"All {len(df):,} measured batches met "
            f"the {deadline} ms deadline."
        )

    elif miss_rate < 5:
        st.warning(
            f"{miss_count:,} of {len(df):,} batches "
            f"exceeded the {deadline} ms deadline "
            f"({miss_rate:.2f}% miss rate)."
        )

    else:
        st.error(
            f"{miss_count:,} of {len(df):,} batches "
            f"exceeded the {deadline} ms deadline "
            f"({miss_rate:.2f}% miss rate)."
        )

    if p99 <= deadline:
        st.caption(
            "The P99 latency is within the selected "
            "deadline, indicating that approximately "
            "99% of batches meet this timing target."
        )
    else:
        st.caption(
            "P99 latency exceeds the selected deadline. "
            "This suggests that slower batches may be "
            "a concern even if average latency is low."
        )

    # ----------------------------------------------
    # Section 3: Latency over time
    # ----------------------------------------------

    st.divider()
    st.header("3. End-to-End Latency Over Time")

    st.markdown(
        """
        This graph shows **how long each neural-data
        batch takes to process** as the experiment
        progresses.

        - **X-axis:** Time in the replay, measured
          in seconds.
        - **Y-axis:** Processing latency in milliseconds.
        - **Blue line:** Measured end-to-end latency.
        - **Red dashed line:** Selected latency deadline.

        **What to look for:** Blue-line peaks above
        the red line indicate batches that missed
        the deadline. Large spikes or sustained
        increases may indicate timing instability.
        """
    )

    recent = df.tail(1500)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=recent["time_seconds"],
            y=recent["end_to_end_ms"],
            mode="lines",
            name="End-to-End Latency",
            line=dict(color="#3b82f6"),
            hovertemplate=(
                "Replay Time: %{x:.3f} s"
                "&lt;br&gt;Latency: %{y:.3f} ms"
                "&lt;extra&gt;&lt;/extra&gt;"
            ),
        )
    )

    fig.add_hline(
        y=deadline,
        line_dash="dash",
        line_color="red",
        annotation_text=f"{deadline} ms deadline",
    )

    fig.update_layout(
        xaxis_title="Replay Time (seconds)",
        yaxis_title="End-to-End Latency (ms)",
        height=370,
        margin=dict(l=20, r=20, t=30, b=20),
        hovermode="x unified",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Displaying the most recent 1,500 batches "
        "to keep the live graph readable."
    )

    # ----------------------------------------------
    # Section 4: Latency breakdown
    # ----------------------------------------------

    st.divider()
    st.header("4. Where Does Processing Time Go?")

    st.markdown(
        """
        The BCI pipeline consists of several processing
        stages. Each stage contributes to the total
        end-to-end latency.

        This graph compares the **average time spent
        in each stage** across all measured batches.

        Larger bars identify stages that contribute
        more time to the overall processing delay.
        """
    )

    breakdown = {
        "Scheduling Delay": df["scheduling_delay_ms"].mean(),
        "Detection": df["detection_ms"].mean(),
        "Decoding": df["decoding_ms"].mean(),
        "Output": df["output_ms"].mean(),
    }

    measured = sum(breakdown.values())
    other = max(0.0, latency.mean() - measured)

    breakdown["Other Overhead"] = other

    breakdown_df = pd.DataFrame(
        {
            "Stage": list(breakdown.keys()),
            "Mean Duration (ms)": list(breakdown.values()),
        }
    )

    fig_breakdown = go.Figure()

    fig_breakdown.add_trace(
        go.Bar(
            x=breakdown_df["Stage"],
            y=breakdown_df["Mean Duration (ms)"],
            marker_color="#3b82f6",
            hovertemplate=(
                "%{x}"
                "&lt;br&gt;Mean Duration: %{y:.3f} ms"
                "&lt;extra&gt;&lt;/extra&gt;"
            ),
        )
    )

    fig_breakdown.update_layout(
        xaxis_title="Pipeline Stage",
        yaxis_title="Average Duration (ms)",
        height=360,
        margin=dict(l=20, r=20, t=20, b=20),
    )

    st.plotly_chart(
        fig_breakdown,
        use_container_width=True,
    )

    with st.expander("What does each processing stage mean?"):
        st.markdown(
            """
            **1. Scheduling Delay**

            Time spent waiting before processing
            can begin.

            This may occur when the processor is
            busy handling other work.

            Higher scheduling delays can indicate
            contention or insufficient processing
            capacity.

            **2. Detection**

            Time spent identifying relevant features
            or events in the neural signal.

            Detection is often a prerequisite for
            downstream decoding.

            **3. Decoding**

            Time spent converting processed neural
            information into a predicted output
            or command.

            **4. Output**

            Time spent producing or delivering
            the pipeline's resulting output.

            **5. Other Overhead**

            The remaining difference between
            mean end-to-end latency and the
            sum of the measured stage averages.

            This may include measurement overhead,
            transitions between stages, or additional
            processing not captured in the four
            named stage measurements.

            It should not automatically be interpreted
            as a separately measured processing stage.

            **Why this matters**

            Identifying expensive stages helps
            determine where optimizations might
            have the greatest effect.
            """
        )

    # ----------------------------------------------
    # Section 5: Latency distribution
    # ----------------------------------------------

    st.divider()
    st.header("5. Latency Distribution")

    st.markdown(
        """
        The previous graph shows how latency changes
        over time. This histogram instead shows
        **how frequently different latency values occur**.

        - **X-axis:** Processing latency in milliseconds.
        - **Y-axis:** Number of batches in each latency range.
        - **Blue bars:** Number of batches with similar latency.
        - **Red dashed line:** Selected latency deadline.

        **What to look for:** A narrow distribution
        suggests more consistent processing times.
        A long right tail indicates occasional
        slow batches. Bars to the right of the
        deadline represent timing violations.
        """
    )

    fig_hist = go.Figure()

    fig_hist.add_trace(
        go.Histogram(
            x=latency,
            nbinsx=60,
            marker_color="#3b82f6",
            name="Batch Latency",
        )
    )

    fig_hist.add_vline(
        x=deadline,
        line_color="red",
        line_dash="dash",
        annotation_text=f"{deadline} ms",
    )

    fig_hist.update_layout(
        xaxis_title="End-to-End Latency (ms)",
        yaxis_title="Number of Batches",
        height=350,
        margin=dict(l=20, r=20, t=30, b=20),
    )

    st.plotly_chart(
        fig_hist,
        use_container_width=True,
    )

    with st.expander("How do I interpret this distribution?"):
        st.markdown(
            """
            **Narrow distribution**

            Most batches have similar processing times,
            indicating more consistent latency.

            **Wide distribution**

            Batch processing times vary substantially.

            **Long right tail**

            Some batches take much longer than
            most others. These outliers can be
            important for time-sensitive systems.

            **Values beyond the deadline**

            Batches taking longer than the selected
            timing target.

            A pipeline can have excellent average
            latency while still occasionally
            experiencing very slow batches.
            """
        )

    # ----------------------------------------------
    # Section 6: Detailed measurements
    # ----------------------------------------------

    st.divider()
    st.header("6. Detailed Performance Statistics")

    st.markdown(
        """
        These tables provide additional measurements
        for understanding **latency consistency**
        and **deadline compliance**.
        """
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Latency Percentiles")

        st.caption(
            "Percentiles describe how processing time "
            "is distributed across batches."
        )

        percentile_table = pd.DataFrame(
            {
                "Metric": [
                    "P50 (Median)",
                    "P95",
                    "P99",
                    "Maximum",
                ],
                "Latency (ms)": [
                    latency.quantile(0.50),
                    latency.quantile(0.95),
                    latency.quantile(0.99),
                    latency.max(),
                ],
            }
        )

        st.dataframe(
            percentile_table.style.format(
                {"Latency (ms)": "{:.3f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )

        with st.expander("What are P50, P95, and P99?"):
            st.markdown(
                """
                **P50 (Median):** 50% of measured
                batches have latency at or below
                this value.

                **P95:** 95% of measured batches
                have latency at or below this value.

                **P99:** 99% of measured batches
                have latency at or below this value.

                **Maximum:** The slowest measured
                batch in the experiment.

                Comparing P50 and P99 helps reveal
                whether occasional batches take
                much longer than typical ones.
                """
            )

    with right:
        st.subheader("Deadline Statistics")

        st.caption(
            "Compares the same measured batches "
            "against both experimental timing targets."
        )

        deadline_table = pd.DataFrame(
            {
                "Deadline": ["5 ms", "150 ms"],
                "Misses": [
                    int((latency > 5).sum()),
                    int((latency > 150).sum()),
                ],
                "Miss Rate (%)": [
                    (latency > 5).mean() * 100,
                    (latency > 150).mean() * 100,
                ],
            }
        )

        st.dataframe(
            deadline_table.style.format(
                {"Miss Rate (%)": "{:.3f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )

        with st.expander("How do deadline statistics work?"):
            st.markdown(
                """
                **Deadline**

                The maximum allowed end-to-end
                latency for a batch.

                **Misses**

                The number of batches that exceeded
                that timing limit.

                **Miss Rate**

                The percentage of processed batches
                that exceeded the deadline.

                A batch taking 10 ms would miss
                a 5 ms deadline but meet a
                150 ms deadline.

                Comparing these targets demonstrates
                how the same processing pipeline
                behaves under different timing
                requirements.
                """
            )

    # ----------------------------------------------
    # Section 7: Raw data
    # ----------------------------------------------

    st.divider()
    st.header("7. Raw Measurements and Export")

    st.markdown(
        """
        Every row in the raw measurements represents
        one processed batch of neural data.

        These records contain the individual
        processing times used to calculate the
        metrics and create the graphs above.

        You can inspect the most recent measurements
        or download the complete dataset for
        additional analysis.
        """
    )

    with st.expander("View recent batch measurements"):
        st.dataframe(
            df.tail(100),
            use_container_width=True,
        )

        st.caption(
            "Showing the latest 100 batches. "
            "All recorded batches are included "
            "in the downloadable CSV."
        )

    st.download_button(
        "Download Experiment Metrics (CSV)",
        data=df.to_csv(index=False),
        file_name=(
            f"{info.get('run_id', selected_file.stem)}"
            "_metrics.csv"
        ),
        mime="text/csv",
        help=(
            "Download all available batch measurements "
            "for analysis in Python, Excel, or R."
        ),
    )


render_dashboard()
