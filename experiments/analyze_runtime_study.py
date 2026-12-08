"""Analyze measured Stage 2 runs; error bars describe between-run variability."""
from pathlib import Path
import sys
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/neurolab-matplotlib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.runtime_measurement import write_json, sha256

GROUP = ["workload", "mode", "speed", "channels", "work_factor", "batches", "detailed", "architecture"]
METRICS = ["mean_response_ms", "p99_response_ms", "completion_batches_sec", "miss_rate_5ms_pct",
           "miss_rate_150ms_pct", "mean_compute_ms", "mean_scheduling_delay_ms", "mean_coordination_ms",
           "mean_result_delivery_ms", "mean_output_complete_latency_ms", "elapsed_seconds"]
COLORS = {"sequential": "#126c9a", "multiprocessing": "#ce5825"}


def scaling_runs(runs, count):
    """Keep equal finite work; never pool 1x and 4x latency baselines."""
    return runs[(runs.channels == 93) & (runs.workload == "neural") &
                (runs.batches == count) & runs.detailed &
                ((runs["mode"] == "unpaced") | (runs.speed == 1))]


def analyze(path):
    path = Path(path)
    validation = json.loads((path / "validation.json").read_text())
    if validation["status"] != "passed":
        raise ValueError("Validate study before analysis")
    config = json.loads((path / "config.json").read_text())
    runs = pd.read_csv(path / "runs.csv")
    agg = runs.groupby(GROUP)[METRICS].agg(["mean", "std", "min", "max", "count"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.reset_index().to_csv(path / "across_repetitions.csv", index=False)
    compute = pd.read_csv(path / "compute_runs.csv")
    compute.groupby("channels")[["mean_compute_ms", "p99_compute_ms", "mean_detection_ms",
                                  "mean_decoding_ms", "mean_output_ms"]].agg(["mean", "std", "min", "max"]).to_csv(path / "compute_across_repetitions.csv")
    figures = path / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    paths = []

    def save(fig, name):
        for ax in fig.axes:
            if ax.get_xlabel().startswith("Channels"):
                ax.set_xticks(config["channels"])
                ax.set_xticklabels([str(ch) for ch in config["channels"]])
            elif ax.get_xlabel().startswith("Repeated evaluations"):
                ax.set_xticks(config["work_factors"])
                ax.set_xticklabels([str(f) for f in config["work_factors"]])
        fig.tight_layout()
        fig.savefig(figures / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(name)

    def line(ax, df, x, metric, label_prefix=""):
        for arch, group in df.groupby("architecture"):
            stats = group.groupby(x)[metric].agg(["mean", "std"]).sort_index()
            errors = stats["std"].fillna(0)
            if metric.startswith("miss_rate"):
                errors = [np.minimum(errors, stats["mean"]), np.minimum(errors, 100-stats["mean"])]
            ax.errorbar(stats.index, stats["mean"], yerr=errors, marker="o", capsize=3,
                        label=label_prefix+arch, color=COLORS[arch])
        if metric.startswith("miss_rate"):
            ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)

    primary = runs[(runs.workload == "neural") & (runs["mode"] == "paced") &
                   (runs.speed == 1) & (runs.work_factor == 1) & runs.detailed]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axes, ["mean_response_ms", "p99_response_ms"], ["Mean", "Mean of run P99s"]):
        line(ax, primary, "channels", metric)
        ax.set(xlabel="Channels (>93 synthetic)", ylabel="Application-visible latency (ms)", title=title+" — neural, 1×")
        ax.set_xscale("log", base=2)
    save(fig, "01_latency_channels.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    cc = compute.groupby("channels").mean(numeric_only=True)
    ax.plot(cc.index, cc.mean_compute_ms, marker="o", color="#34945f", label="Computation-only stage sum")
    line(ax, primary, "channels", "mean_response_ms")
    ax.set(xlabel="Channels (>93 synthetic)", ylabel="Mean duration (ms)", title="Independent compute cost versus paced response")
    ax.set_xscale("log", base=2)
    ax.legend(fontsize=8)
    save(fig, "02_computation_vs_response.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, arch in zip(axes, ("sequential", "multiprocessing")):
        for workload in ("passthrough", "neural"):
            d = runs[(runs.architecture == arch) & (runs.workload == workload) &
                     (runs["mode"] == "paced") & (runs.speed == 1) & (runs.work_factor == 1)]
            st = d.groupby("channels").mean_response_ms.agg(["mean", "std"])
            ax.errorbar(st.index, st["mean"], yerr=st["std"], marker="o", capsize=3, label=workload)
        ax.set(xlabel="Channels (>93 synthetic)", ylabel="Mean response (ms)", title=arch+" — 1×")
        ax.set_xscale("log", base=2); ax.legend(); ax.grid(alpha=.2)
    save(fig, "03_passthrough_vs_neural.png")

    payload = runs[(runs.workload == "payload") & (runs["mode"] == "unpaced")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, ylabel in zip(axes, ("mean_coordination_ms", "completion_batches_sec"),
                                 ("Compound coordination per batch (ms)", "MP whole-pipeline batches/s")):
        data = payload if metric == "mean_coordination_ms" else payload[payload.architecture == "multiprocessing"]
        line(ax, data, "payload_bytes", metric)
        ax.set(xlabel="Array bytes per hop (3 hops; small return)", ylabel=ylabel, title="Payload control — minimal computation")
        ax.set_xscale("log", base=2)
        sizes = sorted(payload.payload_bytes.unique())
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(size) for size in sizes], rotation=20)
    save(fig, "04_payload_sensitivity.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, speed in zip(axes, (1, 4)):
        d = runs[(runs.workload == "neural") & (runs["mode"] == "paced") &
                 (runs.speed == speed) & (runs.work_factor == 1)]
        line(ax, d, "channels", "miss_rate_5ms_pct")
        ax.set(xlabel="Channels (>93 synthetic)", ylabel="5 ms misses (%)", title=f"{speed}× — same {config['paced_batches']} batches")
        ax.set_xscale("log", base=2)
    save(fig, "05_deadlines.png")

    scaling = scaling_runs(runs, config["scaling_batches"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    line(axes[0], scaling[scaling["mode"] == "unpaced"], "work_factor", "completion_batches_sec")
    axes[0].set(xlabel="Repeated evaluations per stage", ylabel="Whole-pipeline batches/s", title="Artificial work scaling — unpaced")
    axes[0].set_xscale("log", base=2); axes[0].set_yscale("log")
    line(axes[1], scaling[scaling["mode"] == "paced"], "work_factor", "mean_response_ms")
    axes[1].set(xlabel="Repeated evaluations per stage", ylabel="Application-visible latency (ms)", title="Same artificial work — paced 1×")
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    save(fig, "06_workload_crossover.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    d = primary[primary.channels == 93]
    for arch, g in d.groupby("architecture"):
        axes[0].plot(g["repeat"], g.mean_response_ms, marker="o", label=arch, color=COLORS[arch])
        axes[1].plot(g["repeat"], g.p99_response_ms, marker="o", label=arch, color=COLORS[arch])
    for ax, title in zip(axes, ("Mean", "P99")):
        ax.set(xlabel="Independent run repetition", ylabel="Response (ms)", title=title+" — 93 channels, neural, 1×")
        ax.legend(); ax.grid(alpha=.2)
    save(fig, "07_run_variability.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    means = d.groupby("architecture")[["mean_scheduling_delay_ms", "mean_compute_ms", "mean_coordination_ms"]].mean()
    means.columns = ["Scheduling / producer delay", "Stage work", "Compound coordination incl. result delivery"]
    means.plot.bar(stacked=True, ax=ax, rot=0, color=["#aebcc7", "#34945f", "#ce8b34"])
    ax.set(ylabel="Mean response contribution (ms)", xlabel="Architecture", title="Exact endpoint decomposition — neural 93ch, 1×")
    ax.legend(fontsize=8)
    save(fig, "08_latency_decomposition.png")

    capacity = runs[(runs.workload == "neural") & (runs["mode"] == "unpaced") &
                    (runs.work_factor == 1) & runs.detailed & (runs.batches == config["throughput_batches"])]
    fig, ax = plt.subplots(figsize=(8, 4))
    line(ax, capacity, "channels", "completion_batches_sec")
    ax.set(xlabel="Channels (>93 synthetic)", ylabel="Whole-pipeline batches/s", title="Unpaced original neural workload — equal finite work")
    ax.set_xscale("log", base=2)
    save(fig, "09_unpaced_capacity.png")

    # Paired ratios retain each repetition, rather than ratios of unrelated means.
    paired = scaling[scaling["mode"] == "unpaced"].pivot(index=["work_factor", "repeat"], columns="architecture", values="completion_batches_sec")
    paired["mp_over_seq"] = paired.multiprocessing / paired.sequential
    paired.to_csv(path / "crossover_pairs.csv")
    analysis_source = Path(__file__).read_bytes()
    (path / "analysis_source.py").write_bytes(analysis_source)
    write_json(path / "analysis.json", {"primary_93ch_1x": d.groupby("architecture")[METRICS].mean().dropna(axis=1).to_dict(orient="index"),
              "scaling_paired_ratio_mean": {str(k): float(v) for k, v in paired.groupby(level=0).mp_over_seq.mean().items()},
              "figures": paths, "analysis_source_sha256": sha256(path / "analysis_source.py"),
              "error_bars": "Between-run sample standard deviation; P99 is mean of run P99s, not pooled"})
    print("Analyzed", len(runs), "runs; generated", len(paths), "figures in", figures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    analyze(parser.parse_args().run_dir)
