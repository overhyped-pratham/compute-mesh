"""Generate comparison charts and Gantt timeline from experiment results (FR-13)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _grouped_bar(
    df: pd.DataFrame,
    value_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    normal = df[df["scenario"] == "normal"]
    grouped = normal.groupby(["graph", "policy"], as_index=False)[value_col].median()

    graphs = list(dict.fromkeys(grouped["graph"]))
    policies = ["fixed_cpu", "fixed_gpu", "round_robin", "heft", "ours"]
    policies = [p for p in policies if p in set(grouped["policy"])]

    x = np.arange(len(graphs))
    width = 0.15

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, pol in enumerate(policies):
        vals = []
        for g in graphs:
            sub = grouped[(grouped["graph"] == g) & (grouped["policy"] == pol)]
            vals.append(float(sub[value_col].iloc[0]) if not sub.empty else 0.0)
        offset = (i - (len(policies) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width, label=pol)

    ax.set_xticks(x)
    ax.set_xticklabels(graphs)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(title="Policy", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_gantt(timeline_csv: Path, out_path: Path, title: str = "ComputeMesh Gantt Timeline") -> None:
    df = pd.read_csv(timeline_csv)
    if df.empty:
        return

    lanes = list(dict.fromkeys(df["device_id"]))
    lane_y = {lane: idx for idx, lane in enumerate(lanes)}
    colors = {"compute": "#2b6cb0", "transfer": "#dd6b20"}

    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.8 * len(lanes) + 1.5)))
    for _, row in df.iterrows():
        y = lane_y[row["device_id"]]
        start = float(row["start_ms"])
        dur = float(row["duration_ms"])
        etype = row["event_type"]
        ax.barh(
            y,
            dur,
            left=start,
            height=0.55,
            color=colors.get(etype, "#4a5568"),
            edgecolor="white",
            linewidth=0.6,
        )
        if dur >= 1.0:
            ax.text(
                start + dur / 2.0,
                y,
                str(row["task_id"]),
                va="center",
                ha="center",
                color="white",
                fontsize=7,
            )

    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels(lanes)
    ax.set_xlabel("Time (ms)")
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_all_plots(results_dir: Path) -> None:
    exp_csv = results_dir / "experiment_results.csv"
    timeline_csv = results_dir / "sample_timeline_ours_wide.csv"

    df = pd.read_csv(exp_csv)
    _grouped_bar(
        df,
        "makespan_ms",
        "Makespan (ms, lower is better)",
        "Makespan Comparison (Normal Scenario, Median across seeds)",
        results_dir / "makespan_comparison.png",
    )
    _grouped_bar(
        df,
        "throughput_tasks_per_s",
        "Throughput (tasks/s, higher is better)",
        "Throughput Comparison (Normal Scenario)",
        results_dir / "throughput_comparison.png",
    )
    _grouped_bar(
        df,
        "transfer_overhead_pct",
        "Transfer Overhead (% of makespan)",
        "Transfer Overhead Comparison (Normal Scenario)",
        results_dir / "transfer_overhead.png",
    )
    if timeline_csv.exists():
        plot_gantt(
            timeline_csv,
            results_dir / "gantt_timeline.png",
            title="ComputeMesh (ours) Timeline on Wide-12 (CPU 2 threads + T4)",
        )


if __name__ == "__main__":
    generate_all_plots(Path(__file__).resolve().parent)
    print("Plots generated in results/")
