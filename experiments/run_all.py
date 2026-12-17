"""Main experiment runner for ComputeMesh (FR-11, FR-15, Section 10)."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import matplotlib
import networkx as nx
import pandas as pd
import simpy

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.generate_graphs import make_deep_graph, make_wide_graph
from experiments.sensitivity import run_sensitivity
from results.plots import generate_all_plots
from src.baselines import (
    schedule_fixed_cpu,
    schedule_fixed_gpu,
    schedule_heft,
    schedule_round_robin,
)
from src.devices import load_devices
from src.graph import TaskGraph, load_graph, validate_graph
from src.metrics import compute_metrics, timeline_to_dataframe
from src.scheduler import reschedule_on_failure, schedule_ours
from src.simulate import run_simulation


POLICIES = {
    "fixed_cpu": schedule_fixed_cpu,
    "fixed_gpu": schedule_fixed_gpu,
    "round_robin": schedule_round_robin,
    "heft": schedule_heft,
    "ours": schedule_ours,
}

SEEDS = [42, 43, 44, 45, 46]


def _software_versions() -> str:
    return (
        f"python={platform.python_version()};"
        f"simpy={simpy.__version__};"
        f"networkx={nx.__version__};"
        f"pandas={pd.__version__};"
        f"matplotlib={matplotlib.__version__}"
    )


def _load_experiment_graphs() -> list[tuple[str, int, TaskGraph]]:
    items: list[tuple[str, int, TaskGraph]] = []
    for seed in SEEDS:
        items.append(("wide", seed, validate_graph(make_wide_graph(seed=seed))))
        items.append(("deep", seed, validate_graph(make_deep_graph(seed=seed))))

    mixed_path = ROOT / "data" / "graphs" / "mixed.json"
    items.append(("mixed", 0, load_graph(mixed_path)))

    samples_dir = ROOT / "data" / "samples"
    if samples_dir.exists():
        for sp in sorted(samples_dir.glob("*.json")):
            items.append((sp.stem, 0, load_graph(sp)))
    return items


def run_all() -> pd.DataFrame:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    base_profile = load_devices(ROOT / "data" / "specs" / "devices.json")
    versions = _software_versions()
    graph_items = _load_experiment_graphs()

    scenarios = {
        "normal": base_profile,
        "bw_halved": base_profile.with_scenario(bandwidth_scale=0.5),
        "cpu_doubled": base_profile.with_scenario(cpu_speed_scale=2.0),
        "unified_memory_model": base_profile.with_scenario(unified_memory=True),
    }

    rows: list[dict] = []
    saved_sample_timeline = False

    for graph_label, seed, graph in graph_items:
        for scen_name, prof in scenarios.items():
            # Run fixed_gpu first to compute speed-up vs fixed_gpu
            gpu_plan = schedule_fixed_gpu(graph, prof)
            gpu_sim = run_simulation(gpu_plan, graph, prof)
            fixed_gpu_ms = gpu_sim.makespan_ms

            for pol_name, pol_fn in POLICIES.items():
                plan = pol_fn(graph, prof)
                sim = run_simulation(plan, graph, prof)
                m = compute_metrics(sim, len(graph.tasks), fixed_gpu_makespan_ms=fixed_gpu_ms)
                m.update(
                    {
                        "graph_family": graph_label,
                        "seed": seed,
                        "scenario": scen_name,
                        "cpu_threads": prof.get("cpu").threads,
                        "software_versions": versions,
                        "data_source": graph.source,
                    }
                )
                rows.append(m)

                if (
                    not saved_sample_timeline
                    and graph_label == "wide"
                    and seed == 42
                    and scen_name == "normal"
                    and pol_name == "ours"
                ):
                    tl_df = timeline_to_dataframe(sim)
                    tl_df.to_csv(results_dir / "sample_timeline_ours_wide.csv", index=False)
                    saved_sample_timeline = True

        # Device-lost fallback scenario (GPU fails at 25% of predicted makespan)
        if seed in (0, 42):
            initial_plan = schedule_ours(graph, base_profile)
            fail_t = initial_plan.predicted_makespan_ms * 0.25
            fb_plan = reschedule_on_failure(
                initial_plan, graph, base_profile, failed_device_id="gpu", fail_time_ms=fail_t
            )
            # Simulate with GPU available for completed prefix; surviving profile is used for fallback
            fb_sim = run_simulation(fb_plan, graph, base_profile)
            m = compute_metrics(fb_sim, len(graph.tasks))
            m.update(
                {
                    "graph_family": graph_label,
                    "seed": seed,
                    "scenario": "device_lost_gpu",
                    "cpu_threads": base_profile.get("cpu").threads,
                    "software_versions": versions,
                    "data_source": graph.source,
                }
            )
            rows.append(m)

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "experiment_results.csv", index=False)

    # Summary table: median and min/max range across seeds (Section 10.5)
    summary = (
        df[df["scenario"] == "normal"]
        .groupby(["graph_family", "policy", "cpu_threads"], as_index=False)
        .agg(
            makespan_median_ms=("makespan_ms", "median"),
            makespan_min_ms=("makespan_ms", "min"),
            makespan_max_ms=("makespan_ms", "max"),
            throughput_median=("throughput_tasks_per_s", "median"),
            transfer_overhead_median_pct=("transfer_overhead_pct", "median"),
            speedup_vs_gpu_median=("speedup_vs_fixed_gpu", "median"),
        )
    )
    summary.to_csv(results_dir / "summary_normal.csv", index=False)

    run_sensitivity()
    generate_all_plots(results_dir)
    return df


if __name__ == "__main__":
    df = run_all()
    print(f"Completed {len(df)} experiment runs. Results written to results/")
