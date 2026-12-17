"""Sensitivity runner: sweep transfer bandwidth and CPU speed factors (FR-12)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.devices import load_devices
from src.graph import load_graph
from src.metrics import compute_metrics
from src.scheduler import schedule_ours
from src.simulate import run_simulation


def run_sensitivity(
    profile_path: Path | None = None,
    graph_paths: list[Path] | None = None,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    """Run bandwidth and CPU speed sweeps and record whether placements change."""
    profile_path = profile_path or (ROOT / "data" / "specs" / "devices.json")
    if graph_paths is None:
        gdir = ROOT / "data" / "graphs"
        graph_paths = [gdir / "wide.json", gdir / "deep.json", gdir / "mixed.json"]
    out_csv = out_csv or (ROOT / "results" / "sensitivity_results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    base_profile = load_devices(profile_path)
    bw_factors = [0.25, 0.5, 1.0, 2.0]
    cpu_factors = [0.5, 1.0, 2.0, 4.0]

    rows: list[dict] = []
    for gpath in graph_paths:
        graph = load_graph(gpath)
        base_plan = schedule_ours(graph, base_profile)

        for bw in bw_factors:
            mod_profile = base_profile.with_scenario(bandwidth_scale=bw)
            plan = schedule_ours(graph, mod_profile)
            sim = run_simulation(plan, graph, mod_profile)
            metrics = compute_metrics(sim, len(graph.tasks))
            rows.append(
                {
                    "graph": graph.name,
                    "sweep_param": "bandwidth_scale",
                    "factor": bw,
                    "cpu_threads": mod_profile.get("cpu").threads,
                    "makespan_ms": metrics["makespan_ms"],
                    "transfer_overhead_pct": metrics["transfer_overhead_pct"],
                    "decision_changed": plan.assignments != base_plan.assignments,
                    "gpu_tasks": sum(1 for d in plan.assignments.values() if d == "gpu"),
                    "cpu_tasks": sum(1 for d in plan.assignments.values() if d == "cpu"),
                }
            )

        for cpu_s in cpu_factors:
            mod_profile = base_profile.with_scenario(cpu_speed_scale=cpu_s)
            plan = schedule_ours(graph, mod_profile)
            sim = run_simulation(plan, graph, mod_profile)
            metrics = compute_metrics(sim, len(graph.tasks))
            rows.append(
                {
                    "graph": graph.name,
                    "sweep_param": "cpu_speed_scale",
                    "factor": cpu_s,
                    "cpu_threads": mod_profile.get("cpu").threads,
                    "makespan_ms": metrics["makespan_ms"],
                    "transfer_overhead_pct": metrics["transfer_overhead_pct"],
                    "decision_changed": plan.assignments != base_plan.assignments,
                    "gpu_tasks": sum(1 for d in plan.assignments.values() if d == "gpu"),
                    "cpu_tasks": sum(1 for d in plan.assignments.values() if d == "cpu"),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    df = run_sensitivity()
    print(f"Saved {len(df)} sensitivity rows to results/sensitivity_results.csv")
