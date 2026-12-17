"""Metrics computation and timeline export for ComputeMesh."""

from __future__ import annotations

import pandas as pd

from src.simulate import SimulationResult


def compute_metrics(
    sim: SimulationResult,
    num_tasks: int,
    fixed_gpu_makespan_ms: float | None = None,
) -> dict[str, float | int | str]:
    """Compute makespan, throughput, transfer overhead, and optional speed-up (FR-8, Sec 10.4)."""
    makespan_ms = sim.makespan_ms
    total_compute_ms = sum(e.duration_ms for e in sim.events if e.event_type == "compute")
    total_transfer_ms = sum(e.duration_ms for e in sim.events if e.event_type == "transfer")
    total_bytes_copied = sum(e.num_bytes for e in sim.events if e.event_type == "transfer")

    throughput_tasks_per_s = (num_tasks / (makespan_ms / 1000.0)) if makespan_ms > 0 else 0.0
    transfer_overhead_pct = (total_transfer_ms / makespan_ms * 100.0) if makespan_ms > 0 else 0.0
    speedup_vs_fixed_gpu = (
        (fixed_gpu_makespan_ms / makespan_ms)
        if (fixed_gpu_makespan_ms is not None and makespan_ms > 0)
        else 1.0
    )

    return {
        "policy": sim.policy,
        "graph": sim.graph_name,
        "profile": sim.profile_name,
        "num_tasks": num_tasks,
        "makespan_ms": round(makespan_ms, 4),
        "predicted_makespan_ms": round(sim.predicted_makespan_ms, 4),
        "throughput_tasks_per_s": round(throughput_tasks_per_s, 3),
        "total_compute_ms": round(total_compute_ms, 4),
        "total_transfer_ms": round(total_transfer_ms, 4),
        "transfer_overhead_pct": round(transfer_overhead_pct, 2),
        "total_bytes_copied": total_bytes_copied,
        "speedup_vs_fixed_gpu": round(speedup_vs_fixed_gpu, 3),
    }


def timeline_to_dataframe(sim: SimulationResult) -> pd.DataFrame:
    """Convert SimulationResult events into a sorted pandas DataFrame."""
    rows = [
        {
            "event_type": e.event_type,
            "task_id": e.task_id,
            "device_id": e.device_id,
            "src_device_id": e.src_device_id,
            "dst_device_id": e.dst_device_id,
            "start_ms": e.start_ms,
            "end_ms": e.end_ms,
            "duration_ms": e.duration_ms,
            "num_bytes": e.num_bytes,
        }
        for e in sim.events
    ]
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["start_ms", "end_ms", "task_id"]).reset_index(drop=True)
    return df
