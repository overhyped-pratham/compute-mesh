"""Unit, consistency, fallback, and sensitivity tests for ComputeMesh (PRD Sec 16)."""

from __future__ import annotations

import pytest

from src.baselines import (
    schedule_fixed_cpu,
    schedule_fixed_gpu,
    schedule_heft,
    schedule_round_robin,
)
from src.costs import copy_time_ms
from src.devices import Device, DeviceProfile, load_devices
from src.graph import validate_graph
from src.metrics import compute_metrics
from src.scheduler import reschedule_on_failure, schedule_ours
from src.simulate import run_simulation


def _two_device_profile() -> DeviceProfile:
    cpu = Device(
        id="cpu",
        name="CPU",
        device_type="cpu",
        threads=2,
        memory_bytes=16_000_000_000,
        memory_bandwidth_gbps=25.6,
        bandwidth_gbps={"cpu": 0.0, "gpu": 12.0},
    )
    gpu = Device(
        id="gpu",
        name="GPU",
        device_type="gpu",
        threads=1,
        memory_bytes=16_000_000_000,
        memory_bandwidth_gbps=320.0,
        bandwidth_gbps={"gpu": 0.0, "cpu": 12.0},
    )
    return DeviceProfile("test_profile", "Unit test profile", {"cpu": cpu, "gpu": gpu})


def _three_task_graph_dict() -> dict:
    """Simple 3-task DAG: t1 -> t2 -> t3."""
    return {
        "name": "three-task",
        "source": "hand-worked",
        "tasks": [
            {
                "id": "t1",
                "op": "prep",
                "flops": 1e8,
                "cost_ms": {"cpu": 2.0, "gpu": 1.0},
                "input_bytes": 60_000_000,  # 5.0 ms copy to GPU at 12 GB/s
                "output_bytes": 12_000_000,  # 1.0 ms copy between CPU & GPU
                "deps": [],
                "measure": "spec",
            },
            {
                "id": "t2",
                "op": "matmul",
                "flops": 1e10,
                "cost_ms": {"cpu": 40.0, "gpu": 2.0},
                "input_bytes": 12_000_000,
                "output_bytes": 12_000_000,
                "deps": ["t1"],
                "measure": "spec",
            },
            {
                "id": "t3",
                "op": "post",
                "flops": 1e8,
                "cost_ms": {"cpu": 1.5, "gpu": 1.0},
                "input_bytes": 12_000_000,
                "output_bytes": 1_000_000,
                "deps": ["t2"],
                "measure": "spec",
            },
        ],
    }


def _five_task_diamond_dict() -> dict:
    """5-task diamond DAG: t0 -> (t1, t2, t3) -> t4."""
    return {
        "name": "five-task",
        "source": "hand-worked",
        "tasks": [
            {
                "id": "t0",
                "op": "stem",
                "flops": 1e8,
                "cost_ms": {"cpu": 3.0, "gpu": 1.0},
                "input_bytes": 12_000_000,
                "output_bytes": 12_000_000,
                "deps": [],
                "measure": "spec",
            },
            {
                "id": "t1",
                "op": "branch_a",
                "flops": 5e9,
                "cost_ms": {"cpu": 30.0, "gpu": 2.0},
                "input_bytes": 12_000_000,
                "output_bytes": 6_000_000,
                "deps": ["t0"],
                "measure": "spec",
            },
            {
                "id": "t2",
                "op": "branch_b",
                "flops": 5e9,
                "cost_ms": {"cpu": 25.0, "gpu": 2.0},
                "input_bytes": 12_000_000,
                "output_bytes": 6_000_000,
                "deps": ["t0"],
                "measure": "spec",
            },
            {
                "id": "t3",
                "op": "branch_c",
                "flops": 1e8,
                "cost_ms": {"cpu": 1.5, "gpu": 0.8},
                "input_bytes": 12_000_000,
                "output_bytes": 6_000_000,
                "deps": ["t0"],
                "measure": "spec",
            },
            {
                "id": "t4",
                "op": "join",
                "flops": 2e8,
                "cost_ms": {"cpu": 4.0, "gpu": 1.0},
                "input_bytes": 18_000_000,
                "output_bytes": 4_000_000,
                "deps": ["t1", "t2", "t3"],
                "measure": "spec",
            },
        ],
    }


def test_graph_validation_rejects_cycles_missing_deps_and_nonpositive_costs():
    # Cycle
    with pytest.raises(ValueError, match="cycle"):
        validate_graph(
            {
                "name": "cyclic",
                "tasks": [
                    {
                        "id": "a",
                        "flops": 100,
                        "cost_ms": {"cpu": 1.0},
                        "input_bytes": 100,
                        "output_bytes": 100,
                        "deps": ["b"],
                    },
                    {
                        "id": "b",
                        "flops": 100,
                        "cost_ms": {"cpu": 1.0},
                        "input_bytes": 100,
                        "output_bytes": 100,
                        "deps": ["a"],
                    },
                ],
            }
        )

    # Missing dependency
    with pytest.raises(ValueError, match="unknown task"):
        validate_graph(
            {
                "name": "missing-dep",
                "tasks": [
                    {
                        "id": "a",
                        "flops": 100,
                        "cost_ms": {"cpu": 1.0},
                        "input_bytes": 100,
                        "output_bytes": 100,
                        "deps": ["nonexistent"],
                    }
                ],
            }
        )

    # Non-positive cost
    with pytest.raises(ValueError, match="positive"):
        validate_graph(
            {
                "name": "bad-cost",
                "tasks": [
                    {
                        "id": "a",
                        "flops": 100,
                        "cost_ms": {"cpu": 0.0},
                        "input_bytes": 100,
                        "output_bytes": 100,
                        "deps": [],
                    }
                ],
            }
        )


def test_cost_function_64mb_at_12gbps():
    prof = _two_device_profile()
    t_ms = copy_time_ms(64_000_000, prof.get("cpu"), prof.get("gpu"))
    assert t_ms == pytest.approx(5.3333, abs=0.01)
    assert copy_time_ms(64_000_000, prof.get("cpu"), prof.get("cpu")) == 0.0


def test_scheduler_on_hand_worked_3task_graph():
    prof = _two_device_profile()
    graph = validate_graph(_three_task_graph_dict())
    plan = schedule_ours(graph, prof)

    # t1 on CPU (2.0 ms vs 5.0+1.0=6.0 ms on GPU)
    # t2 on GPU (2.0 + 1.0 + 2.0 = 5.0 ms vs 2.0 + 40.0 = 42.0 ms on CPU)
    # t3 on GPU (5.0 + 1.0 = 6.0 ms vs 5.0 + 1.0 + 1.5 = 7.5 ms on CPU)
    assert plan.assignments["t1"] == "cpu"
    assert plan.assignments["t2"] == "gpu"
    assert plan.assignments["t3"] == "gpu"
    assert plan.predicted_makespan_ms == pytest.approx(6.0, abs=1e-6)


def test_baselines_fixed_devices():
    prof = _two_device_profile()
    graph = validate_graph(_three_task_graph_dict())
    cpu_plan = schedule_fixed_cpu(graph, prof)
    gpu_plan = schedule_fixed_gpu(graph, prof)
    assert set(cpu_plan.assignments.values()) == {"cpu"}
    assert set(gpu_plan.assignments.values()) == {"gpu"}


@pytest.mark.parametrize("graph_dict", [_three_task_graph_dict(), _five_task_diamond_dict()])
@pytest.mark.parametrize(
    "policy_fn",
    [schedule_fixed_cpu, schedule_fixed_gpu, schedule_round_robin, schedule_heft, schedule_ours],
)
def test_simulator_consistency_with_scheduler(graph_dict, policy_fn):
    """FR-14: Simulator makespan equals scheduler predicted makespan on simple graphs."""
    prof = _two_device_profile()
    graph = validate_graph(graph_dict)
    plan = policy_fn(graph, prof)
    sim = run_simulation(plan, graph, prof)
    assert sim.makespan_ms == pytest.approx(plan.predicted_makespan_ms, abs=1e-6)


def test_fallback_skips_unavailable_and_reassigns_midrun():
    prof = _two_device_profile()
    graph = validate_graph(_five_task_diamond_dict())

    # Unavailable GPU upfront
    no_gpu = prof.with_scenario(unavailable_devices={"gpu"})
    plan = schedule_ours(graph, no_gpu)
    assert set(plan.assignments.values()) == {"cpu"}
    sim = run_simulation(plan, graph, no_gpu)
    assert len([e for e in sim.events if e.event_type == "compute"]) == 5

    # Mid-run GPU failure
    initial = schedule_ours(graph, prof)
    fb = reschedule_on_failure(initial, graph, prof, failed_device_id="gpu", fail_time_ms=2.5)
    for tid in fb.order:
        if fb.predicted_start_ms[tid] >= 2.5:
            assert fb.assignments[tid] == "cpu"
    fb_sim = run_simulation(fb, graph, prof)
    assert len([e for e in fb_sim.events if e.event_type == "compute"]) == 5


def test_sensitivity_halving_bandwidth_never_reduces_transfer_overhead():
    prof = load_devices("data/specs/devices.json")
    graph = validate_graph(_three_task_graph_dict())
    plan_1x = schedule_fixed_gpu(graph, prof)
    sim_1x = run_simulation(plan_1x, graph, prof)
    m_1x = compute_metrics(sim_1x, len(graph.tasks))

    prof_half = prof.with_scenario(bandwidth_scale=0.5)
    plan_half = schedule_fixed_gpu(graph, prof_half)
    sim_half = run_simulation(plan_half, graph, prof_half)
    m_half = compute_metrics(sim_half, len(graph.tasks))

    assert m_half["total_transfer_ms"] >= m_1x["total_transfer_ms"]
    assert m_half["transfer_overhead_pct"] >= m_1x["transfer_overhead_pct"]
