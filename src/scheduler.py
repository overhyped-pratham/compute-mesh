"""ComputeMesh scheduler: HEFT-style list scheduling with explicit copy costs and fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from src.costs import compute_time_ms, copy_time_ms, required_transfers
from src.devices import Device, DeviceProfile
from src.graph import TaskGraph


@dataclass
class SchedulePlan:
    """Placement and predicted timeline produced by a scheduling policy."""

    policy: str
    assignments: dict[str, str]
    order: list[str]
    predicted_start_ms: dict[str, float]
    predicted_finish_ms: dict[str, float]
    predicted_makespan_ms: float
    ranks: dict[str, float] = field(default_factory=dict)


PolicyFn = Callable[[TaskGraph, DeviceProfile], SchedulePlan]


def compute_upward_ranks(
    graph: TaskGraph,
    profile: DeviceProfile,
    available_only: bool = True,
    pageable: bool = False,
) -> dict[str, float]:
    """Compute HEFT upward rank for every task in reverse topological order."""
    devs = profile.available_devices() if available_only else list(profile.devices.values())
    if not devs:
        raise RuntimeError("No devices available to compute upward ranks")

    ranks: dict[str, float] = {}
    for tid in reversed(graph.topological_order()):
        task = graph.tasks[tid]
        avg_compute = sum(compute_time_ms(task, d) for d in devs) / len(devs)

        succs = graph.successors(tid)
        if not succs:
            ranks[tid] = avg_compute
            continue

        max_succ = 0.0
        for sid in succs:
            # Average copy cost across all ordered pairs of available devices
            if len(devs) <= 1:
                avg_copy = 0.0
            else:
                pair_costs = [
                    copy_time_ms(task.output_bytes, d_src, d_dst, pageable=pageable)
                    for d_src in devs
                    for d_dst in devs
                    if d_src.id != d_dst.id
                ]
                avg_copy = sum(pair_costs) / len(devs) ** 2
            max_succ = max(max_succ, avg_copy + ranks[sid])

        ranks[tid] = avg_compute + max_succ
    return ranks


def _evaluate_task_on_device(
    task_id: str,
    dev: Device,
    assignments: dict[str, str],
    predicted_finish_ms: dict[str, float],
    device_free_ms: dict[str, float],
    link_free_ms: dict[tuple[str, str], float],
    graph: TaskGraph,
    profile: DeviceProfile,
    initial_device_id: str,
    pageable: bool,
    account_link_contention: bool,
) -> tuple[float, float, list[tuple[tuple[str, str], float]]]:
    """Return (start_ms, finish_ms, link_updates) for placing `task_id` on `dev`."""
    task = graph.tasks[task_id]
    transfers = required_transfers(
        task,
        dev,
        assignments,
        graph,
        profile,
        initial_device_id=initial_device_id,
        pageable=pageable,
    )

    inputs_ready = 0.0
    for dep_id in task.deps:
        if assignments[dep_id] == dev.id:
            inputs_ready = max(inputs_ready, predicted_finish_ms[dep_id])

    temp_link_free = dict(link_free_ms)
    link_updates: list[tuple[tuple[str, str], float]] = []
    for xfer in transfers:
        ready_at_src = 0.0 if xfer.src_task_id is None else predicted_finish_ms[xfer.src_task_id]
        link_key = (xfer.src_device_id, xfer.dst_device_id)
        if account_link_contention:
            xfer_start = max(ready_at_src, temp_link_free.get(link_key, 0.0))
        else:
            xfer_start = ready_at_src
        xfer_end = xfer_start + xfer.duration_ms
        temp_link_free[link_key] = xfer_end
        link_updates.append((link_key, xfer_end))
        inputs_ready = max(inputs_ready, xfer_end)

    start_ms = max(device_free_ms[dev.id], inputs_ready)
    finish_ms = start_ms + compute_time_ms(task, dev)
    return start_ms, finish_ms, link_updates


def schedule_ours(
    graph: TaskGraph,
    profile: DeviceProfile,
    initial_device_id: str = "cpu",
    pageable: bool = False,
) -> SchedulePlan:
    """ComputeMesh scheduler: upward-rank ordering + link-aware EFT placement with fallback."""
    avail_devs = profile.available_devices()
    if not avail_devs:
        raise RuntimeError("No available devices for scheduling")

    ranks = compute_upward_ranks(graph, profile, available_only=True, pageable=pageable)
    # Sort by decreasing rank; tie-break by topological order for determinism
    topo_idx = {tid: idx for idx, tid in enumerate(graph.topological_order())}
    order = sorted(graph.tasks.keys(), key=lambda tid: (-ranks[tid], topo_idx[tid]))

    assignments: dict[str, str] = {}
    predicted_start_ms: dict[str, float] = {}
    predicted_finish_ms: dict[str, float] = {}
    device_free_ms = {d.id: 0.0 for d in avail_devs}
    link_free_ms: dict[tuple[str, str], float] = {}

    for tid in order:
        best_dev: Device | None = None
        best_start = 0.0
        best_finish = float("inf")
        best_links: list[tuple[tuple[str, str], float]] = []

        for dev in avail_devs:
            start_ms, finish_ms, link_updates = _evaluate_task_on_device(
                tid,
                dev,
                assignments,
                predicted_finish_ms,
                device_free_ms,
                link_free_ms,
                graph,
                profile,
                initial_device_id,
                pageable,
                account_link_contention=True,
            )
            if finish_ms < best_finish:
                best_finish = finish_ms
                best_start = start_ms
                best_dev = dev
                best_links = link_updates

        assert best_dev is not None
        assignments[tid] = best_dev.id
        predicted_start_ms[tid] = best_start
        predicted_finish_ms[tid] = best_finish
        device_free_ms[best_dev.id] = best_finish
        for link_key, xfer_end in best_links:
            link_free_ms[link_key] = max(link_free_ms.get(link_key, 0.0), xfer_end)

    makespan = max(predicted_finish_ms.values()) if predicted_finish_ms else 0.0
    return SchedulePlan(
        policy="ours",
        assignments=assignments,
        order=order,
        predicted_start_ms=predicted_start_ms,
        predicted_finish_ms=predicted_finish_ms,
        predicted_makespan_ms=makespan,
        ranks=ranks,
    )


def reschedule_on_failure(
    plan: SchedulePlan,
    graph: TaskGraph,
    profile: DeviceProfile,
    failed_device_id: str,
    fail_time_ms: float,
    initial_device_id: str = "cpu",
    pageable: bool = False,
) -> SchedulePlan:
    """Fallback scheduler (FR-10): when `failed_device_id` fails at `fail_time_ms`,
    keep tasks already started/finished on other devices (and tasks finished before fail_time_ms),
    and re-rank & reassign all remaining or failed-device queued tasks onto surviving devices.
    """
    surviving_profile = profile.with_scenario(unavailable_devices={failed_device_id})
    surviving_devs = surviving_profile.available_devices()
    if not surviving_devs:
        raise RuntimeError(f"All devices failed after losing '{failed_device_id}'")

    ranks = compute_upward_ranks(
        graph, surviving_profile, available_only=True, pageable=pageable
    )

    completed_tasks: set[str] = set()
    for tid in plan.order:
        dev_id = plan.assignments[tid]
        fin = plan.predicted_finish_ms[tid]
        if dev_id != failed_device_id and plan.predicted_start_ms[tid] < fail_time_ms:
            completed_tasks.add(tid)
        elif dev_id == failed_device_id and fin <= fail_time_ms:
            completed_tasks.add(tid)

    assignments: dict[str, str] = {}
    predicted_start_ms: dict[str, float] = {}
    predicted_finish_ms: dict[str, float] = {}
    device_free_ms = {d.id: 0.0 for d in surviving_devs}
    link_free_ms: dict[tuple[str, str], float] = {}

    for tid in plan.order:
        if tid in completed_tasks:
            dev_id = plan.assignments[tid]
            assignments[tid] = dev_id
            predicted_start_ms[tid] = plan.predicted_start_ms[tid]
            predicted_finish_ms[tid] = plan.predicted_finish_ms[tid]
            if dev_id in device_free_ms:
                device_free_ms[dev_id] = max(device_free_ms[dev_id], predicted_finish_ms[tid])

    for dev_id in device_free_ms:
        device_free_ms[dev_id] = max(device_free_ms[dev_id], fail_time_ms)

    topo_idx = {tid: idx for idx, tid in enumerate(graph.topological_order())}
    remaining = [tid for tid in graph.tasks if tid not in completed_tasks]
    remaining.sort(key=lambda tid: (-ranks[tid], topo_idx[tid]))

    for tid in remaining:
        best_dev: Device | None = None
        best_start = 0.0
        best_finish = float("inf")
        best_links: list[tuple[tuple[str, str], float]] = []

        for dev in surviving_devs:
            start_ms, finish_ms, link_updates = _evaluate_task_on_device(
                tid,
                dev,
                assignments,
                predicted_finish_ms,
                device_free_ms,
                link_free_ms,
                graph,
                surviving_profile,
                initial_device_id,
                pageable,
                account_link_contention=True,
            )
            start_ms = max(start_ms, fail_time_ms)
            finish_ms = start_ms + compute_time_ms(graph.tasks[tid], dev)
            if finish_ms < best_finish:
                best_finish = finish_ms
                best_start = start_ms
                best_dev = dev
                best_links = link_updates

        assert best_dev is not None
        assignments[tid] = best_dev.id
        predicted_start_ms[tid] = best_start
        predicted_finish_ms[tid] = best_finish
        device_free_ms[best_dev.id] = best_finish
        for link_key, xfer_end in best_links:
            link_free_ms[link_key] = max(link_free_ms.get(link_key, 0.0), xfer_end)

    new_order = [tid for tid in plan.order if tid in completed_tasks] + remaining
    makespan = max(predicted_finish_ms.values()) if predicted_finish_ms else 0.0
    return SchedulePlan(
        policy=f"{plan.policy}_fallback",
        assignments=assignments,
        order=new_order,
        predicted_start_ms=predicted_start_ms,
        predicted_finish_ms=predicted_finish_ms,
        predicted_makespan_ms=makespan,
        ranks=ranks,
    )


def run_scheduler(
    policy_fn: PolicyFn,
    graph: TaskGraph,
    profile: DeviceProfile,
) -> SchedulePlan:
    """Swappable scheduler entry point (Section 8.3.4)."""
    return policy_fn(graph, profile)
