"""Baseline scheduling policies: fixed CPU, fixed GPU, round-robin, and standard HEFT."""

from __future__ import annotations

from src.devices import Device, DeviceProfile
from src.graph import TaskGraph
from src.scheduler import (
    SchedulePlan,
    _evaluate_task_on_device,
    compute_upward_ranks,
)


def _plan_from_fixed_assignments(
    policy: str,
    assignments: dict[str, str],
    order: list[str],
    graph: TaskGraph,
    profile: DeviceProfile,
    initial_device_id: str = "cpu",
    pageable: bool = False,
    ranks: dict[str, float] | None = None,
) -> SchedulePlan:
    """Compute predicted start/finish times for a given task order and device mapping."""
    predicted_start_ms: dict[str, float] = {}
    predicted_finish_ms: dict[str, float] = {}
    device_free_ms = {d.id: 0.0 for d in profile.devices.values()}
    link_free_ms: dict[tuple[str, str], float] = {}

    for tid in order:
        dev = profile.get(assignments[tid])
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
        predicted_start_ms[tid] = start_ms
        predicted_finish_ms[tid] = finish_ms
        device_free_ms[dev.id] = finish_ms
        for link_key, xfer_end in link_updates:
            link_free_ms[link_key] = max(link_free_ms.get(link_key, 0.0), xfer_end)

    makespan = max(predicted_finish_ms.values()) if predicted_finish_ms else 0.0
    return SchedulePlan(
        policy=policy,
        assignments=assignments,
        order=order,
        predicted_start_ms=predicted_start_ms,
        predicted_finish_ms=predicted_finish_ms,
        predicted_makespan_ms=makespan,
        ranks=ranks or {},
    )


def schedule_fixed_device(
    graph: TaskGraph,
    profile: DeviceProfile,
    device_id: str,
    policy_name: str | None = None,
) -> SchedulePlan:
    """Place every task on a single fixed device (with fallback if unavailable)."""
    avail_ids = {d.id for d in profile.available_devices()}
    target_id = device_id
    if target_id not in avail_ids:
        if not avail_ids:
            raise RuntimeError("No available devices")
        target_id = sorted(avail_ids)[0]

    order = graph.topological_order()
    assignments = {tid: target_id for tid in order}
    return _plan_from_fixed_assignments(
        policy=policy_name or f"fixed_{device_id}",
        assignments=assignments,
        order=order,
        graph=graph,
        profile=profile,
    )


def schedule_fixed_cpu(graph: TaskGraph, profile: DeviceProfile) -> SchedulePlan:
    return schedule_fixed_device(graph, profile, "cpu", policy_name="fixed_cpu")


def schedule_fixed_gpu(graph: TaskGraph, profile: DeviceProfile) -> SchedulePlan:
    return schedule_fixed_device(graph, profile, "gpu", policy_name="fixed_gpu")


def schedule_round_robin(graph: TaskGraph, profile: DeviceProfile) -> SchedulePlan:
    """Alternate tasks across available devices in topological order."""
    avail_devs = profile.available_devices()
    if not avail_devs:
        raise RuntimeError("No available devices for round-robin")
    order = graph.topological_order()
    assignments = {
        tid: avail_devs[idx % len(avail_devs)].id for idx, tid in enumerate(order)
    }
    return _plan_from_fixed_assignments(
        policy="round_robin",
        assignments=assignments,
        order=order,
        graph=graph,
        profile=profile,
    )


def schedule_heft(
    graph: TaskGraph,
    profile: DeviceProfile,
    initial_device_id: str = "cpu",
    pageable: bool = False,
) -> SchedulePlan:
    """Standard HEFT baseline (Topcuoglu et al., 2002) without link-contention awareness."""
    avail_devs = profile.available_devices()
    if not avail_devs:
        raise RuntimeError("No available devices for HEFT")

    ranks = compute_upward_ranks(graph, profile, available_only=True, pageable=pageable)
    topo_idx = {tid: idx for idx, tid in enumerate(graph.topological_order())}
    order = sorted(graph.tasks.keys(), key=lambda tid: (-ranks[tid], topo_idx[tid]))

    assignments: dict[str, str] = {}
    predicted_finish_ms: dict[str, float] = {}
    device_free_ms = {d.id: 0.0 for d in avail_devs}

    for tid in order:
        best_dev: Device | None = None
        best_finish = float("inf")
        for dev in avail_devs:
            _, finish_ms, _ = _evaluate_task_on_device(
                tid,
                dev,
                assignments,
                predicted_finish_ms,
                device_free_ms,
                {},
                graph,
                profile,
                initial_device_id,
                pageable,
                account_link_contention=False,
            )
            if finish_ms < best_finish:
                best_finish = finish_ms
                best_dev = dev

        assert best_dev is not None
        assignments[tid] = best_dev.id
        predicted_finish_ms[tid] = best_finish
        device_free_ms[best_dev.id] = best_finish

    # Re-evaluate actual predicted timeline with link contention for fair comparison
    return _plan_from_fixed_assignments(
        policy="heft",
        assignments=assignments,
        order=order,
        graph=graph,
        profile=profile,
        initial_device_id=initial_device_id,
        pageable=pageable,
        ranks=ranks,
    )
