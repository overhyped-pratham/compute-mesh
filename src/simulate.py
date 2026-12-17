"""SimPy discrete-event simulator for ComputeMesh."""

from __future__ import annotations

from dataclasses import dataclass

import simpy

from src.costs import compute_time_ms, required_transfers
from src.devices import DeviceProfile
from src.graph import TaskGraph
from src.scheduler import SchedulePlan


@dataclass(frozen=True)
class TimelineEvent:
    """Single compute or data-transfer event recorded by the simulator."""

    event_type: str  # "compute" or "transfer"
    task_id: str
    device_id: str
    src_device_id: str
    dst_device_id: str
    start_ms: float
    end_ms: float
    duration_ms: float
    num_bytes: int


@dataclass
class SimulationResult:
    """Output of running a SchedulePlan through the SimPy simulator."""

    policy: str
    graph_name: str
    profile_name: str
    events: list[TimelineEvent]
    makespan_ms: float
    predicted_makespan_ms: float


def run_simulation(
    plan: SchedulePlan,
    graph: TaskGraph,
    profile: DeviceProfile,
    initial_device_id: str = "cpu",
    pageable: bool = False,
) -> SimulationResult:
    """Execute a SchedulePlan in SimPy, modelling device queues and link contention."""
    env = simpy.Environment()
    device_res = {d_id: simpy.Resource(env, capacity=1) for d_id in profile.devices}
    link_res: dict[tuple[str, str], simpy.Resource] = {}
    task_done = {tid: env.event() for tid in graph.tasks}
    events: list[TimelineEvent] = []

    # Track per-device ordering from plan.order so device queues match placement order
    prev_on_device: dict[str, str | None] = {d_id: None for d_id in profile.devices}
    device_prev_task: dict[str, str | None] = {}
    for tid in plan.order:
        dev_id = plan.assignments[tid]
        device_prev_task[tid] = prev_on_device[dev_id]
        prev_on_device[dev_id] = tid

    def _get_link(src_id: str, dst_id: str) -> simpy.Resource:
        key = (src_id, dst_id)
        if key not in link_res:
            link_res[key] = simpy.Resource(env, capacity=1)
        return link_res[key]

    def _run_transfer(
        task_id: str,
        src_task_id: str | None,
        src_dev_id: str,
        dst_dev_id: str,
        num_bytes: int,
        duration_ms: float,
    ):
        if src_task_id is not None:
            yield task_done[src_task_id]
        if duration_ms <= 0:
            return
        res = _get_link(src_dev_id, dst_dev_id)
        with res.request() as req:
            yield req
            start = env.now
            yield env.timeout(duration_ms)
            end = env.now
            events.append(
                TimelineEvent(
                    event_type="transfer",
                    task_id=task_id,
                    device_id=f"{src_dev_id}->{dst_dev_id}",
                    src_device_id=src_dev_id,
                    dst_device_id=dst_dev_id,
                    start_ms=start,
                    end_ms=end,
                    duration_ms=duration_ms,
                    num_bytes=num_bytes,
                )
            )

    def _run_task(tid: str):
        task = graph.tasks[tid]
        dev_id = plan.assignments[tid]
        dev = profile.get(dev_id)

        # Start each cross-device copy as soon as its producer finishes (Sec 8.5)
        transfers = required_transfers(
            task,
            dev,
            plan.assignments,
            graph,
            profile,
            initial_device_id=initial_device_id,
            pageable=pageable,
        )
        xfer_procs = [
            env.process(
                _run_transfer(
                    tid,
                    xfer.src_task_id,
                    xfer.src_device_id,
                    xfer.dst_device_id,
                    xfer.num_bytes,
                    xfer.duration_ms,
                )
            )
            for xfer in transfers
        ]

        wait_events = [task_done[dep] for dep in task.deps] + xfer_procs
        if wait_events:
            yield env.all_of(wait_events)

        # Respect device placement order
        prev_tid = device_prev_task[tid]
        if prev_tid is not None:
            yield task_done[prev_tid]

        # Execute compute on device
        dur_ms = compute_time_ms(task, dev)
        with device_res[dev_id].request() as req:
            yield req
            start = env.now
            yield env.timeout(dur_ms)
            end = env.now
            events.append(
                TimelineEvent(
                    event_type="compute",
                    task_id=tid,
                    device_id=dev_id,
                    src_device_id=dev_id,
                    dst_device_id=dev_id,
                    start_ms=start,
                    end_ms=end,
                    duration_ms=dur_ms,
                    num_bytes=0,
                )
            )

        task_done[tid].succeed()

    for tid in plan.order:
        env.process(_run_task(tid))

    env.run()

    makespan_ms = max((e.end_ms for e in events), default=0.0)
    return SimulationResult(
        policy=plan.policy,
        graph_name=graph.name,
        profile_name=profile.profile_name,
        events=events,
        makespan_ms=makespan_ms,
        predicted_makespan_ms=plan.predicted_makespan_ms,
    )
