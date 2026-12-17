"""Single shared cost model used by both scheduler and simulator."""

from __future__ import annotations

from dataclasses import dataclass

from src.devices import Device, DeviceProfile
from src.graph import TaskGraph, TaskNode


@dataclass(frozen=True)
class TransferSpec:
    """Describes a single data transfer required before a task can start."""

    src_task_id: str | None  # None indicates initial host/input data
    src_device_id: str
    dst_device_id: str
    num_bytes: int
    duration_ms: float


def compute_time_ms(task: TaskNode, device: Device) -> float:
    """Compute execution time (ms) of a task on a given device."""
    if device.device_type not in task.cost_ms:
        raise ValueError(
            f"Task '{task.id}' has no cost entry for device type '{device.device_type}'"
        )
    return task.cost_ms[device.device_type] / device.compute_speed_factor


def copy_time_ms(
    num_bytes: int,
    src_device: Device,
    dst_device: Device,
    pageable: bool = False,
) -> float:
    """Compute data transfer time (ms) between two devices.

    Uses SI GB/s (1e9 bytes/s): 64 MB at 12 GB/s = 5.333 ms.
    Returns 0.0 when source and destination are the same device.
    """
    if num_bytes < 0:
        raise ValueError(f"num_bytes must be non-negative, got {num_bytes}")
    if src_device.id == dst_device.id or num_bytes == 0:
        return 0.0

    key = f"{dst_device.id}_pageable" if pageable else dst_device.id
    bw_gbps = src_device.bandwidth_gbps.get(key)
    if bw_gbps is None and pageable:
        bw_gbps = src_device.bandwidth_gbps.get(dst_device.id)
    if bw_gbps is None or bw_gbps <= 0:
        raise ValueError(
            f"No positive bandwidth defined from '{src_device.id}' to '{dst_device.id}'"
        )
    return (num_bytes / (bw_gbps * 1e9)) * 1000.0


def required_transfers(
    task: TaskNode,
    dst_device: Device,
    producer_devices: dict[str, str],
    graph: TaskGraph,
    profile: DeviceProfile,
    initial_device_id: str = "cpu",
    pageable: bool = False,
) -> list[TransferSpec]:
    """Return all cross-device transfers needed for `task` to run on `dst_device`."""
    transfers: list[TransferSpec] = []
    if not task.deps:
        if dst_device.id != initial_device_id:
            src_dev = profile.get(initial_device_id)
            dur = copy_time_ms(task.input_bytes, src_dev, dst_device, pageable=pageable)
            transfers.append(
                TransferSpec(
                    src_task_id=None,
                    src_device_id=src_dev.id,
                    dst_device_id=dst_device.id,
                    num_bytes=task.input_bytes,
                    duration_ms=dur,
                )
            )
        return transfers

    for dep_id in task.deps:
        src_dev_id = producer_devices[dep_id]
        if src_dev_id != dst_device.id:
            src_dev = profile.get(src_dev_id)
            nbytes = graph.tasks[dep_id].output_bytes
            dur = copy_time_ms(nbytes, src_dev, dst_device, pageable=pageable)
            transfers.append(
                TransferSpec(
                    src_task_id=dep_id,
                    src_device_id=src_dev_id,
                    dst_device_id=dst_device.id,
                    num_bytes=nbytes,
                    duration_ms=dur,
                )
            )
    return transfers


def total_task_cost_ms(
    task: TaskNode,
    dst_device: Device,
    producer_devices: dict[str, str],
    graph: TaskGraph,
    profile: DeviceProfile,
    initial_device_id: str = "cpu",
    pageable: bool = False,
) -> float:
    """Compute time + sum of copy times for `task` on `dst_device` (FR-4)."""
    comp = compute_time_ms(task, dst_device)
    xfer = sum(
        t.duration_ms
        for t in required_transfers(
            task,
            dst_device,
            producer_devices,
            graph,
            profile,
            initial_device_id=initial_device_id,
            pageable=pageable,
        )
    )
    return comp + xfer
