"""Device models and profile loader for ComputeMesh."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class Device:
    """Represents a compute device (e.g., CPU or GPU) with measured/spec properties."""

    id: str
    name: str
    device_type: str
    threads: int
    memory_bytes: int
    memory_bandwidth_gbps: float
    compute_speed_factor: float = 1.0
    available: bool = True
    bandwidth_gbps: dict[str, float] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.threads <= 0:
            raise ValueError(f"Device '{self.id}' threads must be positive, got {self.threads}")
        if self.memory_bytes <= 0:
            raise ValueError(f"Device '{self.id}' memory_bytes must be positive")
        if self.memory_bandwidth_gbps <= 0:
            raise ValueError(f"Device '{self.id}' memory_bandwidth_gbps must be positive")
        if self.compute_speed_factor <= 0:
            raise ValueError(f"Device '{self.id}' compute_speed_factor must be positive")


@dataclass
class DeviceProfile:
    """Collection of devices and interconnect bandwidths."""

    profile_name: str
    description: str
    devices: dict[str, Device]

    def get(self, device_id: str) -> Device:
        if device_id not in self.devices:
            raise KeyError(f"Unknown device '{device_id}'")
        return self.devices[device_id]

    def available_devices(self) -> list[Device]:
        return [d for d in self.devices.values() if d.available]

    def with_scenario(
        self,
        bandwidth_scale: float = 1.0,
        cpu_speed_scale: float = 1.0,
        unavailable_devices: set[str] | None = None,
        unified_memory: bool = False,
    ) -> DeviceProfile:
        """Return a modified copy of the profile for a scenario or sensitivity sweep."""
        if bandwidth_scale <= 0 or cpu_speed_scale <= 0:
            raise ValueError("Scale factors must be positive")
        unavailable = unavailable_devices or set()
        new_devices: dict[str, Device] = {}
        for dev_id, dev in self.devices.items():
            speed = dev.compute_speed_factor * (
                cpu_speed_scale if dev.device_type == "cpu" else 1.0
            )
            new_bw: dict[str, float] = {}
            for dst, bw in dev.bandwidth_gbps.items():
                if dst == dev_id:
                    new_bw[dst] = 0.0
                elif unified_memory:
                    # Unified memory model: near-zero copy cost (very high effective bandwidth)
                    new_bw[dst] = 10000.0
                else:
                    new_bw[dst] = bw * bandwidth_scale
            new_devices[dev_id] = replace(
                dev,
                compute_speed_factor=speed,
                available=dev.available and (dev_id not in unavailable),
                bandwidth_gbps=new_bw,
            )
        return DeviceProfile(
            profile_name=self.profile_name,
            description=self.description,
            devices=new_devices,
        )


def load_devices(path: str | Path) -> DeviceProfile:
    """Load a DeviceProfile from a JSON or CSV file."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        return _load_devices_json(p)
    if p.suffix.lower() == ".csv":
        return _load_devices_csv(p)
    raise ValueError(f"Unsupported device profile format: {p.suffix}")


def _load_devices_json(path: Path) -> DeviceProfile:
    raw = json.loads(path.read_text(encoding="utf-8"))
    devices: dict[str, Device] = {}
    for entry in raw["devices"]:
        dev = Device(
            id=entry["id"],
            name=entry["name"],
            device_type=entry["device_type"],
            threads=int(entry["threads"]),
            memory_bytes=int(entry["memory_bytes"]),
            memory_bandwidth_gbps=float(entry["memory_bandwidth_gbps"]),
            compute_speed_factor=float(entry.get("compute_speed_factor", 1.0)),
            available=bool(entry.get("available", True)),
            bandwidth_gbps={k: float(v) for k, v in entry.get("bandwidth_gbps", {}).items()},
            tags={k: str(v) for k, v in entry.get("tags", {}).items()},
        )
        devices[dev.id] = dev
    return DeviceProfile(
        profile_name=raw.get("profile_name", path.stem),
        description=raw.get("description", ""),
        devices=devices,
    )


def _load_devices_csv(path: Path) -> DeviceProfile:
    devices: dict[str, Device] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bw = json.loads(row["bandwidth_gbps"]) if row.get("bandwidth_gbps") else {}
            tags = json.loads(row["tags"]) if row.get("tags") else {}
            dev = Device(
                id=row["id"],
                name=row["name"],
                device_type=row["device_type"],
                threads=int(row["threads"]),
                memory_bytes=int(row["memory_bytes"]),
                memory_bandwidth_gbps=float(row["memory_bandwidth_gbps"]),
                compute_speed_factor=float(row.get("compute_speed_factor", 1.0)),
                available=str(row.get("available", "true")).lower() == "true",
                bandwidth_gbps={k: float(v) for k, v in bw.items()},
                tags={k: str(v) for k, v in tags.items()},
            )
            devices[dev.id] = dev
    return DeviceProfile(profile_name=path.stem, description=f"Loaded from {path.name}", devices=devices)
