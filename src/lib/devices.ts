/**
 * Device models and scenario modifiers ported faithfully from src/devices.py.
 */

export interface Device {
  readonly id: string;
  readonly name: string;
  readonly deviceType: string;
  readonly threads: number;
  readonly memoryBytes: number;
  readonly memoryBandwidthGbps: number;
  readonly computeSpeedFactor: number;
  readonly available: boolean;
  readonly bandwidthGbps: Readonly<Record<string, number>>;
  readonly tags: Readonly<Record<string, string>>;
}

export interface ScenarioOptions {
  bandwidthScale?: number;
  cpuSpeedScale?: number;
  unavailableDevices?: ReadonlySet<string> | string[];
  unifiedMemory?: boolean;
}

export interface RawDeviceProfile {
  profile_name?: string;
  description?: string;
  devices: Array<{
    id: string;
    name: string;
    device_type: string;
    threads: number;
    memory_bytes: number;
    memory_bandwidth_gbps: number;
    compute_speed_factor?: number;
    available?: boolean;
    bandwidth_gbps?: Record<string, number>;
    tags?: Record<string, string>;
  }>;
}

export class DeviceProfile {
  readonly profileName: string;
  readonly description: string;
  readonly devices: Readonly<Record<string, Device>>;
  readonly deviceOrder: readonly string[];

  constructor(
    profileName: string,
    description: string,
    devices: Record<string, Device>,
    deviceOrder?: string[],
  ) {
    this.profileName = profileName;
    this.description = description;
    this.devices = devices;
    this.deviceOrder = deviceOrder ?? Object.keys(devices);
  }

  get(deviceId: string): Device {
    const dev = this.devices[deviceId];
    if (!dev) {
      throw new Error(`Unknown device '${deviceId}'`);
    }
    return dev;
  }

  availableDevices(): Device[] {
    return this.deviceOrder
      .map((id) => this.devices[id])
      .filter((d): d is Device => Boolean(d && d.available));
  }

  allDevices(): Device[] {
    return this.deviceOrder.map((id) => this.devices[id]);
  }

  withScenario(opts: ScenarioOptions = {}): DeviceProfile {
    const bandwidthScale = opts.bandwidthScale ?? 1.0;
    const cpuSpeedScale = opts.cpuSpeedScale ?? 1.0;
    const unifiedMemory = opts.unifiedMemory ?? false;
    const unavailable =
      opts.unavailableDevices instanceof Set
        ? opts.unavailableDevices
        : new Set(opts.unavailableDevices ?? []);

    if (bandwidthScale <= 0 || cpuSpeedScale <= 0) {
      throw new Error('Scale factors must be positive');
    }

    const newDevices: Record<string, Device> = {};
    for (const devId of this.deviceOrder) {
      const dev = this.devices[devId];
      const speed =
        dev.computeSpeedFactor * (dev.deviceType === 'cpu' ? cpuSpeedScale : 1.0);
      const newBw: Record<string, number> = {};
      for (const [dst, bw] of Object.entries(dev.bandwidthGbps)) {
        if (dst === devId) {
          newBw[dst] = 0.0;
        } else if (unifiedMemory) {
          newBw[dst] = 10000.0;
        } else {
          newBw[dst] = bw * bandwidthScale;
        }
      }
      newDevices[devId] = {
        ...dev,
        computeSpeedFactor: speed,
        available: dev.available && !unavailable.has(devId),
        bandwidthGbps: newBw,
      };
    }

    return new DeviceProfile(this.profileName, this.description, newDevices, [
      ...this.deviceOrder,
    ]);
  }
}

export function loadDevicesFromRaw(raw: RawDeviceProfile): DeviceProfile {
  if (!raw || !Array.isArray(raw.devices) || raw.devices.length === 0) {
    throw new Error('Device profile must contain at least one device');
  }
  const devices: Record<string, Device> = {};
  const order: string[] = [];

  for (const entry of raw.devices) {
    if (entry.threads <= 0) {
      throw new Error(`Device '${entry.id}' threads must be positive, got ${entry.threads}`);
    }
    if (entry.memory_bytes <= 0) {
      throw new Error(`Device '${entry.id}' memory_bytes must be positive`);
    }
    if (entry.memory_bandwidth_gbps <= 0) {
      throw new Error(`Device '${entry.id}' memory_bandwidth_gbps must be positive`);
    }
    const speedFactor = entry.compute_speed_factor ?? 1.0;
    if (speedFactor <= 0) {
      throw new Error(`Device '${entry.id}' compute_speed_factor must be positive`);
    }

    const dev: Device = {
      id: entry.id,
      name: entry.name,
      deviceType: entry.device_type,
      threads: entry.threads,
      memoryBytes: entry.memory_bytes,
      memoryBandwidthGbps: entry.memory_bandwidth_gbps,
      computeSpeedFactor: speedFactor,
      available: entry.available ?? true,
      bandwidthGbps: { ...(entry.bandwidth_gbps ?? {}) },
      tags: { ...(entry.tags ?? {}) },
    };
    devices[dev.id] = dev;
    order.push(dev.id);
  }

  return new DeviceProfile(
    raw.profile_name ?? 'custom',
    raw.description ?? '',
    devices,
    order,
  );
}
