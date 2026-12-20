/**
 * Single shared cost model used by both scheduler and simulator (from src/costs.py).
 */
import type { Device, DeviceProfile } from './devices';
import type { TaskGraph, TaskNode } from './graph';

export interface TransferSpec {
  readonly srcTaskId: string | null; // null indicates initial host/input data
  readonly srcDeviceId: string;
  readonly dstDeviceId: string;
  readonly numBytes: number;
  readonly durationMs: number;
}

export function computeTimeMs(task: TaskNode, device: Device): number {
  const base = task.costMs[device.deviceType];
  if (base === undefined) {
    throw new Error(
      `Task '${task.id}' has no cost entry for device type '${device.deviceType}'`,
    );
  }
  return base / device.computeSpeedFactor;
}

export function copyTimeMs(
  numBytes: number,
  srcDevice: Device,
  dstDevice: Device,
  pageable = false,
): number {
  if (numBytes < 0) {
    throw new Error(`num_bytes must be non-negative, got ${numBytes}`);
  }
  if (srcDevice.id === dstDevice.id || numBytes === 0) {
    return 0.0;
  }

  const key = pageable ? `${dstDevice.id}_pageable` : dstDevice.id;
  let bwGbps = srcDevice.bandwidthGbps[key];
  if (bwGbps === undefined && pageable) {
    bwGbps = srcDevice.bandwidthGbps[dstDevice.id];
  }
  if (bwGbps === undefined || bwGbps <= 0) {
    throw new Error(
      `No positive bandwidth defined from '${srcDevice.id}' to '${dstDevice.id}'`,
    );
  }
  return (numBytes / (bwGbps * 1e9)) * 1000.0;
}

export function requiredTransfers(
  task: TaskNode,
  dstDevice: Device,
  producerDevices: Readonly<Record<string, string>>,
  graph: TaskGraph,
  profile: DeviceProfile,
  initialDeviceId = 'cpu',
  pageable = false,
): TransferSpec[] {
  const transfers: TransferSpec[] = [];
  if (task.deps.length === 0) {
    if (dstDevice.id !== initialDeviceId) {
      const srcDev = profile.get(initialDeviceId);
      const dur = copyTimeMs(task.inputBytes, srcDev, dstDevice, pageable);
      transfers.push({
        srcTaskId: null,
        srcDeviceId: srcDev.id,
        dstDeviceId: dstDevice.id,
        numBytes: task.inputBytes,
        durationMs: dur,
      });
    }
    return transfers;
  }

  for (const depId of task.deps) {
    const srcDevId = producerDevices[depId];
    if (srcDevId !== dstDevice.id) {
      const srcDev = profile.get(srcDevId);
      const nbytes = graph.tasks[depId].outputBytes;
      const dur = copyTimeMs(nbytes, srcDev, dstDevice, pageable);
      transfers.push({
        srcTaskId: depId,
        srcDeviceId: srcDevId,
        dstDeviceId: dstDevice.id,
        numBytes: nbytes,
        durationMs: dur,
      });
    }
  }
  return transfers;
}

export function totalTaskCostMs(
  task: TaskNode,
  dstDevice: Device,
  producerDevices: Readonly<Record<string, string>>,
  graph: TaskGraph,
  profile: DeviceProfile,
  initialDeviceId = 'cpu',
  pageable = false,
): number {
  const comp = computeTimeMs(task, dstDevice);
  const xfer = requiredTransfers(
    task,
    dstDevice,
    producerDevices,
    graph,
    profile,
    initialDeviceId,
    pageable,
  ).reduce((acc, t) => acc + t.durationMs, 0);
  return comp + xfer;
}
