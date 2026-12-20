/**
 * Baseline scheduling policies: fixed CPU, fixed GPU, round-robin, and standard HEFT.
 * Ported faithfully from src/baselines.py.
 */
import type { Device, DeviceProfile } from './devices';
import type { TaskGraph } from './graph';
import {
  computeUpwardRanks,
  evaluateTaskOnDevice,
  type SchedulePlan,
} from './scheduler';

function planFromFixedAssignments(
  policy: string,
  assignments: Record<string, string>,
  order: string[],
  graph: TaskGraph,
  profile: DeviceProfile,
  initialDeviceId = 'cpu',
  pageable = false,
  ranks: Record<string, number> = {},
): SchedulePlan {
  const predictedStartMs: Record<string, number> = {};
  const predictedFinishMs: Record<string, number> = {};
  const deviceFreeMs: Record<string, number> = {};
  for (const d of profile.allDevices()) {
    deviceFreeMs[d.id] = 0.0;
  }
  const linkFreeMs: Record<string, number> = {};

  for (const tid of order) {
    const dev = profile.get(assignments[tid]);
    const evalRes = evaluateTaskOnDevice(
      tid,
      dev,
      assignments,
      predictedFinishMs,
      deviceFreeMs,
      linkFreeMs,
      graph,
      profile,
      initialDeviceId,
      pageable,
      true,
    );
    predictedStartMs[tid] = evalRes.startMs;
    predictedFinishMs[tid] = evalRes.finishMs;
    deviceFreeMs[dev.id] = evalRes.finishMs;
    for (const [key, xferEnd] of evalRes.linkUpdates) {
      linkFreeMs[key] = Math.max(linkFreeMs[key] ?? 0.0, xferEnd);
    }
  }

  const finishVals = Object.values(predictedFinishMs);
  const makespan = finishVals.length > 0 ? Math.max(...finishVals) : 0.0;
  return {
    policy,
    assignments,
    order,
    predictedStartMs,
    predictedFinishMs,
    predictedMakespanMs: makespan,
    ranks,
  };
}

export function scheduleFixedDevice(
  graph: TaskGraph,
  profile: DeviceProfile,
  deviceId: string,
  policyName?: string,
  pageable = false,
): SchedulePlan {
  const availIds = profile.availableDevices().map((d) => d.id);
  if (availIds.length === 0) {
    throw new Error('No available devices');
  }
  const targetId = availIds.includes(deviceId) ? deviceId : [...availIds].sort()[0];
  const order = graph.topologicalOrder();
  const assignments: Record<string, string> = {};
  for (const tid of order) {
    assignments[tid] = targetId;
  }
  return planFromFixedAssignments(
    policyName ?? `fixed_${deviceId}`,
    assignments,
    order,
    graph,
    profile,
    'cpu',
    pageable,
  );
}

export function scheduleFixedCpu(
  graph: TaskGraph,
  profile: DeviceProfile,
  pageable = false,
): SchedulePlan {
  return scheduleFixedDevice(graph, profile, 'cpu', 'fixed_cpu', pageable);
}

export function scheduleFixedGpu(
  graph: TaskGraph,
  profile: DeviceProfile,
  pageable = false,
): SchedulePlan {
  return scheduleFixedDevice(graph, profile, 'gpu', 'fixed_gpu', pageable);
}

export function scheduleRoundRobin(
  graph: TaskGraph,
  profile: DeviceProfile,
  pageable = false,
): SchedulePlan {
  const availDevs = profile.availableDevices();
  if (availDevs.length === 0) {
    throw new Error('No available devices for round-robin');
  }
  const order = graph.topologicalOrder();
  const assignments: Record<string, string> = {};
  order.forEach((tid, idx) => {
    assignments[tid] = availDevs[idx % availDevs.length].id;
  });
  return planFromFixedAssignments(
    'round_robin',
    assignments,
    order,
    graph,
    profile,
    'cpu',
    pageable,
  );
}

export function scheduleHeft(
  graph: TaskGraph,
  profile: DeviceProfile,
  pageable = false,
  initialDeviceId = 'cpu',
): SchedulePlan {
  const availDevs = profile.availableDevices();
  if (availDevs.length === 0) {
    throw new Error('No available devices for HEFT');
  }

  const ranks = computeUpwardRanks(graph, profile, true, pageable);
  const topo = graph.topologicalOrder();
  const topoIdx: Record<string, number> = {};
  topo.forEach((tid, idx) => {
    topoIdx[tid] = idx;
  });
  const order = [...graph.ids].sort((a, b) => {
    if (ranks[b] !== ranks[a]) return ranks[b] - ranks[a];
    return topoIdx[a] - topoIdx[b];
  });

  const assignments: Record<string, string> = {};
  const predictedFinishMs: Record<string, number> = {};
  const deviceFreeMs: Record<string, number> = {};
  for (const d of availDevs) {
    deviceFreeMs[d.id] = 0.0;
  }

  for (const tid of order) {
    let bestDev: Device | null = null;
    let bestFinish = Number.POSITIVE_INFINITY;
    for (const dev of availDevs) {
      const evalRes = evaluateTaskOnDevice(
        tid,
        dev,
        assignments,
        predictedFinishMs,
        deviceFreeMs,
        {},
        graph,
        profile,
        initialDeviceId,
        pageable,
        false,
      );
      if (evalRes.finishMs < bestFinish) {
        bestFinish = evalRes.finishMs;
        bestDev = dev;
      }
    }
    if (!bestDev) {
      throw new Error(`Could not assign task '${tid}'`);
    }
    assignments[tid] = bestDev.id;
    predictedFinishMs[tid] = bestFinish;
    deviceFreeMs[bestDev.id] = bestFinish;
  }

  // Re-evaluate actual predicted timeline with link contention for fair comparison
  return planFromFixedAssignments(
    'heft',
    assignments,
    order,
    graph,
    profile,
    initialDeviceId,
    pageable,
    ranks,
  );
}
