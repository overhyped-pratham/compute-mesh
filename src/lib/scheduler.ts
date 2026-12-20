/**
 * ComputeMesh scheduler: HEFT-style list scheduling with explicit copy costs and fallback.
 * Ported faithfully from src/scheduler.py.
 */
import { computeTimeMs, copyTimeMs, requiredTransfers } from './costs';
import type { Device, DeviceProfile } from './devices';
import type { TaskGraph } from './graph';

export interface SchedulePlan {
  readonly policy: string;
  readonly assignments: Readonly<Record<string, string>>;
  readonly order: readonly string[];
  readonly predictedStartMs: Readonly<Record<string, number>>;
  readonly predictedFinishMs: Readonly<Record<string, number>>;
  readonly predictedMakespanMs: number;
  readonly ranks: Readonly<Record<string, number>>;
}

export type PolicyFn = (
  graph: TaskGraph,
  profile: DeviceProfile,
  pageable?: boolean,
) => SchedulePlan;

export function linkKeyOf(srcId: string, dstId: string): string {
  return `${srcId}->${dstId}`;
}

export function computeUpwardRanks(
  graph: TaskGraph,
  profile: DeviceProfile,
  availableOnly = true,
  pageable = false,
): Record<string, number> {
  const devs = availableOnly ? profile.availableDevices() : profile.allDevices();
  if (devs.length === 0) {
    throw new Error('No devices available to compute upward ranks');
  }

  const ranks: Record<string, number> = {};
  const revTopo = graph.topologicalOrder().reverse();

  for (const tid of revTopo) {
    const task = graph.tasks[tid];
    const avgCompute =
      devs.reduce((acc, d) => acc + computeTimeMs(task, d), 0) / devs.length;

    const succs = graph.successors(tid);
    if (succs.length === 0) {
      ranks[tid] = avgCompute;
      continue;
    }

    let maxSucc = 0.0;
    for (const sid of succs) {
      let avgCopy = 0.0;
      if (devs.length > 1) {
        let sumPair = 0.0;
        for (const dSrc of devs) {
          for (const dDst of devs) {
            if (dSrc.id !== dDst.id) {
              sumPair += copyTimeMs(task.outputBytes, dSrc, dDst, pageable);
            }
          }
        }
        avgCopy = sumPair / (devs.length * devs.length);
      }
      maxSucc = Math.max(maxSucc, avgCopy + ranks[sid]);
    }
    ranks[tid] = avgCompute + maxSucc;
  }

  return ranks;
}

export function evaluateTaskOnDevice(
  taskId: string,
  dev: Device,
  assignments: Readonly<Record<string, string>>,
  predictedFinishMs: Readonly<Record<string, number>>,
  deviceFreeMs: Readonly<Record<string, number>>,
  linkFreeMs: Readonly<Record<string, number>>,
  graph: TaskGraph,
  profile: DeviceProfile,
  initialDeviceId: string,
  pageable: boolean,
  accountLinkContention: boolean,
): { startMs: number; finishMs: number; linkUpdates: Array<[string, number]> } {
  const task = graph.tasks[taskId];
  const transfers = requiredTransfers(
    task,
    dev,
    assignments,
    graph,
    profile,
    initialDeviceId,
    pageable,
  );

  let inputsReady = 0.0;
  for (const depId of task.deps) {
    if (assignments[depId] === dev.id) {
      inputsReady = Math.max(inputsReady, predictedFinishMs[depId]);
    }
  }

  const tempLinkFree: Record<string, number> = { ...linkFreeMs };
  const linkUpdates: Array<[string, number]> = [];
  for (const xfer of transfers) {
    const readyAtSrc =
      xfer.srcTaskId === null ? 0.0 : predictedFinishMs[xfer.srcTaskId];
    const key = linkKeyOf(xfer.srcDeviceId, xfer.dstDeviceId);
    const xferStart = accountLinkContention
      ? Math.max(readyAtSrc, tempLinkFree[key] ?? 0.0)
      : readyAtSrc;
    const xferEnd = xferStart + xfer.durationMs;
    tempLinkFree[key] = xferEnd;
    linkUpdates.push([key, xferEnd]);
    inputsReady = Math.max(inputsReady, xferEnd);
  }

  const startMs = Math.max(deviceFreeMs[dev.id] ?? 0.0, inputsReady);
  const finishMs = startMs + computeTimeMs(task, dev);
  return { startMs, finishMs, linkUpdates };
}

export function scheduleOurs(
  graph: TaskGraph,
  profile: DeviceProfile,
  pageable = false,
  initialDeviceId = 'cpu',
): SchedulePlan {
  const availDevs = profile.availableDevices();
  if (availDevs.length === 0) {
    throw new Error('No available devices for scheduling');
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
  const predictedStartMs: Record<string, number> = {};
  const predictedFinishMs: Record<string, number> = {};
  const deviceFreeMs: Record<string, number> = {};
  for (const d of availDevs) {
    deviceFreeMs[d.id] = 0.0;
  }
  const linkFreeMs: Record<string, number> = {};

  for (const tid of order) {
    let bestDev: Device | null = null;
    let bestStart = 0.0;
    let bestFinish = Number.POSITIVE_INFINITY;
    let bestLinks: Array<[string, number]> = [];

    for (const dev of availDevs) {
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
      if (evalRes.finishMs < bestFinish) {
        bestFinish = evalRes.finishMs;
        bestStart = evalRes.startMs;
        bestDev = dev;
        bestLinks = evalRes.linkUpdates;
      }
    }

    if (!bestDev) {
      throw new Error(`Could not assign task '${tid}'`);
    }
    assignments[tid] = bestDev.id;
    predictedStartMs[tid] = bestStart;
    predictedFinishMs[tid] = bestFinish;
    deviceFreeMs[bestDev.id] = bestFinish;
    for (const [key, xferEnd] of bestLinks) {
      linkFreeMs[key] = Math.max(linkFreeMs[key] ?? 0.0, xferEnd);
    }
  }

  const finishVals = Object.values(predictedFinishMs);
  const makespan = finishVals.length > 0 ? Math.max(...finishVals) : 0.0;
  return {
    policy: 'ours',
    assignments,
    order,
    predictedStartMs,
    predictedFinishMs,
    predictedMakespanMs: makespan,
    ranks,
  };
}

export function rescheduleOnFailure(
  plan: SchedulePlan,
  graph: TaskGraph,
  profile: DeviceProfile,
  failedDeviceId: string,
  failTimeMs: number,
  pageable = false,
  initialDeviceId = 'cpu',
): SchedulePlan {
  const survivingProfile = profile.withScenario({
    unavailableDevices: [failedDeviceId],
  });
  const survivingDevs = survivingProfile.availableDevices();
  if (survivingDevs.length === 0) {
    throw new Error(`All devices failed after losing '${failedDeviceId}'`);
  }

  const ranks = computeUpwardRanks(graph, survivingProfile, true, pageable);

  const completedTasks = new Set<string>();
  for (const tid of plan.order) {
    const devId = plan.assignments[tid];
    const fin = plan.predictedFinishMs[tid];
    if (devId !== failedDeviceId && plan.predictedStartMs[tid] < failTimeMs) {
      completedTasks.add(tid);
    } else if (devId === failedDeviceId && fin <= failTimeMs) {
      completedTasks.add(tid);
    }
  }

  const assignments: Record<string, string> = {};
  const predictedStartMs: Record<string, number> = {};
  const predictedFinishMs: Record<string, number> = {};
  const deviceFreeMs: Record<string, number> = {};
  for (const d of survivingDevs) {
    deviceFreeMs[d.id] = 0.0;
  }
  const linkFreeMs: Record<string, number> = {};

  for (const tid of plan.order) {
    if (completedTasks.has(tid)) {
      const devId = plan.assignments[tid];
      assignments[tid] = devId;
      predictedStartMs[tid] = plan.predictedStartMs[tid];
      predictedFinishMs[tid] = plan.predictedFinishMs[tid];
      if (devId in deviceFreeMs) {
        deviceFreeMs[devId] = Math.max(deviceFreeMs[devId], predictedFinishMs[tid]);
      }
    }
  }

  for (const devId of Object.keys(deviceFreeMs)) {
    deviceFreeMs[devId] = Math.max(deviceFreeMs[devId], failTimeMs);
  }

  const topo = graph.topologicalOrder();
  const topoIdx: Record<string, number> = {};
  topo.forEach((tid, idx) => {
    topoIdx[tid] = idx;
  });

  const remaining = graph.ids
    .filter((tid) => !completedTasks.has(tid))
    .sort((a, b) => {
      if (ranks[b] !== ranks[a]) return ranks[b] - ranks[a];
      return topoIdx[a] - topoIdx[b];
    });

  for (const tid of remaining) {
    let bestDev: Device | null = null;
    let bestStart = 0.0;
    let bestFinish = Number.POSITIVE_INFINITY;
    let bestLinks: Array<[string, number]> = [];

    for (const dev of survivingDevs) {
      const evalRes = evaluateTaskOnDevice(
        tid,
        dev,
        assignments,
        predictedFinishMs,
        deviceFreeMs,
        linkFreeMs,
        graph,
        survivingProfile,
        initialDeviceId,
        pageable,
        true,
      );
      const startMs = Math.max(evalRes.startMs, failTimeMs);
      const finishMs = startMs + computeTimeMs(graph.tasks[tid], dev);
      if (finishMs < bestFinish) {
        bestFinish = finishMs;
        bestStart = startMs;
        bestDev = dev;
        bestLinks = evalRes.linkUpdates;
      }
    }

    if (!bestDev) {
      throw new Error(`Could not reassign task '${tid}' after failure`);
    }
    assignments[tid] = bestDev.id;
    predictedStartMs[tid] = bestStart;
    predictedFinishMs[tid] = bestFinish;
    deviceFreeMs[bestDev.id] = bestFinish;
    for (const [key, xferEnd] of bestLinks) {
      linkFreeMs[key] = Math.max(linkFreeMs[key] ?? 0.0, xferEnd);
    }
  }

  const newOrder = [
    ...plan.order.filter((tid) => completedTasks.has(tid)),
    ...remaining,
  ];
  const finishVals = Object.values(predictedFinishMs);
  const makespan = finishVals.length > 0 ? Math.max(...finishVals) : 0.0;
  return {
    policy: `${plan.policy}_fallback`,
    assignments,
    order: newOrder,
    predictedStartMs,
    predictedFinishMs,
    predictedMakespanMs: makespan,
    ranks,
  };
}
