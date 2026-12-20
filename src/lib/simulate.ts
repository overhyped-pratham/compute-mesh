/**
 * Discrete-event simulator mirroring src/simulate.py (SimPy capacity-1 device and link queues).
 */
import { computeTimeMs, requiredTransfers } from './costs';
import type { DeviceProfile } from './devices';
import type { TaskGraph } from './graph';
import type { SchedulePlan } from './scheduler';

export interface TimelineEvent {
  readonly eventType: 'compute' | 'transfer';
  readonly taskId: string;
  readonly deviceId: string;
  readonly srcDeviceId: string;
  readonly dstDeviceId: string;
  readonly startMs: number;
  readonly endMs: number;
  readonly durationMs: number;
  readonly numBytes: number;
}

export interface SimulationResult {
  readonly policy: string;
  readonly graphName: string;
  readonly profileName: string;
  readonly events: readonly TimelineEvent[];
  readonly makespanMs: number;
  readonly predictedMakespanMs: number;
}

interface PendingTransfer {
  id: number;
  taskId: string;
  srcTaskId: string | null;
  srcDevId: string;
  dstDevId: string;
  linkKey: string;
  numBytes: number;
  durationMs: number;
  readyAt: number;
  orderSeq: number;
}

interface SimEventItem {
  time: number;
  seq: number;
  kind: 'transfer_ready' | 'transfer_done' | 'compute_done';
  payload: string | number;
}

export function runSimulation(
  plan: SchedulePlan,
  graph: TaskGraph,
  profile: DeviceProfile,
  initialDeviceId = 'cpu',
  pageable = false,
): SimulationResult {
  const events: TimelineEvent[] = [];
  const taskFinishMs: Record<string, number> = {};
  const taskFinished = new Set<string>();

  // Track per-device ordering from plan.order so device queues match placement order
  const prevOnDevice: Record<string, string | null> = {};
  for (const dId of profile.deviceOrder) {
    prevOnDevice[dId] = null;
  }
  const devicePrevTask: Record<string, string | null> = {};
  for (const tid of plan.order) {
    const devId = plan.assignments[tid];
    devicePrevTask[tid] = prevOnDevice[devId] ?? null;
    prevOnDevice[devId] = tid;
  }

  // Track per-link and per-device FIFO queues
  const linkBusy = new Set<string>();
  const linkQueue = new Map<string, PendingTransfer[]>();
  const deviceBusy = new Set<string>();
  const deviceQueue = new Map<string, string[]>();
  const taskEnqueuedOnDevice = new Set<string>();

  const transfersByTask = new Map<string, PendingTransfer[]>();
  const transfersByProducer = new Map<string, PendingTransfer[]>();
  const remainingXfersByTask = new Map<string, number>();

  let nextXferId = 0;
  let seq = 0;
  const eventQueue: SimEventItem[] = [];

  const pushEvent = (
    time: number,
    kind: SimEventItem['kind'],
    payload: string | number,
  ) => {
    eventQueue.push({ time, seq: seq++, kind, payload });
  };

  const popNextEvent = (): SimEventItem | undefined => {
    if (eventQueue.length === 0) return undefined;
    let bestIdx = 0;
    for (let i = 1; i < eventQueue.length; i++) {
      const a = eventQueue[i];
      const b = eventQueue[bestIdx];
      if (a.time < b.time || (a.time === b.time && a.seq < b.seq)) {
        bestIdx = i;
      }
    }
    return eventQueue.splice(bestIdx, 1)[0];
  };

  const xferById = new Map<number, PendingTransfer>();

  // Build all transfer objects in plan order (matches SimPy process spawning order)
  for (const tid of plan.order) {
    const task = graph.tasks[tid];
    const dev = profile.get(plan.assignments[tid]);
    const xfers = requiredTransfers(
      task,
      dev,
      plan.assignments,
      graph,
      profile,
      initialDeviceId,
      pageable,
    );
    const pendingList: PendingTransfer[] = [];
    let count = 0;
    for (const xfer of xfers) {
      if (xfer.durationMs <= 0) continue;
      const p: PendingTransfer = {
        id: nextXferId++,
        taskId: tid,
        srcTaskId: xfer.srcTaskId,
        srcDevId: xfer.srcDeviceId,
        dstDevId: xfer.dstDeviceId,
        linkKey: `${xfer.srcDeviceId}->${xfer.dstDeviceId}`,
        numBytes: xfer.numBytes,
        durationMs: xfer.durationMs,
        readyAt: 0,
        orderSeq: seq++,
      };
      xferById.set(p.id, p);
      pendingList.push(p);
      count++;
      if (xfer.srcTaskId === null) {
        pushEvent(0, 'transfer_ready', p.id);
      } else {
        const list = transfersByProducer.get(xfer.srcTaskId) ?? [];
        list.push(p);
        transfersByProducer.set(xfer.srcTaskId, list);
      }
    }
    transfersByTask.set(tid, pendingList);
    remainingXfersByTask.set(tid, count);
  }

  const startNextOnLink = (linkKey: string, now: number) => {
    if (linkBusy.has(linkKey)) return;
    const q = linkQueue.get(linkKey);
    if (!q || q.length === 0) return;
    const next = q.shift()!;
    linkBusy.add(linkKey);
    const start = now;
    const end = now + next.durationMs;
    events.push({
      eventType: 'transfer',
      taskId: next.taskId,
      deviceId: linkKey,
      srcDeviceId: next.srcDevId,
      dstDeviceId: next.dstDevId,
      startMs: start,
      endMs: end,
      durationMs: next.durationMs,
      numBytes: next.numBytes,
    });
    pushEvent(end, 'transfer_done', next.id);
  };

  const canTaskQueueOnDevice = (tid: string): boolean => {
    if (taskEnqueuedOnDevice.has(tid)) return false;
    const task = graph.tasks[tid];
    for (const dep of task.deps) {
      if (!taskFinished.has(dep)) return false;
    }
    if ((remainingXfersByTask.get(tid) ?? 0) > 0) return false;
    const prevTid = devicePrevTask[tid];
    if (prevTid !== null && !taskFinished.has(prevTid)) return false;
    return true;
  };

  const startNextOnDevice = (devId: string, now: number) => {
    if (deviceBusy.has(devId)) return;
    const q = deviceQueue.get(devId);
    if (!q || q.length === 0) return;
    const tid = q.shift()!;
    deviceBusy.add(devId);
    const task = graph.tasks[tid];
    const dev = profile.get(devId);
    const durMs = computeTimeMs(task, dev);
    const start = now;
    const end = now + durMs;
    events.push({
      eventType: 'compute',
      taskId: tid,
      deviceId: devId,
      srcDeviceId: devId,
      dstDeviceId: devId,
      startMs: start,
      endMs: end,
      durationMs: durMs,
      numBytes: 0,
    });
    pushEvent(end, 'compute_done', tid);
  };

  const tryEnqueueReadyTasks = (now: number) => {
    for (const tid of plan.order) {
      if (canTaskQueueOnDevice(tid)) {
        taskEnqueuedOnDevice.add(tid);
        const devId = plan.assignments[tid];
        const q = deviceQueue.get(devId) ?? [];
        q.push(tid);
        deviceQueue.set(devId, q);
        startNextOnDevice(devId, now);
      }
    }
  };

  // Tasks with no deps and no transfers are immediately ready at t = 0
  tryEnqueueReadyTasks(0);

  while (eventQueue.length > 0) {
    const ev = popNextEvent()!;
    const now = ev.time;

    if (ev.kind === 'transfer_ready') {
      const p = xferById.get(ev.payload as number)!;
      p.readyAt = now;
      const q = linkQueue.get(p.linkKey) ?? [];
      q.push(p);
      linkQueue.set(p.linkKey, q);
      startNextOnLink(p.linkKey, now);
    } else if (ev.kind === 'transfer_done') {
      const p = xferById.get(ev.payload as number)!;
      linkBusy.delete(p.linkKey);
      const rem = (remainingXfersByTask.get(p.taskId) ?? 1) - 1;
      remainingXfersByTask.set(p.taskId, rem);
      startNextOnLink(p.linkKey, now);
      tryEnqueueReadyTasks(now);
    } else if (ev.kind === 'compute_done') {
      const tid = ev.payload as string;
      const devId = plan.assignments[tid];
      deviceBusy.delete(devId);
      taskFinished.add(tid);
      taskFinishMs[tid] = now;
      startNextOnDevice(devId, now);

      const produced = transfersByProducer.get(tid);
      if (produced) {
        for (const p of produced) {
          pushEvent(now, 'transfer_ready', p.id);
        }
      }
      tryEnqueueReadyTasks(now);
    }
  }

  const makespanMs = events.reduce((max, e) => Math.max(max, e.endMs), 0.0);
  return {
    policy: plan.policy,
    graphName: graph.name,
    profileName: profile.profileName,
    events,
    makespanMs,
    predictedMakespanMs: plan.predictedMakespanMs,
  };
}
