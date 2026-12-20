/**
 * Metrics computation and CSV timeline export ported from src/metrics.py.
 */
import type { SimulationResult, TimelineEvent } from './simulate';

export interface RunMetrics {
  readonly policy: string;
  readonly graph: string;
  readonly profile: string;
  readonly numTasks: number;
  readonly makespanMs: number;
  readonly predictedMakespanMs: number;
  readonly throughputTasksPerS: number;
  readonly totalComputeMs: number;
  readonly totalTransferMs: number;
  readonly transferOverheadPct: number;
  readonly totalBytesCopied: number;
  readonly speedupVsFixedGpu: number;
}

function round(val: number, decimals: number): number {
  const factor = 10 ** decimals;
  return Math.round(val * factor) / factor;
}

export function computeMetrics(
  sim: SimulationResult,
  numTasks: number,
  fixedGpuMakespanMs?: number,
): RunMetrics {
  const makespanMs = sim.makespanMs;
  let totalComputeMs = 0;
  let totalTransferMs = 0;
  let totalBytesCopied = 0;

  for (const e of sim.events) {
    if (e.eventType === 'compute') {
      totalComputeMs += e.durationMs;
    } else {
      totalTransferMs += e.durationMs;
      totalBytesCopied += e.numBytes;
    }
  }

  const throughputTasksPerS =
    makespanMs > 0 ? numTasks / (makespanMs / 1000.0) : 0.0;
  const transferOverheadPct =
    makespanMs > 0 ? (totalTransferMs / makespanMs) * 100.0 : 0.0;
  const speedupVsFixedGpu =
    fixedGpuMakespanMs !== undefined && makespanMs > 0
      ? fixedGpuMakespanMs / makespanMs
      : 1.0;

  return {
    policy: sim.policy,
    graph: sim.graphName,
    profile: sim.profileName,
    numTasks,
    makespanMs: round(makespanMs, 4),
    predictedMakespanMs: round(sim.predictedMakespanMs, 4),
    throughputTasksPerS: round(throughputTasksPerS, 3),
    totalComputeMs: round(totalComputeMs, 4),
    totalTransferMs: round(totalTransferMs, 4),
    transferOverheadPct: round(transferOverheadPct, 2),
    totalBytesCopied,
    speedupVsFixedGpu: round(speedupVsFixedGpu, 3),
  };
}

export function sortTimelineEvents(
  events: readonly TimelineEvent[],
): TimelineEvent[] {
  return [...events].sort((a, b) => {
    if (a.startMs !== b.startMs) return a.startMs - b.startMs;
    if (a.endMs !== b.endMs) return a.endMs - b.endMs;
    return a.taskId.localeCompare(b.taskId);
  });
}

export function timelineToCsv(sim: SimulationResult): string {
  const header =
    'event_type,task_id,device_id,src_device_id,dst_device_id,start_ms,end_ms,duration_ms,num_bytes';
  const rows = sortTimelineEvents(sim.events).map((e) =>
    [
      e.eventType,
      e.taskId,
      e.deviceId,
      e.srcDeviceId,
      e.dstDeviceId,
      e.startMs.toFixed(6),
      e.endMs.toFixed(6),
      e.durationMs.toFixed(6),
      e.numBytes,
    ].join(','),
  );
  return [header, ...rows].join('\n');
}
