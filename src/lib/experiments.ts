/**
 * Experiment matrix & sensitivity sweeps ported from experiments/run_all.py and experiments/sensitivity.py.
 */
import {
  scheduleFixedCpu,
  scheduleFixedGpu,
  scheduleHeft,
  scheduleRoundRobin,
} from './baselines';
import {
  CANONICAL_DEVICE_PROFILE,
  DEEP_GRAPH_RAW,
  MIXED_GRAPH_RAW,
  WIDE_GRAPH_RAW,
} from './canonicalData';
import { DeviceProfile, loadDevicesFromRaw } from './devices';
import { validateGraph, type RawTaskGraph, type TaskGraph } from './graph';
import { computeMetrics, type RunMetrics } from './metrics';
import {
  rescheduleOnFailure,
  scheduleOurs,
  type SchedulePlan,
} from './scheduler';
import { runSimulation, type SimulationResult } from './simulate';

export type PolicyId =
  | 'ours'
  | 'heft'
  | 'fixed_gpu'
  | 'fixed_cpu'
  | 'round_robin';

export type ScenarioId =
  | 'normal'
  | 'bw_halved'
  | 'cpu_doubled'
  | 'unified_memory_model'
  | 'device_lost_gpu';

export interface PolicyMeta {
  id: PolicyId;
  label: string;
  shortLabel: string;
  description: string;
  color: string;
}

export const POLICY_LIST: readonly PolicyMeta[] = [
  {
    id: 'ours',
    label: 'ComputeMesh (ours)',
    shortLabel: 'ours',
    description:
      'HEFT upward-rank ordering with link-contention-aware EFT placement and device fallback.',
    color: '#2563eb',
  },
  {
    id: 'heft',
    label: 'Standard HEFT',
    shortLabel: 'heft',
    description:
      'Topcuoglu et al. (2002) upward-rank scheduler without PCIe link-contention tracking.',
    color: '#0d9488',
  },
  {
    id: 'fixed_gpu',
    label: 'Fixed GPU',
    shortLabel: 'fixed_gpu',
    description: 'Places every task on the NVIDIA Tesla T4 GPU.',
    color: '#7c3aed',
  },
  {
    id: 'round_robin',
    label: 'Round Robin',
    shortLabel: 'round_robin',
    description: 'Alternates tasks across available devices in topological order.',
    color: '#d97706',
  },
  {
    id: 'fixed_cpu',
    label: 'Fixed CPU',
    shortLabel: 'fixed_cpu',
    description: 'Places every task on the 2-thread Colab CPU.',
    color: '#64748b',
  },
];

export interface ScenarioMeta {
  id: ScenarioId;
  label: string;
  description: string;
}

export const SCENARIO_LIST: readonly ScenarioMeta[] = [
  {
    id: 'normal',
    label: 'Normal (Baseline)',
    description: 'Measured Colab T4 (11.5 GB/s H2D, 13.0 GB/s D2H) + 2-thread CPU.',
  },
  {
    id: 'bw_halved',
    label: 'Bandwidth Halved (0.5x)',
    description: 'Simulates a congested PCIe link with half transfer bandwidth.',
  },
  {
    id: 'cpu_doubled',
    label: 'CPU Doubled (2.0x)',
    description: 'Sensitivity check with 2x faster CPU execution speed.',
  },
  {
    id: 'unified_memory_model',
    label: 'Unified Memory Model',
    description: 'Modelled near-zero copy cost (10 TB/s effective bandwidth).',
  },
  {
    id: 'device_lost_gpu',
    label: 'GPU Lost Fallback (25%)',
    description:
      'GPU fails at 25% of predicted makespan; remaining tasks reschedule onto CPU.',
  },
];

export const CANONICAL_GRAPHS: Readonly<Record<'wide' | 'deep' | 'mixed', RawTaskGraph>> = {
  wide: WIDE_GRAPH_RAW,
  deep: DEEP_GRAPH_RAW,
  mixed: MIXED_GRAPH_RAW,
};

export function getBaseDeviceProfile(): DeviceProfile {
  return loadDevicesFromRaw(CANONICAL_DEVICE_PROFILE);
}

export function buildScenarioProfile(
  base: DeviceProfile,
  scenarioId: ScenarioId,
  customBwScale = 1.0,
  customCpuScale = 1.0,
): DeviceProfile {
  if (scenarioId === 'bw_halved') {
    return base.withScenario({
      bandwidthScale: 0.5 * customBwScale,
      cpuSpeedScale: customCpuScale,
    });
  }
  if (scenarioId === 'cpu_doubled') {
    return base.withScenario({
      bandwidthScale: customBwScale,
      cpuSpeedScale: 2.0 * customCpuScale,
    });
  }
  if (scenarioId === 'unified_memory_model') {
    return base.withScenario({
      bandwidthScale: customBwScale,
      cpuSpeedScale: customCpuScale,
      unifiedMemory: true,
    });
  }
  return base.withScenario({
    bandwidthScale: customBwScale,
    cpuSpeedScale: customCpuScale,
  });
}

export function runPolicy(
  policyId: PolicyId,
  graph: TaskGraph,
  profile: DeviceProfile,
  pageable = false,
): SchedulePlan {
  switch (policyId) {
    case 'fixed_cpu':
      return scheduleFixedCpu(graph, profile, pageable);
    case 'fixed_gpu':
      return scheduleFixedGpu(graph, profile, pageable);
    case 'round_robin':
      return scheduleRoundRobin(graph, profile, pageable);
    case 'heft':
      return scheduleHeft(graph, profile, pageable);
    case 'ours':
      return scheduleOurs(graph, profile, pageable);
  }
}

export interface FullPolicyRun {
  policyId: PolicyId;
  plan: SchedulePlan;
  sim: SimulationResult;
  metrics: RunMetrics;
  failTimeMs?: number;
}

export function runSingleConfig(
  graph: TaskGraph,
  baseProfile: DeviceProfile,
  policyId: PolicyId,
  scenarioId: ScenarioId,
  opts?: {
    bandwidthScale?: number;
    cpuSpeedScale?: number;
    pageable?: boolean;
    failFraction?: number;
  },
): FullPolicyRun {
  const bwScale = opts?.bandwidthScale ?? 1.0;
  const cpuScale = opts?.cpuSpeedScale ?? 1.0;
  const pageable = opts?.pageable ?? false;
  const failFraction = opts?.failFraction ?? 0.25;

  const profile = buildScenarioProfile(baseProfile, scenarioId, bwScale, cpuScale);
  const gpuPlan = scheduleFixedGpu(graph, profile, pageable);
  const gpuSim = runSimulation(gpuPlan, graph, profile, 'cpu', pageable);

  if (scenarioId === 'device_lost_gpu' && policyId === 'ours') {
    const initialPlan = scheduleOurs(graph, profile, pageable);
    const failTimeMs = initialPlan.predictedMakespanMs * failFraction;
    const fbPlan = rescheduleOnFailure(
      initialPlan,
      graph,
      profile,
      'gpu',
      failTimeMs,
      pageable,
    );
    const fbSim = runSimulation(fbPlan, graph, profile, 'cpu', pageable);
    const metrics = computeMetrics(fbSim, graph.size, gpuSim.makespanMs);
    return { policyId, plan: fbPlan, sim: fbSim, metrics, failTimeMs };
  }

  const plan = runPolicy(policyId, graph, profile, pageable);
  const sim = runSimulation(plan, graph, profile, 'cpu', pageable);
  const metrics = computeMetrics(sim, graph.size, gpuSim.makespanMs);
  return { policyId, plan, sim, metrics };
}

export interface ComparisonRow {
  graphName: string;
  policy: PolicyId;
  makespanMs: number;
  throughputTasksPerS: number;
  transferOverheadPct: number;
  speedupVsFixedGpu: number;
  totalBytesCopied: number;
  gpuTasks: number;
  cpuTasks: number;
}

export function runComparisonMatrix(
  graphs: TaskGraph[],
  profile: DeviceProfile,
  pageable = false,
): ComparisonRow[] {
  const rows: ComparisonRow[] = [];
  for (const graph of graphs) {
    const gpuPlan = scheduleFixedGpu(graph, profile, pageable);
    const gpuSim = runSimulation(gpuPlan, graph, profile, 'cpu', pageable);
    for (const meta of POLICY_LIST) {
      const plan = runPolicy(meta.id, graph, profile, pageable);
      const sim = runSimulation(plan, graph, profile, 'cpu', pageable);
      const m = computeMetrics(sim, graph.size, gpuSim.makespanMs);
      const values = Object.values(plan.assignments);
      rows.push({
        graphName: graph.name,
        policy: meta.id,
        makespanMs: m.makespanMs,
        throughputTasksPerS: m.throughputTasksPerS,
        transferOverheadPct: m.transferOverheadPct,
        speedupVsFixedGpu: m.speedupVsFixedGpu,
        totalBytesCopied: m.totalBytesCopied,
        gpuTasks: values.filter((d) => d === 'gpu').length,
        cpuTasks: values.filter((d) => d === 'cpu').length,
      });
    }
  }
  return rows;
}

export interface SensitivityRow {
  graph: string;
  sweepParam: 'bandwidth_scale' | 'cpu_speed_scale';
  factor: number;
  cpuThreads: number;
  makespanMs: number;
  transferOverheadPct: number;
  decisionChanged: boolean;
  gpuTasks: number;
  cpuTasks: number;
}

function assignmentsEqual(
  a: Readonly<Record<string, string>>,
  b: Readonly<Record<string, string>>,
): boolean {
  const keysA = Object.keys(a);
  if (keysA.length !== Object.keys(b).length) return false;
  return keysA.every((k) => a[k] === b[k]);
}

export function runSensitivitySweep(
  graphs: TaskGraph[],
  baseProfile: DeviceProfile,
  pageable = false,
): SensitivityRow[] {
  const bwFactors = [0.25, 0.5, 1.0, 2.0];
  const cpuFactors = [0.5, 1.0, 2.0, 4.0];
  const rows: SensitivityRow[] = [];

  for (const graph of graphs) {
    const basePlan = scheduleOurs(graph, baseProfile, pageable);

    for (const bw of bwFactors) {
      const modProfile = baseProfile.withScenario({ bandwidthScale: bw });
      const plan = scheduleOurs(graph, modProfile, pageable);
      const sim = runSimulation(plan, graph, modProfile, 'cpu', pageable);
      const m = computeMetrics(sim, graph.size);
      const vals = Object.values(plan.assignments);
      rows.push({
        graph: graph.name,
        sweepParam: 'bandwidth_scale',
        factor: bw,
        cpuThreads: modProfile.get('cpu').threads,
        makespanMs: m.makespanMs,
        transferOverheadPct: m.transferOverheadPct,
        decisionChanged: !assignmentsEqual(plan.assignments, basePlan.assignments),
        gpuTasks: vals.filter((d) => d === 'gpu').length,
        cpuTasks: vals.filter((d) => d === 'cpu').length,
      });
    }

    for (const cpuS of cpuFactors) {
      const modProfile = baseProfile.withScenario({ cpuSpeedScale: cpuS });
      const plan = scheduleOurs(graph, modProfile, pageable);
      const sim = runSimulation(plan, graph, modProfile, 'cpu', pageable);
      const m = computeMetrics(sim, graph.size);
      const vals = Object.values(plan.assignments);
      rows.push({
        graph: graph.name,
        sweepParam: 'cpu_speed_scale',
        factor: cpuS,
        cpuThreads: modProfile.get('cpu').threads,
        makespanMs: m.makespanMs,
        transferOverheadPct: m.transferOverheadPct,
        decisionChanged: !assignmentsEqual(plan.assignments, basePlan.assignments),
        gpuTasks: vals.filter((d) => d === 'gpu').length,
        cpuTasks: vals.filter((d) => d === 'cpu').length,
      });
    }
  }

  return rows;
}

export function getCanonicalGraphs(): TaskGraph[] {
  return [
    validateGraph(WIDE_GRAPH_RAW),
    validateGraph(DEEP_GRAPH_RAW),
    validateGraph(MIXED_GRAPH_RAW),
  ];
}
