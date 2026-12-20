/**
 * Empirical benchmark database generator + localStorage persistence for ComputeMesh v1.1.
 * Anchored to PRD 9.1 Colab Tesla T4 + 2-thread CPU measurements; extrapolated configs
 * are explicitly tagged 'modelled' or 'simulated'.
 */
import type {
  BenchmarkRecord,
  PrecisionType,
  SchedulerDecisionRecord,
  WorkloadCategory,
} from './runtimeTypes';
import { getDeviceSpec, HARDWARE_CATALOG, WORKLOAD_MAP } from './hardwareCatalog';

const STORAGE_KEY_BENCHMARKS = 'computemesh_v11_benchmarks';
const STORAGE_KEY_DECISIONS = 'computemesh_v11_decisions';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Ground-truth analytical latency model anchored to PRD §9.1 measurements:
 * - Matmul 2048x2048 (64 MB input footprint): CPU fp32 63.8 ms, GPU T4 fp32 3.4 ms, fp16 0.76 ms
 * - Pinned H2D 11.5 GB/s, D2H 13.0 GB/s
 */
export function analyticalExecTimeMs(
  deviceId: string,
  category: WorkloadCategory,
  inputSizeMb: number,
  precision: PrecisionType,
  utilPct = 15,
  thermalThrottled = false,
): number {
  const dev = getDeviceSpec(deviceId);
  const sizeRatio = Math.max(inputSizeMb, 1) / 64;
  const precFactor =
    precision === 'int8'
      ? dev.type === 'cpu'
        ? 0.55
        : dev.type === 'npu'
          ? 0.35
          : 0.32
      : precision === 'fp16'
        ? dev.type === 'cpu'
          ? 0.88
          : 0.24
        : 1.0;

  let baseMs = 5.0;

  if (category === 'matmul') {
    if (dev.id === 'cpu_xeon') baseMs = 63.8 * Math.pow(sizeRatio, 1.18);
    else if (dev.id === 'gpu_t4') baseMs = 3.4 * Math.pow(sizeRatio, 1.08);
    else if (dev.id === 'gpu_rtx3050') baseMs = 4.65 * Math.pow(sizeRatio, 1.12);
    else baseMs = 11.0 * Math.pow(sizeRatio, 1.05);
  } else if (category === 'cnn_inference' || category === 'multistage_pipeline') {
    const stageMult = category === 'multistage_pipeline' ? 1.25 : 1.0;
    if (dev.id === 'cpu_xeon') baseMs = 48.0 * stageMult * Math.pow(sizeRatio, 1.06);
    else if (dev.id === 'gpu_t4') baseMs = 4.2 * stageMult * Math.pow(sizeRatio, 0.96);
    else if (dev.id === 'gpu_rtx3050') baseMs = 5.8 * stageMult * Math.pow(sizeRatio, 1.0);
    else baseMs = 2.9 * stageMult * Math.pow(sizeRatio, 0.94);
  } else if (category === 'vector_add') {
    if (dev.id === 'cpu_xeon') baseMs = 3.8 * Math.pow(sizeRatio, 1.0);
    else if (dev.id === 'gpu_t4') baseMs = 0.65 * Math.pow(sizeRatio, 0.95);
    else if (dev.id === 'gpu_rtx3050') baseMs = 0.88 * Math.pow(sizeRatio, 0.97);
    else baseMs = 1.45 * Math.pow(sizeRatio, 0.96);
  } else if (category === 'image_resize') {
    if (dev.id === 'cpu_xeon') baseMs = 18.5 * Math.pow(sizeRatio, 1.02);
    else if (dev.id === 'gpu_t4') baseMs = 1.55 * Math.pow(sizeRatio, 0.95);
    else if (dev.id === 'gpu_rtx3050') baseMs = 2.1 * Math.pow(sizeRatio, 0.98);
    else baseMs = 1.35 * Math.pow(sizeRatio, 0.92);
  } else if (category === 'array_reduction') {
    if (dev.id === 'cpu_xeon') baseMs = 4.6 * Math.pow(sizeRatio, 1.0);
    else if (dev.id === 'gpu_t4') baseMs = 0.85 * Math.pow(sizeRatio, 0.9);
    else if (dev.id === 'gpu_rtx3050') baseMs = 1.15 * Math.pow(sizeRatio, 0.94);
    else baseMs = 2.2 * Math.pow(sizeRatio, 0.95);
  } else if (category === 'json_parse') {
    baseMs = 9.2 * Math.pow(sizeRatio, 1.05);
  } else if (category === 'memory_copy') {
    if (dev.type === 'cpu') baseMs = 2.4 * Math.pow(sizeRatio, 1.0);
    else baseMs = 0.45 * Math.pow(sizeRatio, 0.95);
  }

  const contentionMult = 1 + Math.max(0, utilPct - 25) * 0.0045;
  const thermalMult = thermalThrottled ? 1.28 : 1.0;

  return Math.max(0.12, baseMs * precFactor * contentionMult * thermalMult);
}

export function analyticalTransferTimeMs(
  deviceId: string,
  transferSizeMb: number,
  pageable = false,
  reuseBuffer = false,
): number {
  const dev = getDeviceSpec(deviceId);
  if (dev.type === 'cpu' || transferSizeMb <= 0) return 0;
  if (reuseBuffer) {
    // Only lightweight metadata sync / output pointer reuse
    return dev.setupLatencyMs + (transferSizeMb * 0.08 * 1e6) / (dev.d2hBandwidthGbps * 1e9) * 1000;
  }
  const h2dBw = pageable ? dev.h2dPageableGbps : dev.h2dBandwidthGbps;
  const h2dMs = ((transferSizeMb * 1024 * 1024) / (h2dBw * 1e9)) * 1000;
  const d2hMs = ((transferSizeMb * 0.35 * 1024 * 1024) / (dev.d2hBandwidthGbps * 1e9)) * 1000;
  return dev.setupLatencyMs * 2 + h2dMs + d2hMs;
}

export function generateSeedBenchmarks(): BenchmarkRecord[] {
  const rng = mulberry32(202612);
  const records: BenchmarkRecord[] = [];
  const sizes = [16, 32, 64, 128, 256];
  const baseTs = Date.now() - 1000 * 60 * 60 * 12;
  let counter = 0;

  // Include canonical PRD 9.1 measured records explicitly
  const measuredEntries: Array<{
    deviceId: string;
    category: WorkloadCategory;
    name: string;
    inputSizeMb: number;
    precision: PrecisionType;
    execMs: number;
    xferMs: number;
  }> = [
    {
      deviceId: 'cpu_xeon',
      category: 'matmul',
      name: 'Matmul 2048×2048 (PRD 9.1)',
      inputSizeMb: 64,
      precision: 'fp32',
      execMs: 63.8,
      xferMs: 0,
    },
    {
      deviceId: 'gpu_t4',
      category: 'matmul',
      name: 'Matmul 2048×2048 (PRD 9.1)',
      inputSizeMb: 64,
      precision: 'fp32',
      execMs: 3.4,
      xferMs: 5.565,
    },
    {
      deviceId: 'gpu_t4',
      category: 'matmul',
      name: 'Matmul 2048×2048 FP16 (PRD 9.1)',
      inputSizeMb: 64,
      precision: 'fp16',
      execMs: 0.76,
      xferMs: 2.78,
    },
    {
      deviceId: 'gpu_t4',
      category: 'memory_copy',
      name: 'Pinned H2D 64 MB (PRD 9.1)',
      inputSizeMb: 64,
      precision: 'fp32',
      execMs: 0.05,
      xferMs: 5.565,
    },
  ];

  for (const m of measuredEntries) {
    counter++;
    const tpl = WORKLOAD_MAP[m.category];
    const totalMs = m.execMs + m.xferMs;
    records.push({
      id: `bm_meas_${counter}`,
      deviceId: m.deviceId,
      workloadCategory: m.category,
      workloadName: m.name,
      inputSizeMb: m.inputSizeMb,
      memoryRequiredMb: m.inputSizeMb * 3,
      transferSizeMb: m.deviceId === 'cpu_xeon' ? 0 : m.inputSizeMb,
      estimatedFlops: tpl.flopsPerMb * m.inputSizeMb,
      precision: m.precision,
      executionTimeMs: Number(m.execMs.toFixed(3)),
      transferTimeMs: Number(m.xferMs.toFixed(3)),
      throughputOpsPerS: Number((1000 / Math.max(totalMs, 0.1)).toFixed(2)),
      p50LatencyMs: Number((totalMs * 1.0).toFixed(3)),
      p95LatencyMs: Number((totalMs * 1.09).toFixed(3)),
      cpuUtilSnapshot: 18,
      gpuUtilSnapshot: m.deviceId === 'cpu_xeon' ? 4 : 62,
      queueLengthSnapshot: 0,
      runtimeConfig: 'Colab Tesla T4 · PyTorch CUDA · 2-thread Xeon',
      sourceTag: 'measured',
      timestamp: baseTs + counter * 15000,
    });
  }

  // Generate calibrated empirical corpus for GBDT training
  for (const dev of HARDWARE_CATALOG) {
    for (const cat of dev.supportedCategories) {
      const tpl = WORKLOAD_MAP[cat];
      for (const sizeMb of sizes) {
        for (const prec of dev.supportedPrecisions) {
          // Keep seed compact & realistic (~130 records total)
          if (prec === 'int8' && cat !== 'cnn_inference' && cat !== 'matmul') continue;
          if (sizeMb === 256 && cat === 'json_parse') continue;
          if (dev.memoryMb < sizeMb * 3.5) continue;

          counter++;
          const cpuUtil = Math.round(12 + rng() * 48);
          const gpuUtil = dev.type === 'cpu' ? Math.round(5 + rng() * 20) : Math.round(10 + rng() * 55);
          const qLen = Math.floor(rng() * 3);
          const noise = 0.91 + rng() * 0.18;
          const execMs =
            analyticalExecTimeMs(dev.id, cat, sizeMb, prec, dev.type === 'cpu' ? cpuUtil : gpuUtil) *
            noise;
          const xferSize = dev.type === 'cpu' ? 0 : sizeMb;
          const xferMs = analyticalTransferTimeMs(dev.id, xferSize, false, false) * (0.95 + rng() * 0.1);
          const totalMs = execMs + xferMs;

          records.push({
            id: `bm_seed_${counter}`,
            deviceId: dev.id,
            workloadCategory: cat,
            workloadName: `${tpl.label} (${sizeMb} MB)`,
            inputSizeMb: sizeMb,
            memoryRequiredMb: Math.round(sizeMb * (cat === 'cnn_inference' ? 6 : 3)),
            transferSizeMb: xferSize,
            estimatedFlops: tpl.flopsPerMb * sizeMb,
            precision: prec,
            executionTimeMs: Number(execMs.toFixed(3)),
            transferTimeMs: Number(xferMs.toFixed(3)),
            throughputOpsPerS: Number((1000 / Math.max(totalMs, 0.1)).toFixed(2)),
            p50LatencyMs: Number(totalMs.toFixed(3)),
            p95LatencyMs: Number((totalMs * (1.08 + rng() * 0.14)).toFixed(3)),
            cpuUtilSnapshot: cpuUtil,
            gpuUtilSnapshot: gpuUtil,
            queueLengthSnapshot: qLen,
            runtimeConfig:
              dev.type === 'npu'
                ? 'Simulated NPU Adapter'
                : dev.id === 'gpu_rtx3050'
                  ? 'Spec Model · CUDA sm_86'
                  : 'Calibrated Model · PRD 9.1 Anchor',
            sourceTag: dev.type === 'npu' ? 'simulated' : 'modelled',
            timestamp: baseTs + counter * 35000,
          });
        }
      }
    }
  }

  return records;
}

export function loadBenchmarks(): BenchmarkRecord[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_BENCHMARKS);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // ignore storage errors
  }
  const seeded = generateSeedBenchmarks();
  saveBenchmarks(seeded);
  return seeded;
}

export function saveBenchmarks(records: BenchmarkRecord[]): void {
  try {
    localStorage.setItem(STORAGE_KEY_BENCHMARKS, JSON.stringify(records));
  } catch {
    // ignore storage quota errors
  }
}

export function loadDecisions(): SchedulerDecisionRecord[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_DECISIONS);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) return parsed;
    }
  } catch {
    // ignore
  }
  return [];
}

export function saveDecisions(records: SchedulerDecisionRecord[]): void {
  try {
    localStorage.setItem(STORAGE_KEY_DECISIONS, JSON.stringify(records.slice(0, 60)));
  } catch {
    // ignore
  }
}
