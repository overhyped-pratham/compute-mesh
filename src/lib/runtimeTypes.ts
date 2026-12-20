/**
 * ComputeMesh v1.1 domain schema matching PRD Section 15 (Database Tables)
 * and Sections 6-14 runtime modules.
 */

export type DataTag = 'measured' | 'spec' | 'modelled' | 'simulated';
export type PrecisionType = 'fp32' | 'fp16' | 'int8';
export type DeviceCategory = 'cpu' | 'gpu' | 'npu';

export type WorkloadCategory =
  | 'vector_add'
  | 'matmul'
  | 'image_resize'
  | 'cnn_inference'
  | 'array_reduction'
  | 'json_parse'
  | 'memory_copy'
  | 'multistage_pipeline';

export interface HardwareDeviceSpec {
  readonly id: string;
  readonly name: string;
  readonly vendor: string;
  readonly type: DeviceCategory;
  readonly architecture: string;
  readonly computeCapability: string;
  readonly coresOrUnits: string;
  readonly memoryMb: number;
  readonly memoryBandwidthGbps: number;
  readonly h2dBandwidthGbps: number;
  readonly d2hBandwidthGbps: number;
  readonly h2dPageableGbps: number;
  readonly setupLatencyMs: number;
  readonly supportedPrecisions: readonly PrecisionType[];
  readonly supportedCategories: readonly WorkloadCategory[];
  readonly backend: string;
  readonly deepViewSupported: boolean;
  readonly deepViewNote: string;
  readonly tdpWatts: number;
  readonly maxClockMhz: number;
  readonly thermalThrottleC: number;
  readonly dataTag: DataTag;
  readonly specNotes: string;
}

export interface DeviceRuntimeState {
  id: string;
  available: boolean;
  utilizationPct: number;
  memoryUsedMb: number;
  temperatureC: number;
  clockMhz: number;
  powerWatts: number;
  queueLength: number;
  thermalThrottled: boolean;
  bufferCacheMb: number;
}

export interface TelemetryPoint {
  timeLabel: string;
  timestamp: number;
  cpuUtil: number;
  gpuUtil: number;
  npuUtil: number;
  ramUtil: number;
  vramUtil: number;
  cpuTempC: number;
  gpuTempC: number;
  storagePct: number;
  networkMbps: number;
  gpuPowerW: number;
  gpuClockMhz: number;
}

export interface WorkloadTemplate {
  readonly id: WorkloadCategory;
  readonly label: string;
  readonly categoryLabel: string;
  readonly description: string;
  readonly defaultInputMb: number;
  readonly defaultMemoryMb: number;
  readonly defaultPrecision: PrecisionType;
  readonly defaultTransferMb: number;
  readonly flopsPerMb: number;
  readonly parallelism: 'high' | 'medium' | 'low';
  readonly deepViewEligible: boolean;
  readonly supportsBufferReuse: boolean;
  readonly cpuBiasReason: string;
}

export interface WorkloadSubmission {
  id: string;
  name: string;
  category: WorkloadCategory;
  inputSizeMb: number;
  memoryRequiredMb: number;
  transferSizeMb: number;
  estimatedFlops: number;
  precision: PrecisionType;
  reuseBuffer: boolean;
  isPyTorchTraining: boolean;
  createdAt: number;
}

export interface BenchmarkRecord {
  id: string;
  deviceId: string;
  workloadCategory: WorkloadCategory;
  workloadName: string;
  inputSizeMb: number;
  memoryRequiredMb: number;
  transferSizeMb: number;
  estimatedFlops: number;
  precision: PrecisionType;
  executionTimeMs: number;
  transferTimeMs: number;
  throughputOpsPerS: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
  cpuUtilSnapshot: number;
  gpuUtilSnapshot: number;
  queueLengthSnapshot: number;
  runtimeConfig: string;
  sourceTag: DataTag;
  timestamp: number;
}

export type PredictorKind =
  | 'deepview_predict'
  | 'xgboost_gbdt'
  | 'analytical_cost'
  | 'conservative_fallback';

export interface DeviceCostEvaluation {
  deviceId: string;
  deviceName: string;
  deviceType: DeviceCategory;
  compatible: boolean;
  incompatibilityReasons: string[];
  predictor: PredictorKind;
  predictorCaseLabel: string;
  confidencePct: number;
  tQueueMs: number;
  tTransferMs: number;
  tExecutionMs: number;
  tSyncMs: number;
  tTotalMs: number;
  isBufferReused: boolean;
  thermalPenaltyApplied: boolean;
  dataTag: DataTag;
}

export interface SchedulerDecisionRecord {
  taskId: string;
  workloadName: string;
  category: WorkloadCategory;
  selectedDeviceId: string;
  selectedDeviceName: string;
  predictor: PredictorKind;
  predictedTotalMs: number;
  actualTotalMs: number;
  estimatedExecMs: number;
  estimatedTransferMs: number;
  estimatedQueueMs: number;
  estimatedSyncMs: number;
  predictionErrorPct: number;
  speedupVsCpu: number;
  speedupVsGpu: number;
  rationale: string;
  status: 'completed' | 'fallback' | 'queued';
  timestamp: number;
  evaluations: DeviceCostEvaluation[];
}

export interface PredictionActualPoint {
  id: string;
  deviceId: string;
  category: WorkloadCategory;
  inputSizeMb: number;
  precision: PrecisionType;
  actualMs: number;
  predictedMs: number;
  errorMs: number;
  apePct: number;
}

export interface FeatureImportanceItem {
  feature: string;
  label: string;
  importancePct: number;
}

export interface ModelEvaluationSnapshot {
  version: string;
  trainedAt: number;
  trainSamples: number;
  testSamples: number;
  maeMs: number;
  rmseMs: number;
  mapePct: number;
  r2Score: number;
  meetsTargetMape: boolean;
  treeCount: number;
  learningRate: number;
  maxDepth: number;
  featureImportances: FeatureImportanceItem[];
  testPoints: PredictionActualPoint[];
}

export interface DeepViewProfileRow {
  gpuName: string;
  architecture: string;
  supported: boolean;
  statusLabel: string;
  notes: string;
}
