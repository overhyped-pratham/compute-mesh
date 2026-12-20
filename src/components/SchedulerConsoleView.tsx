import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Send } from 'lucide-react';
import { WORKLOAD_MAP, WORKLOAD_TEMPLATES } from '../lib/hardwareCatalog';
import {
  evaluateWorkloadAcrossDevices,
  type TrainedGbdtModel,
} from '../lib/mlEngine';
import { analyticalExecTimeMs, analyticalTransferTimeMs } from '../lib/benchmarkDb';
import type {
  DeviceRuntimeState,
  PrecisionType,
  SchedulerDecisionRecord,
  WorkloadCategory,
  WorkloadSubmission,
} from '../lib/runtimeTypes';

interface SchedulerConsoleViewProps {
  deviceStates: Record<string, DeviceRuntimeState>;
  gbdtModel: TrainedGbdtModel | null;
  decisions: SchedulerDecisionRecord[];
  onRecordDecision: (decision: SchedulerDecisionRecord) => void;
  pageable: boolean;
  onTogglePageable: () => void;
  deepViewEnabled: boolean;
  onToggleDeepView: () => void;
  xgbEnabled: boolean;
  onToggleXgb: () => void;
  npuEnabled: boolean;
}

export function SchedulerConsoleView({
  deviceStates,
  gbdtModel,
  decisions,
  onRecordDecision,
  pageable,
  onTogglePageable,
  deepViewEnabled,
  onToggleDeepView,
  xgbEnabled,
  onToggleXgb,
  npuEnabled,
}: SchedulerConsoleViewProps) {
  const [name, setName] = useState('ResNet-18 Batch 16');
  const [category, setCategory] = useState<WorkloadCategory>('cnn_inference');
  const [inputSizeMb, setInputSizeMb] = useState<number>(48);
  const [memoryRequiredMb, setMemoryRequiredMb] = useState<number>(512);
  const [transferSizeMb, setTransferSizeMb] = useState<number>(48);
  const [precision, setPrecision] = useState<PrecisionType>('fp16');
  const [reuseBuffer, setReuseBuffer] = useState<boolean>(false);
  const [isPyTorchTraining, setIsPyTorchTraining] = useState<boolean>(true);

  const handleCategoryChange = (next: WorkloadCategory) => {
    setCategory(next);
    const tpl = WORKLOAD_MAP[next];
    setName(tpl.label);
    setInputSizeMb(tpl.defaultInputMb);
    setMemoryRequiredMb(tpl.defaultMemoryMb);
    setTransferSizeMb(tpl.defaultTransferMb);
    setPrecision(tpl.defaultPrecision);
    setIsPyTorchTraining(tpl.deepViewEligible);
  };

  const previewWorkload = useMemo<WorkloadSubmission>(() => {
    const tpl = WORKLOAD_MAP[category];
    return {
      id: 'preview',
      name: name.trim() || tpl.label,
      category,
      inputSizeMb,
      memoryRequiredMb,
      transferSizeMb,
      estimatedFlops: tpl.flopsPerMb * inputSizeMb,
      precision,
      reuseBuffer,
      isPyTorchTraining,
      createdAt: Date.now(),
    };
  }, [
    name,
    category,
    inputSizeMb,
    memoryRequiredMb,
    transferSizeMb,
    precision,
    reuseBuffer,
    isPyTorchTraining,
  ]);

  const preview = useMemo(
    () =>
      evaluateWorkloadAcrossDevices(previewWorkload, deviceStates, gbdtModel, {
        pageable,
        deepViewEnabled,
        xgbEnabled,
        npuEnabled,
      }),
    [previewWorkload, deviceStates, gbdtModel, pageable, deepViewEnabled, xgbEnabled, npuEnabled],
  );

  const chartData = useMemo(
    () =>
      preview.evaluations
        .filter((e) => e.compatible)
        .map((e) => ({
          device: e.deviceName.replace('NVIDIA ', '').replace(' (2 threads)', ''),
          queue: e.tQueueMs,
          transfer: e.tTransferMs,
          execution: e.tExecutionMs,
          sync: e.tSyncMs,
        })),
    [preview.evaluations],
  );

  const handleDispatch = () => {
    const sel = preview.selected;
    const state = deviceStates[sel.deviceId];
    // Simulate actual execution around ground-truth analytical model with slight variance
    const jitter = 0.93 + Math.random() * 0.14;
    const actualExec =
      analyticalExecTimeMs(
        sel.deviceId,
        previewWorkload.category,
        previewWorkload.inputSizeMb,
        previewWorkload.precision,
        state?.utilizationPct ?? 20,
        state?.thermalThrottled,
      ) * jitter;
    const actualXfer = analyticalTransferTimeMs(
      sel.deviceId,
      previewWorkload.transferSizeMb,
      pageable,
      sel.isBufferReused,
    );
    const actualTotal = actualExec + actualXfer + sel.tQueueMs + sel.tSyncMs;
    const errorPct =
      (Math.abs(sel.tTotalMs - actualTotal) / Math.max(actualTotal, 0.1)) * 100;

    const cpuEval = preview.evaluations.find((e) => e.deviceId === 'cpu_xeon');
    const gpuEval = preview.evaluations.find((e) => e.deviceId === 'gpu_t4');

    const record: SchedulerDecisionRecord = {
      taskId: `task_${Date.now().toString(36)}`,
      workloadName: previewWorkload.name,
      category: previewWorkload.category,
      selectedDeviceId: sel.deviceId,
      selectedDeviceName: sel.deviceName,
      predictor: sel.predictor,
      predictedTotalMs: sel.tTotalMs,
      actualTotalMs: Number(actualTotal.toFixed(3)),
      estimatedExecMs: sel.tExecutionMs,
      estimatedTransferMs: sel.tTransferMs,
      estimatedQueueMs: sel.tQueueMs,
      estimatedSyncMs: sel.tSyncMs,
      predictionErrorPct: Number(errorPct.toFixed(1)),
      speedupVsCpu: cpuEval ? Number((cpuEval.tTotalMs / actualTotal).toFixed(2)) : 1.0,
      speedupVsGpu:
        gpuEval && gpuEval.compatible
          ? Number((gpuEval.tTotalMs / actualTotal).toFixed(2))
          : 1.0,
      rationale: preview.rationale,
      status: sel.compatible ? 'completed' : 'fallback',
      timestamp: Date.now(),
      evaluations: preview.evaluations,
    };

    onRecordDecision(record);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            Scheduler Console
          </h2>
          <p className="mt-0.5 font-mono text-xs text-slate-400">
            T_total = T_queue + T_transfer + T_execution + T_synchronization
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={deepViewEnabled}
              onChange={onToggleDeepView}
              className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900"
            />
            DeepView Adapter
          </label>
          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={xgbEnabled}
              onChange={onToggleXgb}
              className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900"
            />
            XGBoost (GBDT)
          </label>
          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={pageable}
              onChange={onTogglePageable}
              className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900"
            />
            Pageable H2D (4.8 GB/s)
          </label>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Workload Submission Form */}
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-5 lg:col-span-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Submit Workload
          </h3>
          <p className="mt-0.5 text-xs text-slate-400">
            Profile workload parameters to inspect live device cost evaluations
          </p>

          <div className="mt-4 space-y-3.5 text-xs">
            <div>
              <label className="mb-1 block text-slate-400">Workload Category</label>
              <select
                value={category}
                onChange={(e) => handleCategoryChange(e.target.value as WorkloadCategory)}
                className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                {WORKLOAD_TEMPLATES.map((w) => (
                  <option key={w.id} value={w.id}>
                    {w.label} ({w.categoryLabel})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="mb-1 block text-slate-400">Task Name</label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100 focus:border-blue-500 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Input Size (MB)</label>
                <input
                  type="number"
                  min={1}
                  max={2048}
                  value={inputSizeMb}
                  onChange={(e) => setInputSizeMb(Math.max(1, Number(e.target.value)))}
                  className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-slate-100 focus:border-blue-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Transfer Size (MB)</label>
                <input
                  type="number"
                  min={0}
                  max={2048}
                  value={transferSizeMb}
                  onChange={(e) => setTransferSizeMb(Math.max(0, Number(e.target.value)))}
                  className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-slate-100 focus:border-blue-500 focus:outline-none"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Memory Required (MB)</label>
                <input
                  type="number"
                  min={16}
                  max={16384}
                  value={memoryRequiredMb}
                  onChange={(e) => setMemoryRequiredMb(Math.max(16, Number(e.target.value)))}
                  className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-slate-100 focus:border-blue-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Precision</label>
                <select
                  value={precision}
                  onChange={(e) => setPrecision(e.target.value as PrecisionType)}
                  className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-2 font-mono uppercase text-slate-100 focus:border-blue-500 focus:outline-none"
                >
                  <option value="fp32">FP32</option>
                  <option value="fp16">FP16</option>
                  <option value="int8">INT8</option>
                </select>
              </div>
            </div>

            <div className="flex flex-wrap gap-4 pt-1 text-slate-300">
              <label className="inline-flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={reuseBuffer}
                  onChange={(e) => setReuseBuffer(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900"
                />
                Reuse Device Buffer
              </label>
              <label className="inline-flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={isPyTorchTraining}
                  onChange={(e) => setIsPyTorchTraining(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900"
                />
                PyTorch DL Workload
              </label>
            </div>

            <button
              type="button"
              onClick={handleDispatch}
              className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-md bg-blue-600 px-4 py-2.5 text-xs font-medium text-white hover:bg-blue-500"
            >
              <Send className="h-3.5 w-3.5" />
              Dispatch to {preview.selected.deviceName}
            </button>
          </div>
        </div>

        {/* Live Cost Breakdown Chart + Rationale */}
        <div className="flex flex-col justify-between rounded-lg border border-slate-800 bg-[#111827] p-5 lg:col-span-7">
          <div>
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Live Device Cost Comparison
                </h3>
                <p className="text-xs text-slate-400">
                  Predicted total cost across feasible hardware targets (ms, lower wins)
                </p>
              </div>
              <div className="text-right">
                <div className="font-mono text-xs text-blue-400">
                  {preview.selected.predictorCaseLabel}
                </div>
                <div className="font-mono text-lg font-semibold tabular-nums text-slate-100">
                  {preview.selected.tTotalMs.toFixed(2)} ms
                </div>
              </div>
            </div>

            <div className="mt-4 h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    type="number"
                    tick={{ fontSize: 11, fill: '#94a3b8' }}
                    axisLine={{ stroke: '#1e293b' }}
                    tickLine={false}
                    unit=" ms"
                  />
                  <YAxis
                    type="category"
                    dataKey="device"
                    width={130}
                    tick={{ fontSize: 11, fill: '#cbd5e1' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: '1px solid #334155',
                      borderRadius: '6px',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Bar dataKey="queue" name="Queue" stackId="cost" fill="#64748b" />
                  <Bar dataKey="transfer" name="Transfer" stackId="cost" fill="#d97706" />
                  <Bar dataKey="execution" name="Execution" stackId="cost" fill="#3b82f6" />
                  <Bar dataKey="sync" name="Sync" stackId="cost" fill="#10b981" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="mt-4 border-t border-slate-800 pt-4">
            <div className="text-xs font-medium text-slate-300">
              Scheduling Rationale
            </div>
            <p className="mt-1 text-xs leading-relaxed text-slate-400">
              {preview.rationale}
            </p>
          </div>
        </div>
      </div>

      {/* Candidate Device Evaluation Matrix */}
      <div className="rounded-lg border border-slate-800 bg-[#111827]">
        <div className="border-b border-slate-800 px-5 py-3.5">
          <h3 className="text-sm font-semibold text-slate-100">
            Feasibility &amp; Cost Evaluation Table
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
              <tr>
                <th className="px-5 py-2.5 font-medium">Device</th>
                <th className="px-4 py-2.5 font-medium">Predictor Path</th>
                <th className="px-4 py-2.5 text-right font-medium">Queue</th>
                <th className="px-4 py-2.5 text-right font-medium">Transfer</th>
                <th className="px-4 py-2.5 text-right font-medium">Exec</th>
                <th className="px-4 py-2.5 text-right font-medium">Sync</th>
                <th className="px-4 py-2.5 text-right font-medium">Total (ms)</th>
                <th className="px-5 py-2.5 font-medium">Status / Constraints</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {preview.evaluations.map((e) => {
                const isWinner = e.deviceId === preview.selected.deviceId && e.compatible;
                return (
                  <tr
                    key={e.deviceId}
                    className={isWinner ? 'bg-blue-500/10' : 'hover:bg-slate-800/40'}
                  >
                    <td className="px-5 py-2.5 font-medium text-slate-200">
                      {e.deviceName}
                    </td>
                    <td className="px-4 py-2.5 text-slate-400">
                      {e.predictorCaseLabel}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                      {e.tQueueMs.toFixed(2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-amber-400">
                      {e.tTransferMs.toFixed(2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-200">
                      {e.tExecutionMs.toFixed(2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-400">
                      {e.tSyncMs.toFixed(2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold tabular-nums text-slate-100">
                      {e.compatible ? e.tTotalMs.toFixed(2) : '—'}
                    </td>
                    <td className="px-5 py-2.5">
                      {e.compatible ? (
                        <span
                          className={
                            isWinner ? 'font-medium text-blue-400' : 'text-emerald-400'
                          }
                        >
                          {isWinner ? 'Selected (lowest cost)' : 'Feasible'}
                        </span>
                      ) : (
                        <span className="text-rose-400">
                          {e.incompatibilityReasons[0]}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Dispatched Task Decision Log */}
      {decisions.length > 0 && (
        <div className="rounded-lg border border-slate-800 bg-[#111827]">
          <div className="border-b border-slate-800 px-5 py-3.5">
            <h3 className="text-sm font-semibold text-slate-100">
              Dispatched Task History ({decisions.length})
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
                <tr>
                  <th className="px-5 py-2.5 font-medium">Task</th>
                  <th className="px-4 py-2.5 font-medium">Device</th>
                  <th className="px-4 py-2.5 font-medium">Predictor</th>
                  <th className="px-4 py-2.5 text-right font-medium">Predicted</th>
                  <th className="px-4 py-2.5 text-right font-medium">Actual</th>
                  <th className="px-4 py-2.5 text-right font-medium">Error</th>
                  <th className="px-5 py-2.5 text-right font-medium">vs CPU / vs T4</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {decisions.slice(0, 15).map((d) => (
                  <tr key={d.taskId} className="hover:bg-slate-800/40">
                    <td className="px-5 py-2.5 font-medium text-slate-200">
                      {d.workloadName}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-blue-400">
                      {d.selectedDeviceName}
                    </td>
                    <td className="px-4 py-2.5 text-slate-400">{d.predictor}</td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                      {d.predictedTotalMs.toFixed(2)} ms
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-100">
                      {d.actualTotalMs.toFixed(2)} ms
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-400">
                      {d.predictionErrorPct.toFixed(1)}%
                    </td>
                    <td className="px-5 py-2.5 text-right font-mono tabular-nums text-emerald-400">
                      {d.speedupVsCpu.toFixed(2)}× / {d.speedupVsGpu.toFixed(2)}×
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
