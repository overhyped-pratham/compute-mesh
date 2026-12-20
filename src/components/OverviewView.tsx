import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Pause, Play, Flame } from 'lucide-react';
import { HARDWARE_CATALOG } from '../lib/hardwareCatalog';
import type {
  DeviceRuntimeState,
  SchedulerDecisionRecord,
  TelemetryPoint,
} from '../lib/runtimeTypes';

interface OverviewViewProps {
  telemetry: TelemetryPoint[];
  deviceStates: Record<string, DeviceRuntimeState>;
  streaming: boolean;
  onToggleStreaming: () => void;
  onToggleThermalStress: () => void;
  thermalStressActive: boolean;
  decisions: SchedulerDecisionRecord[];
  activeModelMape: number;
  benchmarkCount: number;
  onNavigate: (tab: 'scheduler' | 'ml' | 'benchmarks' | 'dag') => void;
}

function MeterBar({
  label,
  valuePct,
  meta,
  colorClass,
}: {
  label: string;
  valuePct: number;
  meta: string;
  colorClass: string;
}) {
  const clamped = Math.max(0, Math.min(100, valuePct));
  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between text-xs">
        <span className="font-medium text-slate-300">{label}</span>
        <span className="font-mono tabular-nums text-slate-400">{meta}</span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-sm bg-slate-800">
        <div
          className={`h-full transition-all duration-300 ${colorClass}`}
          style={{ width: `${clamped}%` }}
        />
      </div>
    </div>
  );
}

export function OverviewView({
  telemetry,
  deviceStates,
  streaming,
  onToggleStreaming,
  onToggleThermalStress,
  thermalStressActive,
  decisions,
  activeModelMape,
  benchmarkCount,
  onNavigate,
}: OverviewViewProps) {
  const latest = telemetry[telemetry.length - 1];
  const cpuState = deviceStates.cpu_xeon;
  const gpuState = deviceStates.gpu_t4;
  const availableCount = Object.values(deviceStates).filter((s) => s.available).length;
  const totalQueue = Object.values(deviceStates).reduce(
    (s, d) => s + d.queueLength,
    0,
  );

  return (
    <div className="space-y-6">
      {/* Header row with telemetry provenance & live controls */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            System Vitals
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Simulated telemetry modeled after OMEN System Vitals · Calibrated to Colab Tesla T4 &amp; 2-thread Xeon
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={onToggleThermalStress}
            className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
              thermalStressActive
                ? 'border-amber-500/60 bg-amber-500/10 text-amber-300'
                : 'border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800'
            }`}
          >
            <Flame className="h-3.5 w-3.5" />
            {thermalStressActive ? 'Thermal Load: High' : 'Simulate Thermal Load'}
          </button>
          <button
            type="button"
            onClick={onToggleStreaming}
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:bg-slate-800"
          >
            {streaming ? (
              <>
                <Pause className="h-3.5 w-3.5" />
                Pause Stream
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5" />
                Resume Stream
              </>
            )}
          </button>
        </div>
      </div>

      {/* Primary KPI Strip (60-30-10 calm dark metrics, no pills, hairline grid) */}
      <div className="grid grid-cols-2 divide-y divide-slate-800 rounded-lg border border-slate-800 bg-[#111827] lg:grid-cols-4 lg:divide-x lg:divide-y-0">
        <div className="p-5">
          <div className="text-xs text-slate-400">CPU Utilization</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-3xl font-semibold tabular-nums text-slate-100">
              {latest?.cpuUtil ?? 0}%
            </span>
            <span className="font-mono text-xs tabular-nums text-slate-400">
              {latest?.cpuTempC ?? 0}°C
            </span>
          </div>
          <div className="mt-2 text-xs text-slate-500">
            Intel Xeon · 2 threads · {cpuState?.clockMhz ?? 2200} MHz
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-400">GPU Utilization (T4)</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-3xl font-semibold tabular-nums text-blue-400">
              {latest?.gpuUtil ?? 0}%
            </span>
            <span
              className={`font-mono text-xs tabular-nums ${
                (latest?.gpuTempC ?? 0) >= 80 ? 'text-amber-400' : 'text-slate-400'
              }`}
            >
              {latest?.gpuTempC ?? 0}°C
            </span>
          </div>
          <div className="mt-2 text-xs text-slate-500">
            {latest?.gpuPowerW ?? 0} W · {gpuState?.clockMhz ?? 1590} MHz
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-400">Memory Footprint</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-3xl font-semibold tabular-nums text-slate-100">
              {latest?.vramUtil ?? 0}%
            </span>
            <span className="text-xs text-slate-400">VRAM</span>
          </div>
          <div className="mt-2 font-mono text-xs tabular-nums text-slate-500">
            RAM {latest?.ramUtil ?? 0}% · Storage {latest?.storagePct ?? 41}%
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-400">Runtime Queue &amp; Model</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="font-mono text-3xl font-semibold tabular-nums text-slate-100">
              {availableCount}/{HARDWARE_CATALOG.length}
            </span>
            <span className="text-xs text-slate-400">devices ready</span>
          </div>
          <div className="mt-2 font-mono text-xs tabular-nums text-slate-500">
            {totalQueue} queued · GBDT MAPE {activeModelMape.toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Live Utilization Waveform + System Vitals Meters */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-5 lg:col-span-8">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Utilization &amp; Thermal Telemetry
              </h3>
              <p className="text-xs text-slate-400">
                Rolling 20-sample window · CPU vs Tesla T4 GPU vs NPU Adapter (simulated)
              </p>
            </div>
            <div className="flex items-center gap-4 text-xs text-slate-400">
              <span className="flex items-center gap-1.5">
                <span className="inline-block h-2 w-2 rounded-sm bg-blue-500" />
                GPU
              </span>
              <span className="flex items-center gap-1.5">
                <span className="inline-block h-2 w-2 rounded-sm bg-slate-400" />
                CPU
              </span>
              <span className="flex items-center gap-1.5">
                <span className="inline-block h-2 w-2 rounded-sm bg-emerald-500" />
                NPU
              </span>
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart
                data={telemetry}
                margin={{ top: 6, right: 8, left: -12, bottom: 0 }}
              >
                <defs>
                  <linearGradient id="gpuFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.28} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.0} />
                  </linearGradient>
                  <linearGradient id="cpuFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#94a3b8" stopOpacity={0.2} />
                    <stop offset="95%" stopColor="#94a3b8" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="timeLabel"
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  axisLine={{ stroke: '#1e293b' }}
                  tickLine={false}
                />
                <YAxis
                  domain={[0, 100]}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  axisLine={false}
                  tickLine={false}
                  unit="%"
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#e2e8f0',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="gpuUtil"
                  name="GPU (T4) %"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  fill="url(#gpuFill)"
                  isAnimationActive={false}
                />
                <Area
                  type="monotone"
                  dataKey="cpuUtil"
                  name="CPU %"
                  stroke="#94a3b8"
                  strokeWidth={1.75}
                  fill="url(#cpuFill)"
                  isAnimationActive={false}
                />
                <Area
                  type="monotone"
                  dataKey="npuUtil"
                  name="NPU (sim) %"
                  stroke="#10b981"
                  strokeWidth={1.5}
                  fill="none"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-lg border border-slate-800 bg-[#111827] p-5 lg:col-span-4">
          <div className="space-y-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Subsystem Vitals
              </h3>
              <p className="text-xs text-slate-400">
                Current headroom for scheduler feasibility checks
              </p>
            </div>
            <MeterBar
              label="Host RAM (12.7 GB)"
              valuePct={latest?.ramUtil ?? 0}
              meta={`${latest?.ramUtil ?? 0}%`}
              colorClass="bg-slate-400"
            />
            <MeterBar
              label="Tesla T4 VRAM (16 GB)"
              valuePct={latest?.vramUtil ?? 0}
              meta={`${Math.round(deviceStates.gpu_t4?.memoryUsedMb ?? 0)} MB`}
              colorClass="bg-blue-500"
            />
            <MeterBar
              label="GPU Thermal Margin"
              valuePct={((latest?.gpuTempC ?? 45) / 90) * 100}
              meta={`${latest?.gpuTempC ?? 45}°C / 82°C throttle`}
              colorClass={
                (latest?.gpuTempC ?? 45) >= 80 ? 'bg-amber-500' : 'bg-emerald-500'
              }
            />
            <MeterBar
              label="Storage I/O Usage"
              valuePct={latest?.storagePct ?? 41}
              meta={`${latest?.storagePct ?? 41}%`}
              colorClass="bg-slate-500"
            />
            <MeterBar
              label="Network Throughput"
              valuePct={Math.min(100, ((latest?.networkMbps ?? 120) / 1000) * 100)}
              meta={`${latest?.networkMbps ?? 120} Mbps`}
              colorClass="bg-sky-500"
            />
          </div>

          <div className="mt-5 flex flex-wrap gap-2 border-t border-slate-800 pt-4">
            <button
              type="button"
              onClick={() => onNavigate('scheduler')}
              className="flex-1 rounded-md bg-blue-600 px-3 py-2 text-xs font-medium text-white hover:bg-blue-500"
            >
              Open Scheduler
            </button>
            <button
              type="button"
              onClick={() => onNavigate('dag')}
              className="flex-1 rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              Inspect DAG
            </button>
          </div>
        </div>
      </div>

      {/* Recent Decisions & Runtime Readiness */}
      <div className="rounded-lg border border-slate-800 bg-[#111827]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-5 py-3.5">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Recent Scheduler Decisions
            </h3>
            <p className="text-xs text-slate-400">
              {decisions.length} logged decisions · {benchmarkCount} empirical benchmark rows stored locally
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs">
            <button
              type="button"
              onClick={() => onNavigate('benchmarks')}
              className="font-medium text-blue-400 hover:text-blue-300"
            >
              Run Benchmark
            </button>
            <button
              type="button"
              onClick={() => onNavigate('ml')}
              className="font-medium text-blue-400 hover:text-blue-300"
            >
              ML Performance Lab
            </button>
          </div>
        </div>

        {decisions.length === 0 ? (
          <div className="px-5 py-10 text-center">
            <p className="text-sm text-slate-300">
              No workloads submitted yet in this session.
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Submit a workload in the Scheduler Console to see unified prediction costs and device rationale.
            </p>
            <button
              type="button"
              onClick={() => onNavigate('scheduler')}
              className="mt-4 rounded-md bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-500"
            >
              Submit First Workload
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
                <tr>
                  <th className="px-5 py-2.5 font-medium">Workload</th>
                  <th className="px-4 py-2.5 font-medium">Selected Device</th>
                  <th className="px-4 py-2.5 font-medium">Predictor</th>
                  <th className="px-4 py-2.5 text-right font-medium">Predicted (ms)</th>
                  <th className="px-4 py-2.5 text-right font-medium">Actual (ms)</th>
                  <th className="px-4 py-2.5 text-right font-medium">Error</th>
                  <th className="px-5 py-2.5 text-right font-medium">Speedup vs CPU</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {decisions.slice(0, 6).map((d) => (
                  <tr key={d.taskId} className="hover:bg-slate-800/40">
                    <td className="px-5 py-2.5 font-medium text-slate-200">
                      {d.workloadName}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-blue-400">
                      {d.selectedDeviceName}
                    </td>
                    <td className="px-4 py-2.5 text-slate-400">{d.predictor}</td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                      {d.predictedTotalMs.toFixed(2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-100">
                      {d.actualTotalMs.toFixed(2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-400">
                      {d.predictionErrorPct.toFixed(1)}%
                    </td>
                    <td className="px-5 py-2.5 text-right font-mono tabular-nums text-emerald-400">
                      {d.speedupVsCpu.toFixed(2)}×
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
