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
import { Download, Play, RotateCcw } from 'lucide-react';
import { HARDWARE_CATALOG, WORKLOAD_MAP, WORKLOAD_TEMPLATES } from '../lib/hardwareCatalog';
import { analyticalExecTimeMs, analyticalTransferTimeMs } from '../lib/benchmarkDb';
import type {
  BenchmarkRecord,
  DeviceRuntimeState,
  PrecisionType,
  WorkloadCategory,
} from '../lib/runtimeTypes';

interface BenchmarkLabViewProps {
  benchmarks: BenchmarkRecord[];
  deviceStates: Record<string, DeviceRuntimeState>;
  onAddBenchmark: (record: BenchmarkRecord) => void;
  onResetBenchmarks: () => void;
  pageable: boolean;
}

export function BenchmarkLabView({
  benchmarks,
  deviceStates,
  onAddBenchmark,
  onResetBenchmarks,
  pageable,
}: BenchmarkLabViewProps) {
  const [deviceId, setDeviceId] = useState<string>('gpu_t4');
  const [category, setCategory] = useState<WorkloadCategory>('matmul');
  const [inputSizeMb, setInputSizeMb] = useState<number>(64);
  const [precision, setPrecision] = useState<PrecisionType>('fp32');
  const [running, setRunning] = useState<boolean>(false);
  const [filterDevice, setFilterDevice] = useState<string>('all');
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [runError, setRunError] = useState<string | null>(null);

  const handleRunBenchmark = () => {
    setRunError(null);
    const dev = HARDWARE_CATALOG.find((d) => d.id === deviceId);
    const tpl = WORKLOAD_MAP[category];
    if (!dev || !tpl) return;
    if (!dev.supportedCategories.includes(category)) {
      setRunError(`${dev.name} does not support ${tpl.label} (${tpl.categoryLabel}).`);
      return;
    }
    if (!dev.supportedPrecisions.includes(precision)) {
      setRunError(`${dev.name} does not support ${precision.toUpperCase()} precision.`);
      return;
    }

    setRunning(true);
    window.setTimeout(() => {
      const state = deviceStates[dev.id];
      const util = state?.utilizationPct ?? 20;
      const noise = 0.94 + Math.random() * 0.12;
      const execMs =
        analyticalExecTimeMs(
          dev.id,
          category,
          inputSizeMb,
          precision,
          util,
          state?.thermalThrottled,
        ) * noise;
      const xferSize = dev.type === 'cpu' ? 0 : inputSizeMb;
      const xferMs =
        analyticalTransferTimeMs(dev.id, xferSize, pageable, false) *
        (0.96 + Math.random() * 0.08);
      const totalMs = execMs + xferMs;

      const rec: BenchmarkRecord = {
        id: `bm_user_${Date.now()}`,
        deviceId: dev.id,
        workloadCategory: category,
        workloadName: `${tpl.label} (${inputSizeMb} MB, user run)`,
        inputSizeMb,
        memoryRequiredMb: Math.round(inputSizeMb * (category === 'cnn_inference' ? 6 : 3)),
        transferSizeMb: xferSize,
        estimatedFlops: tpl.flopsPerMb * inputSizeMb,
        precision,
        executionTimeMs: Number(execMs.toFixed(3)),
        transferTimeMs: Number(xferMs.toFixed(3)),
        throughputOpsPerS: Number((1000 / Math.max(totalMs, 0.1)).toFixed(2)),
        p50LatencyMs: Number(totalMs.toFixed(3)),
        p95LatencyMs: Number((totalMs * (1.07 + Math.random() * 0.1)).toFixed(3)),
        cpuUtilSnapshot: deviceStates.cpu_xeon?.utilizationPct ?? 20,
        gpuUtilSnapshot: deviceStates.gpu_t4?.utilizationPct ?? 20,
        queueLengthSnapshot: state?.queueLength ?? 0,
        runtimeConfig:
          dev.type === 'npu'
            ? 'Simulated NPU Adapter'
            : `${dev.backend} · ${pageable ? 'Pageable' : 'Pinned'}`,
        sourceTag: dev.type === 'npu' ? 'simulated' : 'modelled',
        timestamp: Date.now(),
      };
      onAddBenchmark(rec);
      setRunning(false);
    }, 180);
  };

  const chartData = useMemo(() => {
    const groups = new Map<
      string,
      { label: string; execSum: number; xferSum: number; count: number }
    >();
    for (const r of benchmarks) {
      if (r.workloadCategory !== category) continue;
      const dev = HARDWARE_CATALOG.find((d) => d.id === r.deviceId);
      const key = dev ? dev.name : r.deviceId;
      const existing = groups.get(key) ?? {
        label: key.replace('NVIDIA ', '').replace(' (2 threads)', ''),
        execSum: 0,
        xferSum: 0,
        count: 0,
      };
      existing.execSum += r.executionTimeMs;
      existing.xferSum += r.transferTimeMs;
      existing.count += 1;
      groups.set(key, existing);
    }
    return Array.from(groups.values()).map((g) => ({
      device: g.label,
      executionMs: Number((g.execSum / g.count).toFixed(2)),
      transferMs: Number((g.xferSum / g.count).toFixed(2)),
    }));
  }, [benchmarks, category]);

  const filteredRows = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    return benchmarks
      .filter((r) => (filterDevice === 'all' ? true : r.deviceId === filterDevice))
      .filter((r) =>
        q
          ? r.workloadName.toLowerCase().includes(q) ||
            r.workloadCategory.toLowerCase().includes(q) ||
            r.sourceTag.toLowerCase().includes(q)
          : true,
      )
      .slice()
      .sort((a, b) => b.timestamp - a.timestamp);
  }, [benchmarks, filterDevice, searchTerm]);

  const handleExportCsv = () => {
    const header =
      'id,device_id,category,input_mb,precision,exec_ms,transfer_ms,p50_ms,p95_ms,throughput_ops_s,source_tag';
    const lines = filteredRows.map((r) =>
      [
        r.id,
        r.deviceId,
        r.workloadCategory,
        r.inputSizeMb,
        r.precision,
        r.executionTimeMs,
        r.transferTimeMs,
        r.p50LatencyMs,
        r.p95LatencyMs,
        r.throughputOpsPerS,
        r.sourceTag,
      ].join(','),
    );
    const blob = new Blob([[header, ...lines].join('\n')], {
      type: 'text/csv;charset=utf-8;',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'computemesh_benchmarks.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            Benchmark Lab
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Empirical benchmark store persisted locally ({benchmarks.length} records) · Feeds the ML Performance Lab regressor
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onResetBenchmarks}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Seed DB
          </button>
          <button
            type="button"
            onClick={handleExportCsv}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </button>
        </div>
      </div>

      {/* Runner Form + Comparison Chart */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-5 lg:col-span-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Run Calibrated Benchmark
          </h3>
          <p className="mt-0.5 text-xs text-slate-400">
            Measures modelled execution + PCIe transfer latency and saves P50/P95 results
          </p>

          <div className="mt-4 space-y-3.5 text-xs">
            <div>
              <label className="mb-1 block text-slate-400">Target Device</label>
              <select
                value={deviceId}
                onChange={(e) => setDeviceId(e.target.value)}
                className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                {HARDWARE_CATALOG.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.dataTag})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="mb-1 block text-slate-400">Workload</label>
              <select
                value={category}
                onChange={(e) => setCategory(e.target.value as WorkloadCategory)}
                className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                {WORKLOAD_TEMPLATES.map((w) => (
                  <option key={w.id} value={w.id}>
                    {w.label} — {w.categoryLabel}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Input Size (MB)</label>
                <select
                  value={inputSizeMb}
                  onChange={(e) => setInputSizeMb(Number(e.target.value))}
                  className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-slate-100 focus:border-blue-500 focus:outline-none"
                >
                  {[16, 32, 64, 128, 256, 512].map((sz) => (
                    <option key={sz} value={sz}>
                      {sz} MB
                    </option>
                  ))}
                </select>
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

            {runError && (
              <div className="rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
                {runError}
              </div>
            )}

            <button
              type="button"
              onClick={handleRunBenchmark}
              disabled={running}
              className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-md bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-500 disabled:opacity-60"
            >
              <Play className="h-3.5 w-3.5" />
              {running ? 'Running Benchmark…' : 'Execute & Record Benchmark'}
            </button>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-5 lg:col-span-7">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-slate-100">
              Mean Latency Breakdown — {WORKLOAD_MAP[category].label}
            </h3>
            <p className="text-xs text-slate-400">
              Stacked execution + host-device transfer time across recorded devices (ms, lower is better)
            </p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                margin={{ top: 8, right: 12, left: -8, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="device"
                  tick={{ fontSize: 11, fill: '#94a3b8' }}
                  axisLine={{ stroke: '#1e293b' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#94a3b8' }}
                  axisLine={false}
                  tickLine={false}
                  unit=" ms"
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
                <Bar
                  dataKey="executionMs"
                  name="Execution (ms)"
                  stackId="a"
                  fill="#3b82f6"
                  radius={[0, 0, 0, 0]}
                />
                <Bar
                  dataKey="transferMs"
                  name="Transfer (ms)"
                  stackId="a"
                  fill="#d97706"
                  radius={[3, 3, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Benchmark Records Table */}
      <div className="rounded-lg border border-slate-800 bg-[#111827]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-3.5">
          <div className="flex flex-wrap items-center gap-3">
            <h3 className="text-sm font-semibold text-slate-100">
              Stored Benchmark Database
            </h3>
            <span className="text-xs text-slate-500">
              Showing {Math.min(filteredRows.length, 40)} of {filteredRows.length} rows
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Filter workload or tag…"
              className="rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none"
            />
            <select
              value={filterDevice}
              onChange={(e) => setFilterDevice(e.target.value)}
              className="rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 focus:border-blue-500 focus:outline-none"
            >
              <option value="all">All devices</option>
              {HARDWARE_CATALOG.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
              <tr>
                <th className="px-5 py-2.5 font-medium">Workload</th>
                <th className="px-4 py-2.5 font-medium">Device</th>
                <th className="px-4 py-2.5 font-medium">Prec</th>
                <th className="px-4 py-2.5 text-right font-medium">Size</th>
                <th className="px-4 py-2.5 text-right font-medium">Exec (ms)</th>
                <th className="px-4 py-2.5 text-right font-medium">Xfer (ms)</th>
                <th className="px-4 py-2.5 text-right font-medium">P50 / P95</th>
                <th className="px-4 py-2.5 text-right font-medium">Ops/s</th>
                <th className="px-5 py-2.5 font-medium">Source</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {filteredRows.slice(0, 40).map((r) => (
                <tr key={r.id} className="hover:bg-slate-800/40">
                  <td className="px-5 py-2.5 text-slate-200">{r.workloadName}</td>
                  <td className="px-4 py-2.5 font-mono text-slate-400">
                    {r.deviceId}
                  </td>
                  <td className="px-4 py-2.5 font-mono uppercase text-slate-400">
                    {r.precision}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                    {r.inputSizeMb} MB
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-100">
                    {r.executionTimeMs.toFixed(2)}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-amber-400">
                    {r.transferTimeMs.toFixed(2)}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                    {r.p50LatencyMs.toFixed(2)} / {r.p95LatencyMs.toFixed(2)}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                    {r.throughputOpsPerS.toFixed(1)}
                  </td>
                  <td
                    className={`px-5 py-2.5 font-mono ${
                      r.sourceTag === 'measured'
                        ? 'text-emerald-400'
                        : r.sourceTag === 'simulated'
                          ? 'text-amber-400'
                          : 'text-slate-400'
                    }`}
                  >
                    {r.sourceTag}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
