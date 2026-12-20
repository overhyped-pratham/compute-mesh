import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { SensitivityRow } from '../lib/experiments';

interface SensitivityViewProps {
  rows: SensitivityRow[];
  activeGraphName: string;
}

export function SensitivityView({
  rows,
  activeGraphName,
}: SensitivityViewProps) {
  const bwRows = rows.filter(
    (r) => r.graph === activeGraphName && r.sweepParam === 'bandwidth_scale',
  );
  const cpuRows = rows.filter(
    (r) => r.graph === activeGraphName && r.sweepParam === 'cpu_speed_scale',
  );

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-5">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-slate-100">
              Bandwidth Scale Sweep ({activeGraphName})
            </h3>
            <p className="text-xs text-slate-400">
              PCIe transfer bandwidth multiplied by [0.25×, 0.5×, 1.0×, 2.0×]
            </p>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={bwRows} margin={{ top: 8, right: 16, left: -4, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="factor"
                  tickFormatter={(v) => `${v}×`}
                  tick={{ fontSize: 11, fill: '#94a3b8' }}
                  axisLine={{ stroke: '#1e293b' }}
                  tickLine={false}
                />
                <YAxis
                  yAxisId="left"
                  tick={{ fontSize: 11, fill: '#60a5fa' }}
                  axisLine={false}
                  tickLine={false}
                  width={46}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  tick={{ fontSize: 11, fill: '#f59e0b' }}
                  axisLine={false}
                  tickLine={false}
                  unit="%"
                  width={46}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '6px',
                    fontSize: '12px',
                  }}
                />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="makespanMs"
                  name="Makespan (ms)"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  dot={{ r: 4 }}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="transferOverheadPct"
                  name="Transfer Overhead (%)"
                  stroke="#d97706"
                  strokeWidth={2}
                  dot={{ r: 4 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-5">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-slate-100">
              CPU Speed Scale Sweep ({activeGraphName})
            </h3>
            <p className="text-xs text-slate-400">
              CPU compute speed multiplied by [0.5×, 1.0×, 2.0×, 4.0×]
            </p>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={cpuRows} margin={{ top: 8, right: 16, left: -4, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="factor"
                  tickFormatter={(v) => `${v}×`}
                  tick={{ fontSize: 11, fill: '#94a3b8' }}
                  axisLine={{ stroke: '#1e293b' }}
                  tickLine={false}
                />
                <YAxis
                  yAxisId="left"
                  tick={{ fontSize: 11, fill: '#60a5fa' }}
                  axisLine={false}
                  tickLine={false}
                  width={46}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  tick={{ fontSize: 11, fill: '#f59e0b' }}
                  axisLine={false}
                  tickLine={false}
                  unit="%"
                  width={46}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '6px',
                    fontSize: '12px',
                  }}
                />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="makespanMs"
                  name="Makespan (ms)"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  dot={{ r: 4 }}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="transferOverheadPct"
                  name="Transfer Overhead (%)"
                  stroke="#d97706"
                  strokeWidth={2}
                  dot={{ r: 4 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="overflow-hidden rounded-lg border border-slate-800 bg-[#111827]">
        <div className="border-b border-slate-800 px-5 py-3.5">
          <h3 className="text-sm font-semibold text-slate-100">
            Placement Sensitivity Matrix
          </h3>
          <p className="text-xs text-slate-400">
            Verifies whether ComputeMesh alters device assignments when bandwidth or CPU speed changes
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
              <tr>
                <th className="px-4 py-2.5 font-medium">Graph</th>
                <th className="px-4 py-2.5 font-medium">Parameter</th>
                <th className="px-4 py-2.5 text-right font-medium">Factor</th>
                <th className="px-4 py-2.5 text-right font-medium">Makespan (ms)</th>
                <th className="px-4 py-2.5 text-right font-medium">Transfer Overhead</th>
                <th className="px-4 py-2.5 text-center font-medium">Placement</th>
                <th className="px-4 py-2.5 text-right font-medium">CPU / GPU</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {rows.map((r, i) => (
                <tr
                  key={`${r.graph}-${r.sweepParam}-${r.factor}-${i}`}
                  className={
                    r.graph === activeGraphName
                      ? 'bg-slate-800/35'
                      : 'hover:bg-slate-800/25'
                  }
                >
                  <td className="px-4 py-2.5 font-mono font-medium text-slate-200">
                    {r.graph}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-400">
                    {r.sweepParam}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                    {r.factor.toFixed(2)}×
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-100">
                    {r.makespanMs.toFixed(4)}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-amber-400">
                    {r.transferOverheadPct.toFixed(2)}%
                  </td>
                  <td
                    className={`px-4 py-2.5 text-center font-mono ${
                      r.decisionChanged ? 'text-amber-400' : 'text-slate-500'
                    }`}
                  >
                    {r.decisionChanged ? 'Changed' : 'Same'}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-400">
                    {r.cpuTasks} / {r.gpuTasks}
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
