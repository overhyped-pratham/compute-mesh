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
import {
  POLICY_LIST,
  type ComparisonRow,
  type PolicyId,
} from '../lib/experiments';

interface ComparisonViewProps {
  rows: ComparisonRow[];
  scenarioLabel: string;
}

function pivotByGraph(
  rows: ComparisonRow[],
  metric: 'makespanMs' | 'throughputTasksPerS' | 'transferOverheadPct',
): Array<Record<string, string | number>> {
  const graphNames = Array.from(new Set(rows.map((r) => r.graphName)));
  return graphNames.map((graphName) => {
    const entry: Record<string, string | number> = { graph: graphName };
    for (const r of rows) {
      if (r.graphName === graphName) {
        entry[r.policy] = r[metric];
      }
    }
    return entry;
  });
}

function formatBytes(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ComparisonView({ rows, scenarioLabel }: ComparisonViewProps) {
  const makespanData = pivotByGraph(rows, 'makespanMs');
  const throughputData = pivotByGraph(rows, 'throughputTasksPerS');
  const overheadData = pivotByGraph(rows, 'transferOverheadPct');

  const charts: Array<{
    title: string;
    subtitle: string;
    unit: string;
    data: Array<Record<string, string | number>>;
  }> = [
    {
      title: 'Makespan Comparison',
      subtitle: 'Lower is better (ms)',
      unit: 'ms',
      data: makespanData,
    },
    {
      title: 'Throughput Comparison',
      subtitle: 'Higher is better (tasks/s)',
      unit: 'tasks/s',
      data: throughputData,
    },
    {
      title: 'Transfer Overhead',
      subtitle: '% of makespan spent copying data',
      unit: '%',
      data: overheadData,
    },
  ];

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        {charts.map((chart) => (
          <div
            key={chart.title}
            className="rounded-lg border border-slate-800 bg-[#111827] p-4"
          >
            <div className="mb-3">
              <h3 className="text-sm font-semibold text-slate-100">
                {chart.title}
              </h3>
              <p className="text-xs text-slate-400">
                {chart.subtitle} · {scenarioLabel}
              </p>
            </div>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chart.data}
                  margin={{ top: 8, right: 8, left: -6, bottom: 8 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    dataKey="graph"
                    tick={{ fontSize: 10, fill: '#94a3b8' }}
                    axisLine={{ stroke: '#1e293b' }}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fontSize: 10, fill: '#94a3b8' }}
                    axisLine={false}
                    tickLine={false}
                    width={46}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: '1px solid #334155',
                      borderRadius: '6px',
                      fontSize: '12px',
                    }}
                    formatter={(val: unknown) => [
                      `${Number(val).toFixed(2)} ${chart.unit}`,
                      '',
                    ]}
                  />
                  <Legend wrapperStyle={{ fontSize: '10px' }} />
                  {POLICY_LIST.map((p) => (
                    <Bar
                      key={p.id}
                      dataKey={p.id}
                      name={p.shortLabel}
                      fill={p.color}
                      radius={[3, 3, 0, 0]}
                    />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        ))}
      </div>

      <div className="overflow-hidden rounded-lg border border-slate-800 bg-[#111827]">
        <div className="border-b border-slate-800 px-5 py-3.5">
          <h3 className="text-sm font-semibold text-slate-100">
            Policy Evaluation Matrix
          </h3>
          <p className="text-xs text-slate-400">
            Discrete-event simulation metrics comparing fixed allocation, HEFT, and ComputeMesh ({scenarioLabel})
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
              <tr>
                <th className="px-4 py-2.5 font-medium">Graph</th>
                <th className="px-4 py-2.5 font-medium">Policy</th>
                <th className="px-4 py-2.5 text-right font-medium">Makespan (ms)</th>
                <th className="px-4 py-2.5 text-right font-medium">Throughput (tasks/s)</th>
                <th className="px-4 py-2.5 text-right font-medium">Transfer Overhead</th>
                <th className="px-4 py-2.5 text-right font-medium">Data Copied</th>
                <th className="px-4 py-2.5 text-right font-medium">Speedup vs GPU</th>
                <th className="px-4 py-2.5 text-right font-medium">CPU / GPU</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {rows.map((r) => {
                const isOurs = r.policy === ('ours' as PolicyId);
                return (
                  <tr
                    key={`${r.graphName}-${r.policy}`}
                    className={isOurs ? 'bg-blue-500/10' : 'hover:bg-slate-800/40'}
                  >
                    <td className="px-4 py-2.5 font-mono font-medium text-slate-200">
                      {r.graphName}
                    </td>
                    <td
                      className={`px-4 py-2.5 font-mono ${
                        isOurs ? 'font-semibold text-blue-400' : 'text-slate-300'
                      }`}
                    >
                      {r.policy}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-100">
                      {r.makespanMs.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                      {r.throughputTasksPerS.toFixed(2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-amber-400">
                      {r.transferOverheadPct.toFixed(2)}%
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-400">
                      {formatBytes(r.totalBytesCopied)}
                    </td>
                    <td
                      className={`px-4 py-2.5 text-right font-mono tabular-nums font-medium ${
                        r.speedupVsFixedGpu >= 1 ? 'text-emerald-400' : 'text-slate-400'
                      }`}
                    >
                      {r.speedupVsFixedGpu.toFixed(3)}×
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-400">
                      {r.cpuTasks} / {r.gpuTasks}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
