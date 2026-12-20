import type { DeviceProfile } from '../lib/devices';
import type { TaskGraph } from '../lib/graph';
import type { SchedulePlan } from '../lib/scheduler';
import { computeTimeMs } from '../lib/costs';

interface TaskTableProps {
  graph: TaskGraph;
  plan: SchedulePlan;
  profile: DeviceProfile;
  selectedTaskId: string | null;
  onSelectTask: (taskId: string | null) => void;
}

function formatMB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(bytes >= 1024 * 1024 ? 1 : 2)} MB`;
}

export function TaskTable({
  graph,
  plan,
  profile,
  selectedTaskId,
  onSelectTask,
}: TaskTableProps) {
  const cpuDev = profile.devices.cpu;
  const gpuDev = profile.devices.gpu;

  return (
    <div className="overflow-hidden rounded-lg border border-slate-800 bg-[#111827]">
      <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            Task Schedule Order &amp; Upward Ranks
          </h3>
          <p className="text-xs text-slate-400">
            {graph.size} tasks · source:{' '}
            <span className="font-mono text-slate-300">{graph.source}</span>
          </p>
        </div>
        {selectedTaskId && (
          <button
            type="button"
            onClick={() => onSelectTask(null)}
            className="text-xs font-medium text-blue-400 hover:text-blue-300"
          >
            Clear highlight ({selectedTaskId})
          </button>
        )}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
            <tr>
              <th className="px-4 py-2.5 font-medium">#</th>
              <th className="px-4 py-2.5 font-medium">Task ID</th>
              <th className="px-4 py-2.5 font-medium">Operator</th>
              <th className="px-4 py-2.5 font-medium">Assigned</th>
              <th className="px-4 py-2.5 text-right font-medium">Rank</th>
              <th className="px-4 py-2.5 text-right font-medium">CPU (ms)</th>
              <th className="px-4 py-2.5 text-right font-medium">GPU (ms)</th>
              <th className="px-4 py-2.5 text-right font-medium">In / Out</th>
              <th className="px-4 py-2.5 text-right font-medium">Pred Window (ms)</th>
              <th className="px-4 py-2.5 font-medium">Dependencies</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/80">
            {plan.order.map((tid, idx) => {
              const task = graph.tasks[tid];
              const assigned = plan.assignments[tid];
              const isSelected = selectedTaskId === tid;
              const rank = plan.ranks[tid];
              return (
                <tr
                  key={tid}
                  onClick={() => onSelectTask(isSelected ? null : tid)}
                  className={`cursor-pointer transition-colors ${
                    isSelected ? 'bg-blue-500/15' : 'hover:bg-slate-800/40'
                  }`}
                >
                  <td className="px-4 py-2 font-mono text-slate-500">{idx + 1}</td>
                  <td className="px-4 py-2 font-mono font-medium text-slate-100">
                    {tid}
                  </td>
                  <td className="px-4 py-2 font-mono text-slate-400">{task.op}</td>
                  <td
                    className={`px-4 py-2 font-mono font-medium ${
                      assigned === 'gpu' ? 'text-blue-400' : 'text-slate-300'
                    }`}
                  >
                    {assigned}
                  </td>
                  <td className="px-4 py-2 text-right font-mono tabular-nums text-slate-300">
                    {rank !== undefined ? rank.toFixed(2) : '—'}
                  </td>
                  <td className="px-4 py-2 text-right font-mono tabular-nums text-slate-400">
                    {cpuDev ? computeTimeMs(task, cpuDev).toFixed(2) : '—'}
                  </td>
                  <td className="px-4 py-2 text-right font-mono tabular-nums text-slate-400">
                    {gpuDev ? computeTimeMs(task, gpuDev).toFixed(2) : '—'}
                  </td>
                  <td className="px-4 py-2 text-right font-mono tabular-nums text-slate-400">
                    {formatMB(task.inputBytes)} / {formatMB(task.outputBytes)}
                  </td>
                  <td className="px-4 py-2 text-right font-mono tabular-nums text-slate-200">
                    {plan.predictedStartMs[tid].toFixed(2)} –{' '}
                    {plan.predictedFinishMs[tid].toFixed(2)}
                  </td>
                  <td className="px-4 py-2 font-mono text-[11px] text-slate-500">
                    {task.deps.length > 0 ? task.deps.join(', ') : 'root'}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
