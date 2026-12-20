import { useMemo, useState } from 'react';
import type { SimulationResult, TimelineEvent } from '../lib/simulate';

interface GanttTimelineProps {
  sim: SimulationResult;
  failTimeMs?: number;
  selectedTaskId?: string | null;
  onSelectTask?: (taskId: string) => void;
}

const LANE_ORDER = ['cpu', 'gpu', 'cpu->gpu', 'gpu->cpu'];

const LANE_META: Record<string, { label: string; sublabel: string }> = {
  cpu: { label: 'CPU', sublabel: 'Compute (2 threads)' },
  gpu: { label: 'GPU', sublabel: 'Tesla T4 Compute' },
  'cpu->gpu': { label: 'CPU → GPU', sublabel: 'H2D Link' },
  'gpu->cpu': { label: 'GPU → CPU', sublabel: 'D2H Link' },
};

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

function getEventColor(ev: TimelineEvent, isSelected: boolean): string {
  if (ev.eventType === 'transfer') {
    return isSelected ? '#f59e0b' : '#d97706';
  }
  if (ev.deviceId === 'gpu') {
    return isSelected ? '#60a5fa' : '#2563eb';
  }
  return isSelected ? '#94a3b8' : '#475569';
}

export function GanttTimeline({
  sim,
  failTimeMs,
  selectedTaskId,
  onSelectTask,
}: GanttTimelineProps) {
  const [hovered, setHovered] = useState<TimelineEvent | null>(null);

  const lanes = useMemo(() => {
    const present = new Set(sim.events.map((e) => e.deviceId));
    const ordered = LANE_ORDER.filter((l) => present.has(l));
    for (const l of present) {
      if (!ordered.includes(l)) ordered.push(l);
    }
    return ordered;
  }, [sim.events]);

  const maxTime = Math.max(sim.makespanMs, 1);
  const ticks = useMemo(() => {
    const count = 8;
    const rawStep = maxTime / count;
    const pow = 10 ** Math.floor(Math.log10(rawStep));
    const niceSteps = [1, 2, 2.5, 5, 10];
    const step =
      niceSteps.map((s) => s * pow).find((s) => s >= rawStep) ?? rawStep;
    const result: number[] = [];
    for (let t = 0; t <= maxTime + step * 0.05; t += step) {
      if (t <= maxTime * 1.02) result.push(t);
    }
    return result;
  }, [maxTime]);

  if (sim.events.length === 0) {
    return (
      <div className="rounded-lg border border-slate-800 bg-[#111827] p-8 text-center text-sm text-slate-400">
        No timeline events recorded.
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-slate-800 bg-[#111827]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-3.5">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            Execution Gantt Timeline
          </h3>
          <p className="text-xs text-slate-400">
            {sim.graphName} · {sim.policy} · makespan{' '}
            <span className="font-mono font-medium text-slate-200">
              {sim.makespanMs.toFixed(2)} ms
            </span>
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-slate-600" />
            CPU Compute
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-blue-600" />
            GPU Compute
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-amber-600" />
            PCIe Transfer
          </span>
          {failTimeMs !== undefined && (
            <span className="flex items-center gap-1.5 text-rose-400">
              <span className="inline-block h-3 w-0.5 bg-rose-500" />
              GPU Fail ({failTimeMs.toFixed(2)} ms)
            </span>
          )}
        </div>
      </div>

      <div className="overflow-x-auto px-5 py-4">
        <div className="min-w-[680px]">
          <div className="relative space-y-2.5">
            {lanes.map((lane) => {
              const meta = LANE_META[lane] ?? { label: lane, sublabel: '' };
              const laneEvents = sim.events.filter((e) => e.deviceId === lane);
              return (
                <div key={lane} className="flex items-center gap-3">
                  <div className="w-28 shrink-0 text-right">
                    <div className="font-mono text-xs font-semibold text-slate-200">
                      {meta.label}
                    </div>
                    {meta.sublabel && (
                      <div className="text-[10px] text-slate-500">
                        {meta.sublabel}
                      </div>
                    )}
                  </div>
                  <div className="relative h-10 flex-1 rounded-md border border-slate-800 bg-slate-900/70">
                    {ticks.map((t) => (
                      <div
                        key={t}
                        className="pointer-events-none absolute top-0 bottom-0 border-l border-dashed border-slate-800"
                        style={{ left: `${(t / maxTime) * 100}%` }}
                      />
                    ))}

                    {failTimeMs !== undefined && failTimeMs <= maxTime && (
                      <div
                        className="pointer-events-none absolute -top-1 -bottom-1 z-20 w-0.5 bg-rose-500"
                        style={{ left: `${(failTimeMs / maxTime) * 100}%` }}
                      />
                    )}

                    {laneEvents.map((ev, idx) => {
                      const leftPct = (ev.startMs / maxTime) * 100;
                      const widthPct = Math.max(
                        (ev.durationMs / maxTime) * 100,
                        0.4,
                      );
                      const isSelected = selectedTaskId === ev.taskId;
                      const isDimmed =
                        selectedTaskId !== null &&
                        selectedTaskId !== undefined &&
                        !isSelected;
                      const showLabel = widthPct >= 5.5;

                      return (
                        <button
                          key={`${ev.taskId}-${ev.eventType}-${idx}`}
                          type="button"
                          onMouseEnter={() => setHovered(ev)}
                          onMouseLeave={() => setHovered(null)}
                          onClick={() => onSelectTask?.(ev.taskId)}
                          className="absolute top-1 bottom-1 flex items-center justify-center overflow-hidden rounded border border-slate-950/60 px-1 text-[10px] font-medium text-white transition-opacity focus:outline-none focus:ring-2 focus:ring-blue-400"
                          style={{
                            left: `${leftPct}%`,
                            width: `${widthPct}%`,
                            backgroundColor: getEventColor(ev, isSelected),
                            opacity: isDimmed ? 0.35 : 1,
                            zIndex: isSelected ? 10 : 1,
                          }}
                          title={`${ev.taskId} (${ev.deviceId}): ${ev.startMs.toFixed(2)}–${ev.endMs.toFixed(2)} ms`}
                        >
                          {showLabel && (
                            <span className="truncate font-mono">
                              {ev.taskId}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })}

            <div className="flex items-center gap-3 pt-1">
              <div className="w-28 shrink-0 text-right text-[10px] font-medium text-slate-500">
                Time (ms)
              </div>
              <div className="relative h-5 flex-1 border-t border-slate-800">
                {ticks.map((t) => (
                  <div
                    key={t}
                    className="absolute top-1 -translate-x-1/2 font-mono text-[10px] text-slate-500"
                    style={{ left: `${(t / maxTime) * 100}%` }}
                  >
                    {t.toFixed(t < 10 && t % 1 !== 0 ? 1 : 0)}
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="mt-3 flex min-h-[2rem] items-center justify-between border-t border-slate-800 pt-2.5 text-xs text-slate-400">
            {hovered ? (
              <>
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                  <span className="font-mono font-semibold text-slate-100">
                    {hovered.taskId}
                  </span>
                  <span className="capitalize text-slate-400">
                    {hovered.eventType} on{' '}
                    <strong className="font-mono text-slate-200">
                      {hovered.deviceId}
                    </strong>
                  </span>
                  <span className="font-mono text-slate-200">
                    {hovered.startMs.toFixed(3)} → {hovered.endMs.toFixed(3)} ms
                  </span>
                  <span className="font-mono text-slate-400">
                    dur {hovered.durationMs.toFixed(3)} ms
                  </span>
                  {hovered.numBytes > 0 && (
                    <span className="font-mono text-amber-400">
                      {formatBytes(hovered.numBytes)}
                    </span>
                  )}
                </div>
                <span className="text-[10px] text-slate-500">
                  Click bar to highlight task
                </span>
              </>
            ) : (
              <span className="text-slate-500">
                Hover any compute or transfer bar to inspect exact timing and payload size.
              </span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
