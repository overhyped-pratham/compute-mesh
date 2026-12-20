import { useMemo } from 'react';
import type { TaskGraph } from '../lib/graph';
import type { SchedulePlan } from '../lib/scheduler';

interface TaskDagViewProps {
  graph: TaskGraph;
  plan: SchedulePlan;
  selectedTaskId: string | null;
  onSelectTask: (taskId: string | null) => void;
}

interface PositionedNode {
  id: string;
  op: string;
  layer: number;
  x: number;
  y: number;
  device: string;
}

export function TaskDagView({
  graph,
  plan,
  selectedTaskId,
  onSelectTask,
}: TaskDagViewProps) {
  const layout = useMemo(() => {
    const topo = graph.topologicalOrder();
    const layerOf: Record<string, number> = {};
    let maxLayer = 0;

    for (const tid of topo) {
      const preds = graph.predecessors(tid);
      const layer =
        preds.length === 0 ? 0 : Math.max(...preds.map((p) => (layerOf[p] ?? 0) + 1));
      layerOf[tid] = layer;
      if (layer > maxLayer) maxLayer = layer;
    }

    const byLayer: string[][] = Array.from({ length: maxLayer + 1 }, () => []);
    for (const tid of topo) {
      byLayer[layerOf[tid]].push(tid);
    }

    const maxRows = Math.max(...byLayer.map((arr) => arr.length), 1);
    const colGap = 175;
    const rowGap = 54;
    const nodeW = 128;
    const nodeH = 38;
    const padX = 28;
    const padY = 24;

    const width = Math.max(680, (maxLayer + 1) * colGap + padX * 2 - (colGap - nodeW));
    const height = Math.max(220, maxRows * rowGap + padY * 2 - (rowGap - nodeH));

    const nodes: PositionedNode[] = [];
    const nodePos: Record<string, PositionedNode> = {};

    byLayer.forEach((layerIds, layerIdx) => {
      const colHeight = layerIds.length * rowGap - (rowGap - nodeH);
      const startY = (height - colHeight) / 2;
      layerIds.forEach((tid, rowIdx) => {
        const node: PositionedNode = {
          id: tid,
          op: graph.tasks[tid].op,
          layer: layerIdx,
          x: padX + layerIdx * colGap,
          y: startY + rowIdx * rowGap,
          device: plan.assignments[tid] ?? 'cpu',
        };
        nodes.push(node);
        nodePos[tid] = node;
      });
    });

    const edges: Array<{ from: PositionedNode; to: PositionedNode; crossDevice: boolean }> = [];
    for (const tid of topo) {
      for (const dep of graph.predecessors(tid)) {
        const from = nodePos[dep];
        const to = nodePos[tid];
        if (from && to) {
          edges.push({ from, to, crossDevice: from.device !== to.device });
        }
      }
    }

    return { width, height, nodeW, nodeH, nodes, edges };
  }, [graph, plan.assignments]);

  return (
    <div className="rounded-lg border border-slate-800 bg-[#111827]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-3.5">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">
            Dependency Graph (DAG) — {graph.name}
          </h3>
          <p className="text-xs text-slate-400">
            Topological execution layers · amber dashed edges indicate cross-device PCIe transfers
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-400">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-blue-600" />
            GPU
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm bg-slate-600" />
            CPU
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 bg-amber-500" />
            Cross-Device Copy
          </span>
        </div>
      </div>

      <div className="overflow-x-auto p-4">
        <svg
          width={layout.width}
          height={layout.height}
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          className="block min-w-full"
        >
          {/* Edges */}
          {layout.edges.map((e, idx) => {
            const x1 = e.from.x + layout.nodeW;
            const y1 = e.from.y + layout.nodeH / 2;
            const x2 = e.to.x;
            const y2 = e.to.y + layout.nodeH / 2;
            const mx = (x1 + x2) / 2;
            const activeEdge =
              selectedTaskId &&
              (e.from.id === selectedTaskId || e.to.id === selectedTaskId);
            return (
              <path
                key={`${e.from.id}-${e.to.id}-${idx}`}
                d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                fill="none"
                stroke={e.crossDevice ? '#d97706' : '#475569'}
                strokeWidth={activeEdge ? 2.4 : e.crossDevice ? 1.8 : 1.2}
                strokeDasharray={e.crossDevice ? '4 3' : undefined}
                opacity={selectedTaskId && !activeEdge ? 0.25 : 0.9}
              />
            );
          })}

          {/* Nodes */}
          {layout.nodes.map((n) => {
            const isSelected = selectedTaskId === n.id;
            const isDimmed = selectedTaskId !== null && !isSelected;
            const fill = n.device === 'gpu' ? '#1d4ed8' : '#334155';
            const stroke = isSelected
              ? '#93c5fd'
              : n.device === 'gpu'
                ? '#3b82f6'
                : '#64748b';
            return (
              <g
                key={n.id}
                onClick={() => onSelectTask(isSelected ? null : n.id)}
                className="cursor-pointer"
                opacity={isDimmed ? 0.4 : 1}
              >
                <rect
                  x={n.x}
                  y={n.y}
                  width={layout.nodeW}
                  height={layout.nodeH}
                  rx={6}
                  fill={fill}
                  stroke={stroke}
                  strokeWidth={isSelected ? 2 : 1}
                />
                <text
                  x={n.x + layout.nodeW / 2}
                  y={n.y + 16}
                  textAnchor="middle"
                  fill="#f8fafc"
                  fontSize="11"
                  fontFamily="JetBrains Mono, monospace"
                  fontWeight="600"
                >
                  {n.id}
                </text>
                <text
                  x={n.x + layout.nodeW / 2}
                  y={n.y + 30}
                  textAnchor="middle"
                  fill="#cbd5e1"
                  fontSize="9"
                  fontFamily="DM Sans, sans-serif"
                >
                  {n.op}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
