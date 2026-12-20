/**
 * Task graph (DAG) loader and validator ported faithfully from src/graph.py.
 */

export interface RawTaskNode {
  id: string;
  op?: string;
  flops: number;
  cost_ms: Record<string, number>;
  input_bytes: number;
  output_bytes: number;
  deps?: string[];
  measure?: string;
}

export interface RawTaskGraph {
  name?: string;
  source?: string;
  tasks: RawTaskNode[];
}

export interface TaskNode {
  readonly id: string;
  readonly op: string;
  readonly flops: number;
  readonly costMs: Readonly<Record<string, number>>;
  readonly inputBytes: number;
  readonly outputBytes: number;
  readonly deps: readonly string[];
  readonly measure: string;
}

export class TaskGraph {
  readonly name: string;
  readonly source: string;
  readonly tasks: Readonly<Record<string, TaskNode>>;
  private readonly taskIds: readonly string[];
  private readonly preds: Readonly<Record<string, readonly string[]>>;
  private readonly succs: Readonly<Record<string, readonly string[]>>;
  private readonly topo: readonly string[];

  constructor(
    name: string,
    source: string,
    tasks: Record<string, TaskNode>,
    taskIds: string[],
    preds: Record<string, string[]>,
    succs: Record<string, string[]>,
    topo: string[],
  ) {
    this.name = name;
    this.source = source;
    this.tasks = tasks;
    this.taskIds = taskIds;
    this.preds = preds;
    this.succs = succs;
    this.topo = topo;
  }

  get ids(): readonly string[] {
    return this.taskIds;
  }

  get size(): number {
    return this.taskIds.length;
  }

  topologicalOrder(): string[] {
    return [...this.topo];
  }

  predecessors(taskId: string): string[] {
    return [...(this.preds[taskId] ?? [])];
  }

  successors(taskId: string): string[] {
    return [...(this.succs[taskId] ?? [])];
  }
}

export function validateGraph(raw: unknown): TaskGraph {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Task graph JSON must be an object');
  }
  const obj = raw as Partial<RawTaskGraph>;
  const rawTasks = obj.tasks;
  if (!Array.isArray(rawTasks) || rawTasks.length === 0) {
    throw new Error('Task graph must contain at least one task');
  }

  const tasks: Record<string, TaskNode> = {};
  const taskIds: string[] = [];
  const preds: Record<string, string[]> = {};
  const succs: Record<string, string[]> = {};

  for (const item of rawTasks) {
    const tid = item?.id;
    if (!tid || typeof tid !== 'string') {
      throw new Error("Every task must have a non-empty string 'id'");
    }
    if (tid in tasks) {
      throw new Error(`Duplicate task id '${tid}'`);
    }

    const flops = Number(item.flops);
    if (!Number.isFinite(flops) || flops <= 0) {
      throw new Error(`Task '${tid}' flops must be positive, got ${item.flops}`);
    }

    const inputBytes = Math.trunc(Number(item.input_bytes));
    const outputBytes = Math.trunc(Number(item.output_bytes));
    if (
      !Number.isFinite(inputBytes) ||
      !Number.isFinite(outputBytes) ||
      inputBytes <= 0 ||
      outputBytes <= 0
    ) {
      throw new Error(
        `Task '${tid}' input_bytes and output_bytes must be positive, got ${item.input_bytes}, ${item.output_bytes}`,
      );
    }

    const rawCost = item.cost_ms;
    if (!rawCost || typeof rawCost !== 'object') {
      throw new Error(`Task '${tid}' must specify cost_ms for at least one device`);
    }
    const costEntries = Object.entries(rawCost);
    if (costEntries.length === 0) {
      throw new Error(`Task '${tid}' must specify cost_ms for at least one device`);
    }
    const costMs: Record<string, number> = {};
    for (const [devType, val] of costEntries) {
      const num = Number(val);
      if (!Number.isFinite(num) || num <= 0) {
        throw new Error(
          `Task '${tid}' cost_ms['${devType}'] must be positive, got ${val}`,
        );
      }
      costMs[devType] = num;
    }

    const deps = Array.isArray(item.deps) ? item.deps.map(String) : [];
    tasks[tid] = {
      id: tid,
      op: String(item.op ?? 'unknown'),
      flops,
      costMs,
      inputBytes,
      outputBytes,
      deps,
      measure: String(item.measure ?? 'spec'),
    };
    taskIds.push(tid);
    preds[tid] = [];
    succs[tid] = [];
  }

  for (const tid of taskIds) {
    for (const dep of tasks[tid].deps) {
      if (!(dep in tasks)) {
        throw new Error(`Task '${tid}' depends on unknown task '${dep}'`);
      }
      if (!preds[tid].includes(dep)) {
        preds[tid].push(dep);
      }
      if (!succs[dep].includes(tid)) {
        succs[dep].push(tid);
      }
    }
  }

  // Kahn's topological sort + cycle detection (matches networkx.topological_sort + DAG check)
  const inDegree: Record<string, number> = {};
  const queue: string[] = [];
  for (const tid of taskIds) {
    inDegree[tid] = preds[tid].length;
    if (inDegree[tid] === 0) {
      queue.push(tid);
    }
  }

  const topo: string[] = [];
  while (queue.length > 0) {
    const cur = queue.shift()!;
    topo.push(cur);
    for (const next of succs[cur]) {
      inDegree[next] -= 1;
      if (inDegree[next] === 0) {
        queue.push(next);
      }
    }
  }

  if (topo.length !== taskIds.length) {
    throw new Error(`Task graph '${obj.name ?? 'unnamed'}' contains a cycle`);
  }

  return new TaskGraph(
    String(obj.name ?? 'unnamed'),
    String(obj.source ?? 'unknown'),
    tasks,
    taskIds,
    preds,
    succs,
    topo,
  );
}
