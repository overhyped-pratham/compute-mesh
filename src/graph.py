"""Task graph (DAG) loader and validator for ComputeMesh."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import networkx as nx


@dataclass(frozen=True)
class TaskNode:
    """Single compute task in a DAG."""

    id: str
    op: str
    flops: float
    cost_ms: dict[str, float]
    input_bytes: int
    output_bytes: int
    deps: tuple[str, ...]
    measure: str


@dataclass
class TaskGraph:
    """Validated directed acyclic graph of tasks."""

    name: str
    source: str
    tasks: dict[str, TaskNode]
    nx_graph: nx.DiGraph

    def topological_order(self) -> list[str]:
        return list(nx.topological_sort(self.nx_graph))

    def predecessors(self, task_id: str) -> list[str]:
        return list(self.nx_graph.predecessors(task_id))

    def successors(self, task_id: str) -> list[str]:
        return list(self.nx_graph.successors(task_id))


def load_graph(path: str | Path) -> TaskGraph:
    """Load and validate a task graph from a JSON file."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return validate_graph(raw)


def validate_graph(raw: dict) -> TaskGraph:
    """Validate raw task graph dictionary and construct a TaskGraph."""
    raw_tasks = raw.get("tasks")
    if not raw_tasks:
        raise ValueError("Task graph must contain at least one task")

    tasks: dict[str, TaskNode] = {}
    g = nx.DiGraph()

    for item in raw_tasks:
        tid = item.get("id")
        if not tid or not isinstance(tid, str):
            raise ValueError("Every task must have a non-empty string 'id'")
        if tid in tasks:
            raise ValueError(f"Duplicate task id '{tid}'")

        flops = float(item["flops"])
        if flops <= 0:
            raise ValueError(f"Task '{tid}' flops must be positive, got {flops}")

        input_bytes = int(item["input_bytes"])
        output_bytes = int(item["output_bytes"])
        if input_bytes <= 0 or output_bytes <= 0:
            raise ValueError(
                f"Task '{tid}' input_bytes and output_bytes must be positive, "
                f"got {input_bytes}, {output_bytes}"
            )

        cost_ms = {k: float(v) for k, v in item.get("cost_ms", {}).items()}
        if not cost_ms:
            raise ValueError(f"Task '{tid}' must specify cost_ms for at least one device")
        for dev_type, cost in cost_ms.items():
            if cost <= 0:
                raise ValueError(
                    f"Task '{tid}' cost_ms['{dev_type}'] must be positive, got {cost}"
                )

        deps = tuple(item.get("deps", []))
        node = TaskNode(
            id=tid,
            op=str(item.get("op", "unknown")),
            flops=flops,
            cost_ms=cost_ms,
            input_bytes=input_bytes,
            output_bytes=output_bytes,
            deps=deps,
            measure=str(item.get("measure", "spec")),
        )
        tasks[tid] = node
        g.add_node(tid)

    for tid, node in tasks.items():
        for dep in node.deps:
            if dep not in tasks:
                raise ValueError(f"Task '{tid}' depends on unknown task '{dep}'")
            g.add_edge(dep, tid)

    if not nx.is_directed_acyclic_graph(g):
        raise ValueError(f"Task graph '{raw.get('name', 'unnamed')}' contains a cycle")

    return TaskGraph(
        name=str(raw.get("name", "unnamed")),
        source=str(raw.get("source", "unknown")),
        tasks=tasks,
        nx_graph=g,
    )
