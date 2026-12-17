"""Generate canonical wide, deep, and mixed (ResNet-18-style) task graphs."""

from __future__ import annotations

import json
import random
from pathlib import Path


def make_wide_graph(seed: int = 42, num_branches: int = 12) -> dict:
    """Wide parallel DAG with mixed compute-heavy and transfer-heavy branches."""
    rng = random.Random(seed)
    tasks = []
    branch_ids = []
    for i in range(num_branches):
        tid = f"branch_{i}"
        branch_ids.append(tid)
        if i % 3 == 0:
            # Large matmul: GPU strongly favored
            cpu_ms = round(rng.uniform(45.0, 75.0), 2)
            gpu_ms = round(rng.uniform(2.5, 4.5), 2)
            nbytes = 16 * 1024 * 1024  # 16 MB
            op = "matmul_2048"
            flops = 1.7e10
        elif i % 3 == 1:
            # Medium conv: GPU faster, moderate copy
            cpu_ms = round(rng.uniform(18.0, 30.0), 2)
            gpu_ms = round(rng.uniform(1.4, 2.5), 2)
            nbytes = 8 * 1024 * 1024  # 8 MB
            op = "conv2d"
            flops = 4.2e9
        else:
            # Small elementwise / prep: CPU faster than GPU offload + copy
            cpu_ms = round(rng.uniform(1.5, 3.0), 2)
            gpu_ms = round(rng.uniform(0.4, 0.8), 2)
            nbytes = 32 * 1024 * 1024  # 32 MB transfer-heavy
            op = "elementwise_prep"
            flops = 2.0e8
        tasks.append(
            {
                "id": tid,
                "op": op,
                "flops": flops,
                "cost_ms": {"cpu": cpu_ms, "gpu": gpu_ms},
                "input_bytes": nbytes,
                "output_bytes": 4 * 1024 * 1024,
                "deps": [],
                "measure": "synthetic",
            }
        )

    # Reduction tree
    mid_ids = []
    for j in range(0, len(branch_ids), 4):
        group = branch_ids[j : j + 4]
        tid = f"reduce_{j // 4}"
        mid_ids.append(tid)
        tasks.append(
            {
                "id": tid,
                "op": "concat_reduce",
                "flops": 5.0e8,
                "cost_ms": {"cpu": 6.0, "gpu": 1.2},
                "input_bytes": 16 * 1024 * 1024,
                "output_bytes": 8 * 1024 * 1024,
                "deps": group,
                "measure": "synthetic",
            }
        )

    tasks.append(
        {
            "id": "final_head",
            "op": "linear_head",
            "flops": 1.2e9,
            "cost_ms": {"cpu": 14.0, "gpu": 1.5},
            "input_bytes": 8 * 1024 * 1024,
            "output_bytes": 2 * 1024 * 1024,
            "deps": mid_ids,
            "measure": "synthetic",
        }
    )
    return {"name": f"wide-{num_branches}", "source": f"synthetic_seed_{seed}", "tasks": tasks}


def make_deep_graph(seed: int = 42, depth: int = 12) -> dict:
    """Deep sequential chain testing whether transfer costs dominate."""
    rng = random.Random(seed)
    tasks = []
    for i in range(depth):
        tid = f"stage_{i}"
        deps = [f"stage_{i - 1}"] if i > 0 else []
        if i % 2 == 0:
            cpu_ms = round(rng.uniform(22.0, 38.0), 2)
            gpu_ms = round(rng.uniform(1.8, 3.2), 2)
            op = "matmul_stage"
            flops = 8.5e9
        else:
            cpu_ms = round(rng.uniform(2.5, 4.5), 2)
            gpu_ms = round(rng.uniform(0.6, 1.1), 2)
            op = "norm_act_stage"
            flops = 5.0e8
        tasks.append(
            {
                "id": tid,
                "op": op,
                "flops": flops,
                "cost_ms": {"cpu": cpu_ms, "gpu": gpu_ms},
                "input_bytes": 16 * 1024 * 1024,
                "output_bytes": 16 * 1024 * 1024,
                "deps": deps,
                "measure": "synthetic",
            }
        )
    return {"name": f"deep-{depth}", "source": f"synthetic_seed_{seed}", "tasks": tasks}


def make_mixed_resnet18_graph() -> dict:
    """ResNet-18-inspired operator DAG (stem + 2 residual blocks + head)."""
    tasks = [
        {
            "id": "stem_conv1",
            "op": "conv2d_7x7",
            "flops": 1.18e8,
            "cost_ms": {"cpu": 28.0, "gpu": 1.9},
            "input_bytes": 9633792,   # 16 x 3 x 224 x 224 fp32
            "output_bytes": 12845056, # 16 x 64 x 56 x 56
            "deps": [],
            "measure": "spec",
        },
        {
            "id": "stem_bn_relu",
            "op": "batchnorm_relu",
            "flops": 1.2e7,
            "cost_ms": {"cpu": 3.8, "gpu": 0.55},
            "input_bytes": 12845056,
            "output_bytes": 12845056,
            "deps": ["stem_conv1"],
            "measure": "spec",
        },
        # Residual block 1 (main branch + skip)
        {
            "id": "b1_conv1",
            "op": "conv2d_3x3",
            "flops": 1.85e9,
            "cost_ms": {"cpu": 42.0, "gpu": 2.6},
            "input_bytes": 12845056,
            "output_bytes": 12845056,
            "deps": ["stem_bn_relu"],
            "measure": "spec",
        },
        {
            "id": "b1_conv2",
            "op": "conv2d_3x3",
            "flops": 1.85e9,
            "cost_ms": {"cpu": 41.5, "gpu": 2.5},
            "input_bytes": 12845056,
            "output_bytes": 12845056,
            "deps": ["b1_conv1"],
            "measure": "spec",
        },
        {
            "id": "b1_skip",
            "op": "identity_proj",
            "flops": 2.0e7,
            "cost_ms": {"cpu": 1.8, "gpu": 0.4},
            "input_bytes": 12845056,
            "output_bytes": 12845056,
            "deps": ["stem_bn_relu"],
            "measure": "spec",
        },
        {
            "id": "b1_add_relu",
            "op": "add_relu",
            "flops": 1.5e7,
            "cost_ms": {"cpu": 2.4, "gpu": 0.45},
            "input_bytes": 25690112,
            "output_bytes": 12845056,
            "deps": ["b1_conv2", "b1_skip"],
            "measure": "spec",
        },
        # Residual block 2 (stride-2 downsample + 1x1 projection)
        {
            "id": "b2_conv1",
            "op": "conv2d_3x3_s2",
            "flops": 9.2e8,
            "cost_ms": {"cpu": 26.0, "gpu": 1.7},
            "input_bytes": 12845056,
            "output_bytes": 6422528,
            "deps": ["b1_add_relu"],
            "measure": "spec",
        },
        {
            "id": "b2_conv2",
            "op": "conv2d_3x3",
            "flops": 1.85e9,
            "cost_ms": {"cpu": 40.0, "gpu": 2.4},
            "input_bytes": 6422528,
            "output_bytes": 6422528,
            "deps": ["b2_conv1"],
            "measure": "spec",
        },
        {
            "id": "b2_downsample",
            "op": "conv2d_1x1_s2",
            "flops": 1.0e8,
            "cost_ms": {"cpu": 5.5, "gpu": 0.7},
            "input_bytes": 12845056,
            "output_bytes": 6422528,
            "deps": ["b1_add_relu"],
            "measure": "spec",
        },
        {
            "id": "b2_add_relu",
            "op": "add_relu",
            "flops": 1.0e7,
            "cost_ms": {"cpu": 1.6, "gpu": 0.35},
            "input_bytes": 12845056,
            "output_bytes": 6422528,
            "deps": ["b2_conv2", "b2_downsample"],
            "measure": "spec",
        },
        {
            "id": "head_pool_fc",
            "op": "avgpool_fc1000",
            "flops": 8.2e7,
            "cost_ms": {"cpu": 4.2, "gpu": 0.65},
            "input_bytes": 6422528,
            "output_bytes": 64000,
            "deps": ["b2_add_relu"],
            "measure": "spec",
        },
    ]
    return {"name": "mixed-resnet18", "source": "resnet18_operator_profile", "tasks": tasks}


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data" / "graphs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wide.json").write_text(json.dumps(make_wide_graph(42), indent=2), encoding="utf-8")
    (out_dir / "deep.json").write_text(json.dumps(make_deep_graph(42), indent=2), encoding="utf-8")
    (out_dir / "mixed.json").write_text(
        json.dumps(make_mixed_resnet18_graph(), indent=2), encoding="utf-8"
    )
    print(f"Generated graphs in {out_dir}")


if __name__ == "__main__":
    main()
