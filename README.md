# ComputeMesh (PS-06: Heterogeneous Compute Scheduler)

Discrete-event simulator and HEFT-style heterogeneous compute scheduler for CPU + GPU task graphs, using explicit measured transfer costs (Colab Tesla T4 + 2-thread CPU) and fallback scheduling.

## Quickstart

Install dependencies (Python 3.10+):

```bash
python -m pip install -r requirements.txt
```

Run the full experiment matrix, sensitivity sweeps, and generate all CSVs and plots:

```bash
python experiments/run_all.py
```

Run unit and simulator-vs-scheduler consistency tests:

```bash
python -m pytest -v
```

## Repository Structure

```
computemesh/
├── data/
│   ├── specs/devices.json       # Device profile (every parameter tagged measured or spec)
│   ├── measured/                # calib_run1..3.csv, env_colab_t4.txt, RUNLOG.md
│   ├── graphs/                  # wide.json, deep.json, mixed.json
│   └── samples/                 # Optional team-provided task graph JSONs
├── src/
│   ├── devices.py               # Device dataclasses, JSON/CSV loader, scenario modifiers
│   ├── graph.py                 # DAG loader and validator (cycles, deps, positive costs)
│   ├── costs.py                 # Single shared compute + copy cost model
│   ├── scheduler.py             # ComputeMesh HEFT-style scheduler + fallback rescheduling
│   ├── baselines.py             # fixed_cpu, fixed_gpu, round_robin, standard HEFT
│   ├── simulate.py              # SimPy discrete-event simulator (device & link queues)
│   └── metrics.py               # Makespan, throughput, transfer overhead, timeline export
├── experiments/
│   ├── generate_graphs.py       # Canonical wide, deep, and ResNet-18-style mixed DAGs
│   ├── run_all.py               # One-command experiment runner
│   └── sensitivity.py           # Bandwidth and CPU speed sweeps
├── results/
│   └── plots.py                 # Makespan, throughput, transfer overhead, and Gantt plots
├── tests/
│   └── test_computemesh.py      # Unit, consistency, fallback, and sensitivity tests
└── requirements.txt
```

## Measured vs Spec Labelling

- **Measured (Colab Tesla T4 + 2-thread CPU, PRD Section 9.1):**
  - Pinned H2D: ~11.5 GB/s, Pinned D2H: ~13.0 GB/s, Pageable H2D: ~4.8 GB/s
  - Matmul 2048x2048: CPU fp32 63.8 ms (2 threads), GPU fp32 3.4 ms, GPU fp16 0.76 ms
- **Spec:**
  - Tesla T4 memory size (16 GB GDDR6) and memory bandwidth (320 GB/s)
  - Unified-memory scenario (`unified_memory_model`) is explicitly labelled as a model
- All CPU results report `cpu_threads = 2` alongside the `cpu_doubled` sensitivity scenario.

## Credits and Licences

| Item | Source | Licence | How used | Measured or spec |
|---|---|---|---|---|
| Python 3 | python.org | PSF | Core language | n/a |
| NetworkX | networkx.org | BSD-3-Clause | Task graph DAG & topological order | n/a |
| SimPy | simpy.readthedocs.io | MIT | Discrete-event simulator | n/a |
| pandas | pandas.pydata.org | BSD-3-Clause | Results tables & aggregation | n/a |
| NumPy | numpy.org | BSD-3-Clause | Numerics | n/a |
| matplotlib | matplotlib.org | PSF-style (Matplotlib) | Comparison charts & Gantt timeline | n/a |
| pytest | pytest.org | MIT | Unit and consistency tests | n/a |
| Tesla T4 datasheet | NVIDIA | Spec | Reference memory specs | Spec |
| Colab T4 calibration | PRD Sec 9.1 reference | n/a | Transfer and compute costs | Measured |
| HEFT | Topcuoglu et al., 2002 | Academic | Baseline algorithm (our implementation) | n/a |
