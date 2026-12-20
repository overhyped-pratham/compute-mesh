import { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Cpu,
  Download,
  FlaskConical,
  GitBranch,
  Menu,
  SlidersHorizontal,
  Upload,
  X,
} from 'lucide-react';
import { BenchmarkLabView } from './components/BenchmarkLabView';
import { ComparisonView } from './components/ComparisonView';
import { GanttTimeline } from './components/GanttTimeline';
import { HardwareInventoryView } from './components/HardwareInventoryView';
import { MLLabView } from './components/MLLabView';
import { OverviewView } from './components/OverviewView';
import { SchedulerConsoleView } from './components/SchedulerConsoleView';
import { SensitivityView } from './components/SensitivityView';
import { TaskDagView } from './components/TaskDagView';
import { TaskTable } from './components/TaskTableAndDag';
import {
  generateSeedBenchmarks,
  loadBenchmarks,
  loadDecisions,
  saveBenchmarks,
  saveDecisions,
} from './lib/benchmarkDb';
import {
  buildScenarioProfile,
  CANONICAL_GRAPHS,
  getBaseDeviceProfile,
  getCanonicalGraphs,
  POLICY_LIST,
  runComparisonMatrix,
  runSensitivitySweep,
  runSingleConfig,
  SCENARIO_LIST,
  type PolicyId,
  type ScenarioId,
} from './lib/experiments';
import { validateGraph, type TaskGraph } from './lib/graph';
import { HARDWARE_CATALOG } from './lib/hardwareCatalog';
import { timelineToCsv } from './lib/metrics';
import { trainGbdtRegressor } from './lib/mlEngine';
import type {
  BenchmarkRecord,
  DeviceRuntimeState,
  ModelEvaluationSnapshot,
  SchedulerDecisionRecord,
  TelemetryPoint,
} from './lib/runtimeTypes';

type SectionId =
  | 'overview'
  | 'hardware'
  | 'benchmarks'
  | 'scheduler'
  | 'ml'
  | 'analytics'
  | 'dag';

type GraphChoice = 'wide' | 'deep' | 'mixed' | 'custom';

const NAV_ITEMS: Array<{
  id: SectionId;
  label: string;
  icon: typeof Activity;
}> = [
  { id: 'overview', label: 'Overview', icon: Activity },
  { id: 'hardware', label: 'Hardware Inventory', icon: Cpu },
  { id: 'benchmarks', label: 'Benchmark Lab', icon: FlaskConical },
  { id: 'scheduler', label: 'Scheduler Console', icon: SlidersHorizontal },
  { id: 'ml', label: 'ML Performance Lab', icon: BrainCircuit },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'dag', label: 'Task Graph', icon: GitBranch },
];

function createInitialDeviceStates(): Record<string, DeviceRuntimeState> {
  return {
    cpu_xeon: {
      id: 'cpu_xeon',
      available: true,
      utilizationPct: 24,
      memoryUsedMb: 3820,
      temperatureC: 54,
      clockMhz: 2200,
      powerWatts: 28,
      queueLength: 0,
      thermalThrottled: false,
      bufferCacheMb: 0,
    },
    gpu_t4: {
      id: 'gpu_t4',
      available: true,
      utilizationPct: 38,
      memoryUsedMb: 2640,
      temperatureC: 61,
      clockMhz: 1470,
      powerWatts: 42,
      queueLength: 1,
      thermalThrottled: false,
      bufferCacheMb: 512,
    },
    gpu_rtx3050: {
      id: 'gpu_rtx3050',
      available: true,
      utilizationPct: 14,
      memoryUsedMb: 680,
      temperatureC: 48,
      clockMhz: 1320,
      powerWatts: 21,
      queueLength: 0,
      thermalThrottled: false,
      bufferCacheMb: 128,
    },
    npu_adapter: {
      id: 'npu_adapter',
      available: true,
      utilizationPct: 9,
      memoryUsedMb: 256,
      temperatureC: 41,
      clockMhz: 1100,
      powerWatts: 6,
      queueLength: 0,
      thermalThrottled: false,
      bufferCacheMb: 128,
    },
  };
}

function makeTelemetryPoint(
  states: Record<string, DeviceRuntimeState>,
  thermalStress: boolean,
  offsetSec = 0,
): TelemetryPoint {
  const ts = Date.now() - offsetSec * 1000;
  const d = new Date(ts);
  const label = `${String(d.getMinutes()).padStart(2, '0')}:${String(
    d.getSeconds(),
  ).padStart(2, '0')}`;
  const cpu = states.cpu_xeon;
  const gpu = states.gpu_t4;
  const npu = states.npu_adapter;
  return {
    timeLabel: label,
    timestamp: ts,
    cpuUtil: Math.round(cpu.utilizationPct),
    gpuUtil: Math.round(gpu.utilizationPct),
    npuUtil: Math.round(npu.utilizationPct),
    ramUtil: Math.round((cpu.memoryUsedMb / 13004) * 100),
    vramUtil: Math.round((gpu.memoryUsedMb / 16384) * 100),
    cpuTempC: Math.round(cpu.temperatureC),
    gpuTempC: Math.round(gpu.temperatureC),
    storagePct: 41,
    networkMbps: Math.round(115 + Math.random() * 85 + (thermalStress ? 140 : 0)),
    gpuPowerW: Math.round(gpu.powerWatts),
    gpuClockMhz: Math.round(gpu.clockMhz),
  };
}

export default function App() {
  const baseProfile = useMemo(() => getBaseDeviceProfile(), []);
  const canonicalGraphs = useMemo(() => getCanonicalGraphs(), []);

  const [section, setSection] = useState<SectionId>('overview');
  const [sidebarOpen, setSidebarOpen] = useState(false);

  // Live simulated runtime states (PRD §6 & §7)
  const [deviceStates, setDeviceStates] = useState<Record<string, DeviceRuntimeState>>(
    createInitialDeviceStates,
  );
  const [streaming, setStreaming] = useState(true);
  const [thermalStress, setThermalStress] = useState(false);
  const [telemetry, setTelemetry] = useState<TelemetryPoint[]>(() => {
    const init = createInitialDeviceStates();
    return Array.from({ length: 18 }, (_, i) =>
      makeTelemetryPoint(
        {
          ...init,
          cpu_xeon: {
            ...init.cpu_xeon,
            utilizationPct: 18 + Math.round(Math.sin(i * 0.6) * 8 + Math.random() * 6),
          },
          gpu_t4: {
            ...init.gpu_t4,
            utilizationPct: 32 + Math.round(Math.cos(i * 0.5) * 12 + Math.random() * 8),
          },
        },
        false,
        (18 - i) * 2,
      ),
    );
  });

  // Persistent Benchmark DB & Scheduler Decisions (PRD §15)
  const [benchmarks, setBenchmarks] = useState<BenchmarkRecord[]>(() =>
    loadBenchmarks(),
  );
  const [decisions, setDecisions] = useState<SchedulerDecisionRecord[]>(() =>
    loadDecisions(),
  );

  // ML Engine toggles & model version
  const [deepViewEnabled, setDeepViewEnabled] = useState(true);
  const [xgbEnabled, setXgbEnabled] = useState(true);
  const [npuEnabled, setNpuEnabled] = useState(true);
  const [modelParams, setModelParams] = useState({
    versionNum: 1,
    treeCount: 64,
    learningRate: 0.15,
    maxDepth: 5,
  });

  const gbdtModel = useMemo(
    () =>
      trainGbdtRegressor(
        benchmarks,
        `gbdt-v1.${modelParams.versionNum}`,
        modelParams.treeCount,
        modelParams.learningRate,
        modelParams.maxDepth,
      ),
    [benchmarks, modelParams],
  );

  const [evalHistory, setEvalHistory] = useState<ModelEvaluationSnapshot[]>(() => [
    trainGbdtRegressor(loadBenchmarks(), 'gbdt-v1.1', 64, 0.15, 5).evaluation,
  ]);

  // DAG simulator controls (preserved exact ComputeMesh engine)
  const [graphChoice, setGraphChoice] = useState<GraphChoice>('wide');
  const [customGraph, setCustomGraph] = useState<TaskGraph | null>(null);
  const [policyId, setPolicyId] = useState<PolicyId>('ours');
  const [scenarioId, setScenarioId] = useState<ScenarioId>('normal');
  const [bwScale, setBwScale] = useState(1.0);
  const [cpuScale, setCpuScale] = useState(1.0);
  const [pageable, setPageable] = useState(false);
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);
  const [showImportModal, setShowImportModal] = useState(false);
  const [importText, setImportText] = useState(() =>
    JSON.stringify(CANONICAL_GRAPHS.mixed, null, 2),
  );
  const [importError, setImportError] = useState<string | null>(null);

  // Telemetry tick loop (respects Pause/Resume)
  useEffect(() => {
    if (!streaming) return;
    const id = window.setInterval(() => {
      setDeviceStates((prev) => {
        const next: Record<string, DeviceRuntimeState> = {};
        for (const spec of HARDWARE_CATALOG) {
          const cur = prev[spec.id];
          if (!cur.available) {
            next[spec.id] = {
              ...cur,
              utilizationPct: 0,
              powerWatts: 0,
              temperatureC: Math.max(32, cur.temperatureC - 1),
            };
            continue;
          }
          const baseUtil =
            spec.id === 'gpu_t4'
              ? thermalStress
                ? 88
                : 36
              : spec.id === 'cpu_xeon'
                ? thermalStress
                  ? 68
                  : 24
                : spec.id === 'gpu_rtx3050'
                  ? thermalStress
                    ? 55
                    : 15
                  : 10;
          const jitter = (Math.random() - 0.5) * 14;
          const util = Math.max(2, Math.min(99, baseUtil + jitter));
          const tempTarget =
            spec.id === 'gpu_t4'
              ? thermalStress
                ? 83
                : 58 + util * 0.16
              : spec.id === 'cpu_xeon'
                ? thermalStress
                  ? 76
                  : 49 + util * 0.15
                : 42 + util * 0.14;
          const temp = cur.temperatureC + (tempTarget - cur.temperatureC) * 0.35;
          const throttled =
            cur.thermalThrottled || temp >= spec.thermalThrottleC;
          const clock = throttled
            ? Math.round(spec.maxClockMhz * 0.78)
            : Math.round(spec.maxClockMhz * (0.76 + (util / 100) * 0.24));
          const power =
            spec.tdpWatts * (0.25 + (util / 100) * 0.72) * (throttled ? 0.85 : 1);
          next[spec.id] = {
            ...cur,
            utilizationPct: util,
            temperatureC: temp,
            clockMhz: clock,
            powerWatts: power,
            thermalThrottled: spec.id === 'gpu_t4' && thermalStress ? true : cur.thermalThrottled,
          };
        }
        setTelemetry((tPrev) => [...tPrev.slice(-19), makeTelemetryPoint(next, thermalStress)]);
        return next;
      });
    }, 2000);
    return () => window.clearInterval(id);
  }, [streaming, thermalStress]);

  const activeGraph = useMemo<TaskGraph>(() => {
    if (graphChoice === 'custom' && customGraph) return customGraph;
    if (graphChoice === 'deep') return canonicalGraphs[1];
    if (graphChoice === 'mixed') return canonicalGraphs[2];
    return canonicalGraphs[0];
  }, [graphChoice, customGraph, canonicalGraphs]);

  const activeProfile = useMemo(
    () => buildScenarioProfile(baseProfile, scenarioId, bwScale, cpuScale),
    [baseProfile, scenarioId, bwScale, cpuScale],
  );

  const activeScenarioMeta = useMemo(
    () => SCENARIO_LIST.find((s) => s.id === scenarioId) ?? SCENARIO_LIST[0],
    [scenarioId],
  );

  const runResult = useMemo(
    () =>
      runSingleConfig(activeGraph, baseProfile, policyId, scenarioId, {
        bandwidthScale: bwScale,
        cpuSpeedScale: cpuScale,
        pageable,
      }),
    [activeGraph, baseProfile, policyId, scenarioId, bwScale, cpuScale, pageable],
  );

  const allGraphs = useMemo(
    () => (customGraph ? [...canonicalGraphs, customGraph] : canonicalGraphs),
    [canonicalGraphs, customGraph],
  );

  const comparisonRows = useMemo(
    () => runComparisonMatrix(allGraphs, activeProfile, pageable),
    [allGraphs, activeProfile, pageable],
  );

  const sensitivityRows = useMemo(
    () => runSensitivitySweep(allGraphs, baseProfile, pageable),
    [allGraphs, baseProfile, pageable],
  );

  const handleAddBenchmark = (rec: BenchmarkRecord) => {
    const updated = [rec, ...benchmarks];
    setBenchmarks(updated);
    saveBenchmarks(updated);
  };

  const handleResetBenchmarks = () => {
    const seeded = generateSeedBenchmarks();
    setBenchmarks(seeded);
    saveBenchmarks(seeded);
  };

  const handleRecordDecision = (dec: SchedulerDecisionRecord) => {
    const updated = [dec, ...decisions];
    setDecisions(updated);
    saveDecisions(updated);
    setDeviceStates((prev) => {
      const target = prev[dec.selectedDeviceId];
      if (!target) return prev;
      return {
        ...prev,
        [dec.selectedDeviceId]: {
          ...target,
          utilizationPct: Math.min(98, target.utilizationPct + 16),
          queueLength: Math.min(5, target.queueLength + 1),
          bufferCacheMb: Math.min(2048, target.bufferCacheMb + 128),
        },
      };
    });
  };

  const handleRetrain = (
    treeCount: number,
    learningRate: number,
    maxDepth: number,
  ) => {
    const nextVersionNum = modelParams.versionNum + 1;
    const nextModel = trainGbdtRegressor(
      benchmarks,
      `gbdt-v1.${nextVersionNum}`,
      treeCount,
      learningRate,
      maxDepth,
    );
    setModelParams({ versionNum: nextVersionNum, treeCount, learningRate, maxDepth });
    setEvalHistory((prev) => [nextModel.evaluation, ...prev].slice(0, 12));
  };

  const handleToggleAvailable = (deviceId: string) => {
    setDeviceStates((prev) => ({
      ...prev,
      [deviceId]: {
        ...prev[deviceId],
        available: !prev[deviceId].available,
      },
    }));
  };

  const handleToggleThrottle = (deviceId: string) => {
    setDeviceStates((prev) => ({
      ...prev,
      [deviceId]: {
        ...prev[deviceId],
        thermalThrottled: !prev[deviceId].thermalThrottled,
      },
    }));
  };

  const handleExportTimelineCsv = () => {
    const csv = timelineToCsv(runResult.sim);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `timeline_${runResult.plan.policy}_${activeGraph.name}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleImportGraph = () => {
    setImportError(null);
    try {
      const parsed = JSON.parse(importText);
      const validated = validateGraph(parsed);
      setCustomGraph(validated);
      setGraphChoice('custom');
      setSelectedTaskId(null);
      setShowImportModal(false);
    } catch (err) {
      setImportError(
        err instanceof Error ? err.message : 'Invalid task graph JSON',
      );
    }
  };

  const activeNav = NAV_ITEMS.find((n) => n.id === section) ?? NAV_ITEMS[0];

  return (
    <div className="flex min-h-screen bg-[#0B101A] text-slate-100">
      {/* Mobile Sidebar Backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/60 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Left Sidebar Navigation (240px desktop) */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-60 flex-col border-r border-slate-800 bg-[#0D131F] transition-transform duration-200 lg:static lg:translate-x-0 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-slate-800 px-5">
          <div className="font-display text-lg font-bold tracking-tight text-slate-100 whitespace-nowrap">
            ComputeMesh
          </div>
          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            className="rounded p-1 text-slate-400 hover:bg-slate-800 lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = section === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setSection(item.id);
                  setSidebarOpen(false);
                }}
                className={`flex w-full items-center gap-3 whitespace-nowrap rounded-md px-3 py-2 text-xs font-medium transition-colors ${
                  active
                    ? 'bg-blue-600/15 text-blue-400'
                    : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="border-t border-slate-800 px-5 py-4 text-[11px] text-slate-500">
          <div className="font-medium text-slate-400">Runtime Provenance</div>
          <div className="mt-1 leading-relaxed">
            Calibrated on Colab Tesla T4 (PRD 9.1). Telemetry, NPU &amp; DeepView adapter run as browser simulations.
          </div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar Contract: Breadcrumb on left, 1 primary CTA on right */}
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-4 border-b border-slate-800 bg-[#0B101A]/95 px-5 backdrop-blur-sm">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="flex items-center gap-2 truncate text-sm">
              <span className="text-slate-500">ComputeMesh</span>
              <span className="text-slate-600">/</span>
              <span className="font-medium text-slate-100 whitespace-nowrap">
                {activeNav.label}
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setSection('scheduler')}
            className="whitespace-nowrap shrink-0 rounded-md bg-blue-600 px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-500"
          >
            Submit Workload
          </button>
        </header>

        {/* Scrollable Content Viewport */}
        <main className="mx-auto w-full max-w-[1440px] flex-1 px-5 py-6 lg:px-8">
          {section === 'overview' && (
            <OverviewView
              telemetry={telemetry}
              deviceStates={deviceStates}
              streaming={streaming}
              onToggleStreaming={() => setStreaming((s) => !s)}
              thermalStressActive={thermalStress}
              onToggleThermalStress={() => setThermalStress((s) => !s)}
              decisions={decisions}
              activeModelMape={gbdtModel.evaluation.mapePct}
              benchmarkCount={benchmarks.length}
              onNavigate={(t) => setSection(t)}
            />
          )}

          {section === 'hardware' && (
            <HardwareInventoryView
              deviceStates={deviceStates}
              onToggleAvailable={handleToggleAvailable}
              onToggleThrottle={handleToggleThrottle}
              npuEnabled={npuEnabled}
              onToggleNpu={() => setNpuEnabled((v) => !v)}
            />
          )}

          {section === 'benchmarks' && (
            <BenchmarkLabView
              benchmarks={benchmarks}
              deviceStates={deviceStates}
              onAddBenchmark={handleAddBenchmark}
              onResetBenchmarks={handleResetBenchmarks}
              pageable={pageable}
            />
          )}

          {section === 'scheduler' && (
            <SchedulerConsoleView
              deviceStates={deviceStates}
              gbdtModel={gbdtModel}
              decisions={decisions}
              onRecordDecision={handleRecordDecision}
              pageable={pageable}
              onTogglePageable={() => setPageable((v) => !v)}
              deepViewEnabled={deepViewEnabled}
              onToggleDeepView={() => setDeepViewEnabled((v) => !v)}
              xgbEnabled={xgbEnabled}
              onToggleXgb={() => setXgbEnabled((v) => !v)}
              npuEnabled={npuEnabled}
            />
          )}

          {section === 'ml' && (
            <MLLabView
              evaluation={gbdtModel.evaluation}
              history={evalHistory}
              benchmarkCount={benchmarks.length}
              deepViewEnabled={deepViewEnabled}
              xgbEnabled={xgbEnabled}
              onRetrain={handleRetrain}
            />
          )}

          {section === 'analytics' && (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
                <div>
                  <h2 className="text-xl font-semibold tracking-tight text-slate-100">
                    Analytics &amp; Sensitivity
                  </h2>
                  <p className="mt-0.5 text-xs text-slate-400">
                    Baseline policy comparisons and bandwidth/CPU speed sensitivity sweeps across canonical DAGs
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-3 text-xs">
                  <select
                    value={scenarioId}
                    onChange={(e) => setScenarioId(e.target.value as ScenarioId)}
                    className="rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-200 focus:border-blue-500 focus:outline-none"
                  >
                    {SCENARIO_LIST.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.label}
                      </option>
                    ))}
                  </select>
                  <select
                    value={graphChoice}
                    onChange={(e) => setGraphChoice(e.target.value as GraphChoice)}
                    className="rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-200 focus:border-blue-500 focus:outline-none"
                  >
                    <option value="wide">wide-12</option>
                    <option value="deep">deep-12</option>
                    <option value="mixed">mixed-resnet18</option>
                    {customGraph && <option value="custom">{customGraph.name}</option>}
                  </select>
                </div>
              </div>
              <ComparisonView
                rows={comparisonRows}
                scenarioLabel={activeScenarioMeta.label}
              />
              <SensitivityView
                rows={sensitivityRows}
                activeGraphName={activeGraph.name}
              />
            </div>
          )}

          {section === 'dag' && (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
                <div>
                  <h2 className="text-xl font-semibold tracking-tight text-slate-100">
                    Task Graph &amp; Simulator
                  </h2>
                  <p className="mt-0.5 text-xs text-slate-400">
                    Discrete-event queue simulator · {activeGraph.name} · makespan{' '}
                    <span className="font-mono text-slate-200">
                      {runResult.metrics.makespanMs.toFixed(4)} ms
                    </span>{' '}
                    (transfer overhead {runResult.metrics.transferOverheadPct.toFixed(1)}%)
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setShowImportModal(true)}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
                  >
                    <Upload className="h-3.5 w-3.5" />
                    Import DAG JSON
                  </button>
                  <button
                    type="button"
                    onClick={handleExportTimelineCsv}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Export Timeline CSV
                  </button>
                </div>
              </div>

              {/* DAG Simulator Controls */}
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
                <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
                  <div>
                    <label className="mb-1 block text-[11px] text-slate-400">
                      Task Graph
                    </label>
                    <select
                      value={graphChoice}
                      onChange={(e) => {
                        setGraphChoice(e.target.value as GraphChoice);
                        setSelectedTaskId(null);
                      }}
                      className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100 focus:border-blue-500 focus:outline-none"
                    >
                      <option value="wide">wide-12 (Parallel branches)</option>
                      <option value="deep">deep-12 (Sequential chain)</option>
                      <option value="mixed">mixed-resnet18 (Residual DAG)</option>
                      {customGraph && (
                        <option value="custom">{customGraph.name} (Imported)</option>
                      )}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] text-slate-400">
                      Scheduling Policy
                    </label>
                    <select
                      value={policyId}
                      onChange={(e) => setPolicyId(e.target.value as PolicyId)}
                      className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100 focus:border-blue-500 focus:outline-none"
                    >
                      {POLICY_LIST.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-[11px] text-slate-400">
                      Scenario
                    </label>
                    <select
                      value={scenarioId}
                      onChange={(e) => setScenarioId(e.target.value as ScenarioId)}
                      className="w-full rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100 focus:border-blue-500 focus:outline-none"
                    >
                      {SCENARIO_LIST.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="flex items-end justify-between gap-2 pb-1 text-xs">
                    <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
                      <input
                        type="checkbox"
                        checked={pageable}
                        onChange={(e) => setPageable(e.target.checked)}
                        className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900"
                      />
                      Pageable H2D
                    </label>
                    <button
                      type="button"
                      onClick={() => {
                        setBwScale(1.0);
                        setCpuScale(1.0);
                        setPageable(false);
                        setScenarioId('normal');
                      }}
                      className="text-slate-400 hover:text-slate-200"
                    >
                      Reset
                    </button>
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-1 gap-4 border-t border-slate-800 pt-3.5 md:grid-cols-2">
                  <div>
                    <div className="mb-1 flex justify-between text-xs text-slate-400">
                      <span>Bandwidth Scale</span>
                      <span className="font-mono text-slate-200">
                        {bwScale.toFixed(2)}× (H2D{' '}
                        {activeProfile.devices.cpu.bandwidthGbps.gpu.toFixed(1)} GB/s)
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.25}
                      max={2.5}
                      step={0.05}
                      value={bwScale}
                      onChange={(e) => setBwScale(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <div className="mb-1 flex justify-between text-xs text-slate-400">
                      <span>CPU Speed Scale</span>
                      <span className="font-mono text-slate-200">
                        {cpuScale.toFixed(2)}× (eff.{' '}
                        {activeProfile.devices.cpu.computeSpeedFactor.toFixed(2)}×)
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.5}
                      max={4.0}
                      step={0.1}
                      value={cpuScale}
                      onChange={(e) => setCpuScale(Number(e.target.value))}
                      className="w-full"
                    />
                  </div>
                </div>
              </div>

              <TaskDagView
                graph={activeGraph}
                plan={runResult.plan}
                selectedTaskId={selectedTaskId}
                onSelectTask={setSelectedTaskId}
              />

              <GanttTimeline
                sim={runResult.sim}
                failTimeMs={runResult.failTimeMs}
                selectedTaskId={selectedTaskId}
                onSelectTask={(tid) =>
                  setSelectedTaskId((prev) => (prev === tid ? null : tid))
                }
              />

              <TaskTable
                graph={activeGraph}
                plan={runResult.plan}
                profile={activeProfile}
                selectedTaskId={selectedTaskId}
                onSelectTask={setSelectedTaskId}
              />
            </div>
          )}
        </main>
      </div>

      {/* Import DAG Modal */}
      {showImportModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-2xl rounded-lg border border-slate-700 bg-[#111827] shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Import Task Graph JSON
                </h2>
                <p className="text-xs text-slate-400">
                  Validated for acyclic dependencies, positive costs, and unique task IDs.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowImportModal(false)}
                className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="p-5">
              <textarea
                value={importText}
                onChange={(e) => setImportText(e.target.value)}
                rows={14}
                spellCheck={false}
                className="w-full rounded-md border border-slate-700 bg-slate-950 p-3 font-mono text-xs text-slate-200 focus:border-blue-500 focus:outline-none"
              />
              {importError && (
                <div className="mt-3 rounded-md border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
                  {importError}
                </div>
              )}
              <div className="mt-4 flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowImportModal(false)}
                  className="rounded-md border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={handleImportGraph}
                  className="rounded-md bg-blue-600 px-4 py-1.5 text-xs font-medium text-white hover:bg-blue-500"
                >
                  Validate &amp; Load Graph
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
