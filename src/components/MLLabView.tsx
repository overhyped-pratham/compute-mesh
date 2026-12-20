import { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { RefreshCw } from 'lucide-react';
import { DEEPVIEW_GPU_MATRIX } from '../lib/hardwareCatalog';
import type { ModelEvaluationSnapshot } from '../lib/runtimeTypes';

interface MLLabViewProps {
  evaluation: ModelEvaluationSnapshot;
  history: ModelEvaluationSnapshot[];
  benchmarkCount: number;
  deepViewEnabled: boolean;
  xgbEnabled: boolean;
  onRetrain: (treeCount: number, learningRate: number, maxDepth: number) => void;
}

export function MLLabView({
  evaluation,
  history,
  benchmarkCount,
  deepViewEnabled,
  xgbEnabled,
  onRetrain,
}: MLLabViewProps) {
  const [treeCount, setTreeCount] = useState(evaluation.treeCount);
  const [learningRate, setLearningRate] = useState(evaluation.learningRate);
  const [maxDepth, setMaxDepth] = useState(evaluation.maxDepth);
  const [training, setTraining] = useState(false);

  const maxAxis = Math.max(
    10,
    ...evaluation.testPoints.map((p) => Math.max(p.actualMs, p.predictedMs)),
  );

  const handleTrain = () => {
    setTraining(true);
    window.setTimeout(() => {
      onRetrain(treeCount, learningRate, maxDepth);
      setTraining(false);
    }, 120);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            ML Performance Lab
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Hybrid prediction engine: DeepView.Predict adapter ({deepViewEnabled ? 'enabled' : 'disabled'}) · Browser GBDT / XGBoost-style regressor ({xgbEnabled ? 'enabled' : 'disabled'})
          </p>
        </div>
        <div className="font-mono text-xs text-slate-400">
          Model {evaluation.version} · {benchmarkCount} empirical rows
        </div>
      </div>

      {/* Model Evaluation KPI Strip */}
      <div className="grid grid-cols-2 divide-y divide-slate-800 rounded-lg border border-slate-800 bg-[#111827] lg:grid-cols-4 lg:divide-x lg:divide-y-0">
        <div className="p-5">
          <div className="text-xs text-slate-400">Held-Out MAPE (Target ≤ 25%)</div>
          <div
            className={`mt-1.5 font-mono text-3xl font-semibold tabular-nums ${
              evaluation.meetsTargetMape ? 'text-emerald-400' : 'text-amber-400'
            }`}
          >
            {evaluation.mapePct.toFixed(1)}%
          </div>
          <div className="mt-1.5 text-xs text-slate-500">
            {evaluation.meetsTargetMape
              ? 'Meets PRD §9.2 target on held-out split'
              : 'Above 25% target — add more benchmarks'}
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-400">MAE (Mean Absolute Error)</div>
          <div className="mt-1.5 font-mono text-3xl font-semibold tabular-nums text-slate-100">
            {evaluation.maeMs.toFixed(2)}
            <span className="ml-1 text-sm font-normal text-slate-500">ms</span>
          </div>
          <div className="mt-1.5 text-xs text-slate-500">
            RMSE {evaluation.rmseMs.toFixed(2)} ms
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-400">R² Coefficient</div>
          <div className="mt-1.5 font-mono text-3xl font-semibold tabular-nums text-blue-400">
            {evaluation.r2Score.toFixed(3)}
          </div>
          <div className="mt-1.5 font-mono text-xs text-slate-500">
            {evaluation.trainSamples} train / {evaluation.testSamples} test
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-400">Hyperparameters</div>
          <div className="mt-1.5 font-mono text-lg font-semibold tabular-nums text-slate-100">
            {evaluation.treeCount} trees · d={evaluation.maxDepth}
          </div>
          <div className="mt-2 font-mono text-xs text-slate-500">
            lr={evaluation.learningRate.toFixed(2)} · log1p target
          </div>
        </div>
      </div>

      {/* Retraining Controls */}
      <div className="rounded-lg border border-slate-800 bg-[#111827] p-5">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="grid flex-1 grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <div className="mb-1 flex justify-between text-xs text-slate-400">
                <span>Boosted Trees</span>
                <span className="font-mono text-slate-200">{treeCount}</span>
              </div>
              <input
                type="range"
                min={12}
                max={80}
                step={4}
                value={treeCount}
                onChange={(e) => setTreeCount(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <div>
              <div className="mb-1 flex justify-between text-xs text-slate-400">
                <span>Learning Rate</span>
                <span className="font-mono text-slate-200">
                  {learningRate.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.35}
                step={0.01}
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <div>
              <div className="mb-1 flex justify-between text-xs text-slate-400">
                <span>Max Tree Depth</span>
                <span className="font-mono text-slate-200">{maxDepth}</span>
              </div>
              <input
                type="range"
                min={2}
                max={6}
                step={1}
                value={maxDepth}
                onChange={(e) => setMaxDepth(Number(e.target.value))}
                className="w-full"
              />
            </div>
          </div>

          <button
            type="button"
            onClick={handleTrain}
            disabled={training}
            className="inline-flex items-center gap-2 whitespace-nowrap rounded-md bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-500 disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${training ? 'animate-spin' : ''}`} />
            {training ? 'Training…' : 'Retrain GBDT Model'}
          </button>
        </div>
      </div>

      {/* Charts: Predicted vs Actual + Feature Importance */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-5">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-slate-100">
              Predicted vs Actual Execution Time
            </h3>
            <p className="text-xs text-slate-400">
              Held-out test split ({evaluation.testSamples} configs) · diagonal line indicates zero error
            </p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 8, right: 16, left: -8, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  type="number"
                  dataKey="actualMs"
                  name="Actual"
                  unit=" ms"
                  domain={[0, Math.ceil(maxAxis * 1.05)]}
                  tick={{ fontSize: 10, fill: '#94a3b8' }}
                  axisLine={{ stroke: '#1e293b' }}
                  tickLine={false}
                />
                <YAxis
                  type="number"
                  dataKey="predictedMs"
                  name="Predicted"
                  unit=" ms"
                  domain={[0, Math.ceil(maxAxis * 1.05)]}
                  tick={{ fontSize: 10, fill: '#94a3b8' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3', stroke: '#475569' }}
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '6px',
                    fontSize: '12px',
                  }}
                  formatter={(v: unknown) => `${Number(v).toFixed(2)} ms`}
                />
                <ReferenceLine
                  segment={[
                    { x: 0, y: 0 },
                    { x: Math.ceil(maxAxis * 1.05), y: Math.ceil(maxAxis * 1.05) },
                  ]}
                  stroke="#475569"
                  strokeDasharray="4 4"
                />
                <Scatter
                  name="Test samples"
                  data={evaluation.testPoints}
                  fill="#3b82f6"
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#111827] p-5">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-slate-100">
              Feature Importance (Normalized Split Gain)
            </h3>
            <p className="text-xs text-slate-400">
              Extracted from active gradient-boosted regression trees
            </p>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={evaluation.featureImportances}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  type="number"
                  unit="%"
                  tick={{ fontSize: 10, fill: '#94a3b8' }}
                  axisLine={{ stroke: '#1e293b' }}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="label"
                  width={150}
                  tick={{ fontSize: 11, fill: '#cbd5e1' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '6px',
                    fontSize: '12px',
                  }}
                  formatter={(v: unknown) => [`${Number(v).toFixed(1)}%`, 'Importance']}
                />
                <Bar dataKey="importancePct" fill="#3b82f6" radius={[0, 3, 3, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* DeepView.Predict Optional Adapter Matrix */}
      <div className="rounded-lg border border-slate-800 bg-[#111827]">
        <div className="border-b border-slate-800 px-5 py-4">
          <h3 className="text-sm font-semibold text-slate-100">
            DeepView.Predict Optional Adapter Compatibility (PRD §9.1)
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            Experimental pinned-version integration (Apache-2.0 · repository archived May 27, 2026). Only supported PyTorch workloads on listed GPUs use Case A; all others fall back to XGBoost (Case B) or analytical costing (Case C).
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
              <tr>
                <th className="px-5 py-2.5 font-medium">GPU Model</th>
                <th className="px-4 py-2.5 font-medium">Architecture</th>
                <th className="px-4 py-2.5 font-medium">Adapter Status</th>
                <th className="px-5 py-2.5 font-medium">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {DEEPVIEW_GPU_MATRIX.map((row) => (
                <tr key={row.gpuName} className="hover:bg-slate-800/40">
                  <td className="px-5 py-2.5 font-medium text-slate-200">
                    {row.gpuName}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-400">
                    {row.architecture}
                  </td>
                  <td
                    className={`px-4 py-2.5 font-medium ${
                      row.supported ? 'text-emerald-400' : 'text-amber-400'
                    }`}
                  >
                    {row.statusLabel}
                  </td>
                  <td className="px-5 py-2.5 text-slate-400">{row.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Evaluation History */}
      {history.length > 0 && (
        <div className="rounded-lg border border-slate-800 bg-[#111827]">
          <div className="border-b border-slate-800 px-5 py-3.5">
            <h3 className="text-sm font-semibold text-slate-100">
              Model Evaluation History
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
                <tr>
                  <th className="px-5 py-2.5 font-medium">Version</th>
                  <th className="px-4 py-2.5 text-right font-medium">Samples (Tr / Te)</th>
                  <th className="px-4 py-2.5 text-right font-medium">Config</th>
                  <th className="px-4 py-2.5 text-right font-medium">MAE</th>
                  <th className="px-4 py-2.5 text-right font-medium">RMSE</th>
                  <th className="px-4 py-2.5 text-right font-medium">MAPE</th>
                  <th className="px-5 py-2.5 text-right font-medium">R²</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {history.map((h) => (
                  <tr key={`${h.version}-${h.trainedAt}`} className="hover:bg-slate-800/40">
                    <td className="px-5 py-2.5 font-mono text-slate-200">{h.version}</td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-400">
                      {h.trainSamples} / {h.testSamples}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-400">
                      {h.treeCount}t · d{h.maxDepth} · lr{h.learningRate.toFixed(2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-200">
                      {h.maeMs.toFixed(2)} ms
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-300">
                      {h.rmseMs.toFixed(2)} ms
                    </td>
                    <td
                      className={`px-4 py-2.5 text-right font-mono tabular-nums ${
                        h.meetsTargetMape ? 'text-emerald-400' : 'text-amber-400'
                      }`}
                    >
                      {h.mapePct.toFixed(1)}%
                    </td>
                    <td className="px-5 py-2.5 text-right font-mono tabular-nums text-blue-400">
                      {h.r2Score.toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
