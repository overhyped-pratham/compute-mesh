import { CALIBRATION_DATA, ENVIRONMENT_SUMMARY } from '../lib/canonicalData';
import { HARDWARE_CATALOG } from '../lib/hardwareCatalog';
import type { DeviceRuntimeState } from '../lib/runtimeTypes';

interface HardwareInventoryViewProps {
  deviceStates: Record<string, DeviceRuntimeState>;
  onToggleAvailable: (deviceId: string) => void;
  onToggleThrottle: (deviceId: string) => void;
  npuEnabled: boolean;
  onToggleNpu: () => void;
}

export function HardwareInventoryView({
  deviceStates,
  onToggleAvailable,
  onToggleThrottle,
  npuEnabled,
  onToggleNpu,
}: HardwareInventoryViewProps) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-slate-100">
            Hardware Inventory
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Capability profiles across CPU, NVIDIA CUDA GPUs, and simulated NPU adapter · Measured vs Spec honestly labelled
          </p>
        </div>
        <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-300">
          <input
            type="checkbox"
            checked={npuEnabled}
            onChange={onToggleNpu}
            className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-blue-500"
          />
          Enable Simulated NPU Adapter
        </label>
      </div>

      {/* Device Matrix Table — clean single-elevation hairline layout */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {HARDWARE_CATALOG.map((dev) => {
          const state = deviceStates[dev.id];
          const isOnline = state?.available ?? false;
          const isThrottled = state?.thermalThrottled ?? false;
          const memGb = (dev.memoryMb / 1024).toFixed(1);
          const usedGb = ((state?.memoryUsedMb ?? 0) / 1024).toFixed(2);

          return (
            <div
              key={dev.id}
              className="flex flex-col justify-between rounded-lg border border-slate-800 bg-[#111827] p-5"
            >
              <div>
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h3 className="text-base font-semibold text-slate-100">
                      {dev.name}
                    </h3>
                    <p className="mt-0.5 text-xs text-slate-400">
                      {dev.type.toUpperCase()} · {dev.architecture} · {dev.dataTag}
                    </p>
                  </div>
                  <span
                    className={`font-mono text-xs font-medium ${
                      isOnline ? 'text-emerald-400' : 'text-rose-400'
                    }`}
                  >
                    {isOnline ? (isThrottled ? 'Throttled' : 'Available') : 'Offline'}
                  </span>
                </div>

                <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 border-t border-slate-800 pt-4 text-xs">
                  <div>
                    <dt className="text-slate-500">Compute Capability</dt>
                    <dd className="mt-0.5 font-mono text-slate-200">
                      {dev.computeCapability}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Execution Backend</dt>
                    <dd className="mt-0.5 text-slate-200">{dev.backend}</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Memory Capacity</dt>
                    <dd className="mt-0.5 font-mono tabular-nums text-slate-200">
                      {memGb} GB ({usedGb} GB used)
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Peak Memory Bandwidth</dt>
                    <dd className="mt-0.5 font-mono tabular-nums text-slate-200">
                      {dev.memoryBandwidthGbps.toFixed(1)} GB/s
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Interconnect (Pinned)</dt>
                    <dd className="mt-0.5 font-mono tabular-nums text-slate-200">
                      {dev.type === 'cpu'
                        ? 'Host resident (0 copy)'
                        : `H2D ${dev.h2dBandwidthGbps} / D2H ${dev.d2hBandwidthGbps} GB/s`}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">DeepView.Predict</dt>
                    <dd
                      className={`mt-0.5 ${
                        dev.deepViewSupported ? 'text-emerald-400' : 'text-slate-400'
                      }`}
                    >
                      {dev.deepViewSupported ? 'Supported profile' : 'Not supported'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Supported Precision</dt>
                    <dd className="mt-0.5 font-mono uppercase text-slate-200">
                      {dev.supportedPrecisions.join(' / ')}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Temperature / TDP</dt>
                    <dd className="mt-0.5 font-mono tabular-nums text-slate-200">
                      {state?.temperatureC ?? 45}°C · {dev.tdpWatts} W
                    </dd>
                  </div>
                </dl>

                <p className="mt-4 text-xs leading-relaxed text-slate-400">
                  {dev.specNotes}
                </p>
              </div>

              <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-800 pt-4">
                <button
                  type="button"
                  onClick={() => onToggleAvailable(dev.id)}
                  className="rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
                >
                  {isOnline ? 'Take Offline' : 'Bring Online'}
                </button>
                <button
                  type="button"
                  onClick={() => onToggleThrottle(dev.id)}
                  className={`rounded-md border px-3 py-1.5 text-xs font-medium transition-colors ${
                    isThrottled
                      ? 'border-amber-500/60 bg-amber-500/10 text-amber-300'
                      : 'border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800'
                  }`}
                >
                  {isThrottled ? 'Clear Thermal Throttle' : 'Trigger Throttle'}
                </button>
              </div>
            </div>
          );
        })}
      </div>

      {/* Reference Environment & PRD 9.1 Measured Runs */}
      <div className="rounded-lg border border-slate-800 bg-[#111827]">
        <div className="border-b border-slate-800 px-5 py-4">
          <h3 className="text-sm font-semibold text-slate-100">
            Measured Calibration Reference (Colab Tesla T4 · PRD Section 9.1)
          </h3>
          <div className="mt-1 space-y-0.5 font-mono text-xs text-slate-400">
            {ENVIRONMENT_SUMMARY.map((line) => (
              <div key={line}>{line}</div>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/60 text-slate-400">
              <tr>
                <th className="px-5 py-2.5 font-medium">Metric</th>
                <th className="px-4 py-2.5 font-medium">Device</th>
                <th className="px-4 py-2.5 font-medium">Size</th>
                <th className="px-4 py-2.5 text-right font-medium">Run 1</th>
                <th className="px-4 py-2.5 text-right font-medium">Run 2</th>
                <th className="px-4 py-2.5 text-right font-medium">Run 3</th>
                <th className="px-4 py-2.5 font-medium">Provenance</th>
                <th className="px-5 py-2.5 font-medium">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {CALIBRATION_DATA.map((row) => (
                <tr
                  key={`${row.metric}-${row.device}-${row.precision}-${row.size}`}
                  className="hover:bg-slate-800/40"
                >
                  <td className="px-5 py-2.5 font-mono text-slate-200">
                    {row.metric}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-400">
                    {row.device}
                    {row.precision !== 'n/a' ? ` (${row.precision})` : ''}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-400">
                    {row.size}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-200">
                    {row.run1} {row.unit}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-200">
                    {row.run2} {row.unit}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-slate-200">
                    {row.run3} {row.unit}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-emerald-400">
                    {row.tag}
                  </td>
                  <td className="px-5 py-2.5 text-slate-400">{row.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
