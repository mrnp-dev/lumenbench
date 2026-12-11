import { Save, X } from "lucide-react";
import { useEffect, useState } from "react";
import type { AppSettings, ModelConfig, VMMode } from "../types";

interface SettingsModalProps {
  open: boolean;
  settings: AppSettings | null;
  models: ModelConfig[];
  onClose: () => void;
  onSave: (patch: Partial<AppSettings>) => Promise<void>;
}

export function SettingsModal({ open, settings, models, onClose, onSave }: SettingsModalProps) {
  const [idleMins, setIdleMins] = useState(15);
  const [vmMode, setVmMode] = useState<VMMode>("shared_vm");
  const [maxConcurrentVms, setMaxConcurrentVms] = useState(3);
  const [cuThreshold, setCuThreshold] = useState<string>("");
  const [preferDrive, setPreferDrive] = useState(true);
  const [allowGpuFallback, setAllowGpuFallback] = useState(true);
  const [agentGpuControl, setAgentGpuControl] = useState(false);
  const [defaultModel, setDefaultModel] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (settings) {
      setIdleMins(settings.idle_timeout_minutes);
      setVmMode(settings.vm_mode ?? "shared_vm");
      setMaxConcurrentVms(settings.max_concurrent_vms ?? 3);
      setCuThreshold(settings.cu_alert_threshold !== null ? String(settings.cu_alert_threshold) : "");
      setPreferDrive(settings.prefer_drive_cache);
      setAllowGpuFallback(settings.allow_gpu_fallback ?? true);
      setAgentGpuControl(settings.agent_gpu_control ?? false);
      setDefaultModel(settings.default_model_id ?? models[0]?.id ?? "");
    }
  }, [settings, models]);

  if (!open) return null;

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      await onSave({
        idle_timeout_minutes: idleMins,
        vm_mode: vmMode,
        max_concurrent_vms: maxConcurrentVms,
        cu_alert_threshold: cuThreshold.trim() ? Number(cuThreshold) : null,
        prefer_drive_cache: preferDrive,
        allow_gpu_fallback: allowGpuFallback,
        agent_gpu_control: agentGpuControl,
        default_model_id: defaultModel || null,
      });
      onClose();
    } finally {
      setSaving(false);
    }
  };

  const inputCls =
    "mt-1 w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs text-zinc-900 outline-none focus:border-zinc-400 dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100";

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-2xl border border-zinc-200 bg-white p-6 shadow-2xl dark:border-zinc-700/80 dark:bg-chatdark-elevated">
        <div className="flex items-center justify-between border-b border-zinc-200 pb-3 dark:border-zinc-700">
          <h3 className="text-base font-semibold text-zinc-900 dark:text-white">
            Runtime &amp; Watchdog Settings
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="text-zinc-400 hover:text-zinc-800 dark:hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <form onSubmit={submit} className="mt-4 space-y-4 text-sm">
          <div>
            <label className="block text-xs text-zinc-500 dark:text-zinc-400">
              Runtime VM Mode
            </label>
            <select
              value={vmMode}
              onChange={(e) => setVmMode(e.target.value as VMMode)}
              className={inputCls}
            >
              <option value="shared_vm">
                Shared Single VM (Colab Pro — 1 GPU, fast NVMe hot-swap)
              </option>
              <option value="multi_vm">
                Multi-VM Per Chat (Colab Pro+ / Multi-session)
              </option>
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-zinc-500 dark:text-zinc-400">
                Auto-Idle Timeout (min)
              </label>
              <input
                type="number"
                min={1}
                max={240}
                value={idleMins}
                onChange={(e) => setIdleMins(Number(e.target.value))}
                className={`${inputCls} font-mono`}
              />
            </div>

            <div>
              <label className="block text-xs text-zinc-500 dark:text-zinc-400">
                Max Concurrent VMs
              </label>
              <input
                type="number"
                min={1}
                max={5}
                disabled={vmMode === "shared_vm"}
                title={vmMode === "shared_vm" ? "Applies in Multi-VM mode" : undefined}
                value={maxConcurrentVms}
                onChange={(e) => setMaxConcurrentVms(Number(e.target.value))}
                className={`${inputCls} font-mono disabled:cursor-not-allowed disabled:opacity-50`}
              />
            </div>
          </div>

          <div>
            <label className="block text-xs text-zinc-500 dark:text-zinc-400">
              Compute Unit Balance Alert Threshold (optional)
            </label>
            <input
              type="number"
              min={0}
              step="0.5"
              placeholder="e.g. 15.0"
              value={cuThreshold}
              onChange={(e) => setCuThreshold(e.target.value)}
              className={`${inputCls} font-mono`}
            />
          </div>

          <div>
            <label className="block text-xs text-zinc-500 dark:text-zinc-400">Default Launch Model</label>
            <select
              value={defaultModel}
              onChange={(e) => setDefaultModel(e.target.value)}
              className={inputCls}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.gpu})
                </option>
              ))}
            </select>
          </div>

          <label className="flex items-center gap-2.5 text-xs text-zinc-700 dark:text-zinc-300">
            <input
              type="checkbox"
              checked={preferDrive}
              onChange={(e) => setPreferDrive(e.target.checked)}
              className="h-4 w-4 rounded border-zinc-300 accent-zinc-900 dark:border-zinc-700 dark:accent-white"
            />
            Prefer Google Drive persistent caching across VM restarts
          </label>

          <label className="flex items-center gap-2.5 text-xs text-zinc-700 dark:text-zinc-300">
            <input
              type="checkbox"
              checked={allowGpuFallback}
              onChange={(e) => setAllowGpuFallback(e.target.checked)}
              className="h-4 w-4 rounded border-zinc-300 accent-zinc-900 dark:border-zinc-700 dark:accent-white"
            />
            Automatically fall back to T4 when L4 is unavailable (HTTP 503)
          </label>

          <label className="flex items-start gap-2.5 text-xs text-zinc-700 dark:text-zinc-300">
            <input
              type="checkbox"
              checked={agentGpuControl}
              onChange={(e) => setAgentGpuControl(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-zinc-300 accent-zinc-900 dark:border-zinc-700 dark:accent-white"
            />
            <span>
              Allow AI agents (MCP) to start and stop GPUs
              <span className="mt-0.5 block text-[11px] text-zinc-400 dark:text-zinc-500">
                Off by default. Booting a GPU spends Colab compute units. Agents can always add and edit models
                without it.
              </span>
            </span>
          </label>

          <div className="rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-500 dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-400">
            HF Token (.env):{" "}
            <span className={settings?.hf_token_configured ? "text-emerald-600 dark:text-emerald-400" : "text-zinc-500"}>
              {settings?.hf_token_configured ? "Configured" : "Not configured (public repos only)"}
            </span>
          </div>

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-zinc-200 px-3 py-1.5 text-xs text-zinc-700 hover:bg-zinc-100 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={saving}
              className="inline-flex items-center gap-1.5 rounded-xl bg-zinc-900 px-4 py-1.5 text-xs font-semibold text-white hover:bg-zinc-700 disabled:opacity-50 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
            >
              <Save className="h-3.5 w-3.5" />
              {saving ? "Saving..." : "Save"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
