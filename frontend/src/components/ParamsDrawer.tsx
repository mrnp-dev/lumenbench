import { Check, Dices, Loader2, RotateCcw, Save, X } from "lucide-react";
import { useEffect, useState } from "react";
import type { ModelConfig } from "../types";

interface ParamsDrawerProps {
  model: ModelConfig | undefined;
  params: Record<string, unknown>;
  onChange: (next: Record<string, unknown>) => void;
  onReset: () => void;
  onClose: () => void;
  /** Save the current parameters as this model's defaults. */
  onSaveDefaults?: () => Promise<unknown>;
  /** Drop saved defaults and go back to the registry's. */
  onRestoreFactoryDefaults?: () => Promise<unknown>;
}

const isOn = (v: unknown) => v === true || v === "true" || v === 1;

export function ParamsDrawer({
  model,
  params,
  onChange,
  onReset,
  onClose,
  onSaveDefaults,
  onRestoreFactoryDefaults,
}: ParamsDrawerProps) {
  const [saving, setSaving] = useState<"save" | "factory" | null>(null);
  const [savedFlash, setSavedFlash] = useState(false);
  useEffect(() => {
    if (!savedFlash) return;
    const t = setTimeout(() => setSavedFlash(false), 1800);
    return () => clearTimeout(t);
  }, [savedFlash]);

  if (!model) return null;

  const isDefault =
    Object.keys(model.defaults).length > 0 &&
    Object.entries(model.defaults).every(([k, v]) => params[k] === v) &&
    Object.keys(params).every((k) => k in model.defaults);

  const runSave = async (kind: "save" | "factory") => {
    const fn = kind === "save" ? onSaveDefaults : onRestoreFactoryDefaults;
    if (!fn || saving) return;
    setSaving(kind);
    try {
      await fn();
      if (kind === "save") setSavedFlash(true);
    } catch {
      // the caller shows the error banner
    } finally {
      setSaving(null);
    }
  };

  const setVal = (key: string, value: unknown) => {
    onChange({ ...params, [key]: value });
  };

  const loras = model.source.loras ?? [];
  const toggleLoras = loras.filter((l) => l.toggle_param);
  // Legacy models (no per-LoRA controls) keep one global LoRA scale slider.
  const hasControls = loras.some((l) => l.scale_param || l.toggle_param);
  const isVideo = model.modality === "image_to_video";
  const showLoraScale = hasControls ? loras.some((l) => l.scale_param === "lora_scale") : loras.length > 0;

  const setToggle = (lora: (typeof loras)[number], on: boolean) => {
    const key = lora.toggle_param as string;
    const preset = lora.preset ?? {};
    const presetOff = lora.preset_off ?? {};
    const next: Record<string, unknown> = { ...params, [key]: on };
    for (const [k, v] of Object.entries(preset)) {
      // On: apply the preset. Off: `preset_off`, else the value from whichever defaults have the
      // toggle off (saved defaults first, then factory), so a saved "fast" default is not restored.
      const fromOff = (src?: Record<string, unknown>) => (src && !isOn(src[key]) ? src[k] : undefined);
      next[k] = on ? v : presetOff[k] ?? fromOff(model.defaults) ?? fromOff(model.factory_defaults) ?? next[k];
    }
    onChange(next);
  };

  return (
    <aside className="flex w-72 shrink-0 flex-col border-l border-zinc-200 bg-[#f9f9f9] p-4 dark:border-chatdark-border dark:bg-chatdark-sidebar">
      <div className="flex items-center justify-between border-b border-zinc-200 pb-3 dark:border-chatdark-border">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-700 dark:text-zinc-200">
            Parameters
          </h3>
          <p className="mt-0.5 text-[11px] text-zinc-400 dark:text-zinc-500">{model.adapter}</p>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onReset}
            title="Reset to model defaults"
            className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-white"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onClose}
            title="Close parameters"
            className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div className="mt-4 flex-1 space-y-4 overflow-y-auto pr-1 text-xs">
        {model.modality === "image_edit" || isVideo ? (
          <>
            {toggleLoras.map((lora) => {
              const on = Boolean(params[lora.toggle_param as string]);
              const preset = lora.preset ?? {};
              const presetText = Object.entries(preset)
                .filter(([k]) => k !== "guidance_scale_2")
                .map(([k, v]) => `${k === "num_inference_steps" ? "steps" : k === "true_cfg_scale" || k === "guidance_scale" ? "CFG" : k} ${v}`)
                .join(", ");
              return (
                <label
                  key={lora.id}
                  className="flex cursor-pointer items-start justify-between gap-3 rounded-xl border border-zinc-200 bg-white px-3 py-2 dark:border-zinc-700 dark:bg-chatdark-bg"
                >
                  <span>
                    <span className="block font-medium text-zinc-800 dark:text-zinc-100">{lora.label || lora.id}</span>
                    {presetText && (
                      <span className="mt-0.5 block text-[11px] text-zinc-400 dark:text-zinc-500">
                        Sets {presetText}. Turn off to restore defaults.
                      </span>
                    )}
                  </span>
                  <input
                    type="checkbox"
                    checked={on}
                    onChange={(e) => setToggle(lora, e.target.checked)}
                    className="mt-0.5 h-4 w-4 accent-zinc-900 dark:accent-white"
                  />
                </label>
              );
            })}

            <div>
              <div className="flex justify-between text-zinc-700 dark:text-zinc-300">
                <span>Inference Steps</span>
                <span className="font-mono">{Number(params.num_inference_steps ?? 40)}</span>
              </div>
              <input
                type="range"
                min={4}
                max={50}
                step={1}
                value={Number(params.num_inference_steps ?? 40)}
                onChange={(e) => setVal("num_inference_steps", Number(e.target.value))}
                className="mt-1.5 w-full accent-zinc-900 dark:accent-white"
              />
            </div>

            {isVideo && (
              <>
                {(
                  [
                    ["guidance_scale", "Guidance (high-noise expert)"],
                    ["guidance_scale_2", "Guidance (low-noise expert)"],
                  ] as const
                ).map(([key, label]) => (
                  <div key={key}>
                    <div className="flex justify-between text-zinc-700 dark:text-zinc-300">
                      <span>{label}</span>
                      <span className="font-mono">{Number(params[key] ?? 1.0).toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={8}
                      step={0.5}
                      value={Number(params[key] ?? 1.0)}
                      onChange={(e) => setVal(key, Number(e.target.value))}
                      className="mt-1.5 w-full accent-zinc-900 dark:accent-white"
                    />
                  </div>
                ))}
                <p className="-mt-2 text-[11px] text-zinc-400 dark:text-zinc-500">
                  Keep at 1.0 with Lightning. Without it, ~3.5 (negative prompt only works above 1).
                </p>

                <div className="grid grid-cols-2 gap-2">
                  <label className="block text-zinc-700 dark:text-zinc-300">
                    Frames
                    <select
                      value={Number(params.num_frames ?? 81)}
                      onChange={(e) => setVal("num_frames", Number(e.target.value))}
                      className="mt-1 w-full rounded-xl border border-zinc-200 bg-white px-2 py-1.5 font-mono text-zinc-900 outline-none dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100"
                    >
                      {[33, 49, 65, 81, 97, 121].map((n) => (
                        <option key={n} value={n}>
                          {n} (~{(n / Number(params.fps ?? 16)).toFixed(1)}s)
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="block text-zinc-700 dark:text-zinc-300">
                    FPS
                    <input
                      type="number"
                      min={8}
                      max={30}
                      value={Number(params.fps ?? 16)}
                      onChange={(e) => setVal("fps", Number(e.target.value))}
                      className="mt-1 w-full rounded-xl border border-zinc-200 bg-white px-2 py-1.5 font-mono text-zinc-900 outline-none dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100"
                    />
                  </label>
                </div>

                <label className="block text-zinc-700 dark:text-zinc-300">
                  Resolution (area, keeps image aspect)
                  <select
                    value={Number(params.max_area ?? 399360)}
                    onChange={(e) => setVal("max_area", Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-zinc-200 bg-white px-2 py-1.5 text-zinc-900 outline-none dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100"
                  >
                    <option value={480 * 640}>Low (~480×640) — fastest</option>
                    <option value={480 * 832}>480p (~480×832) — recommended</option>
                    <option value={576 * 1024}>576p (~576×1024) — slower</option>
                    <option value={720 * 1280}>720p (~720×1280) — very slow on L4</option>
                  </select>
                </label>
              </>
            )}

            {!isVideo && (
            <>
            <div>
              <div className="flex justify-between text-zinc-700 dark:text-zinc-300">
                <span>True CFG Scale</span>
                <span className="font-mono">{Number(params.true_cfg_scale ?? 4.0).toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={1}
                max={10}
                step={0.5}
                value={Number(params.true_cfg_scale ?? 4.0)}
                onChange={(e) => setVal("true_cfg_scale", Number(e.target.value))}
                className="mt-1.5 w-full accent-zinc-900 dark:accent-white"
              />
            </div>

            <div>
              <div className="flex justify-between text-zinc-700 dark:text-zinc-300">
                <span>Guidance Scale</span>
                <span className="font-mono">{Number(params.guidance_scale ?? 1.0).toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={10}
                step={0.5}
                value={Number(params.guidance_scale ?? 1.0)}
                onChange={(e) => setVal("guidance_scale", Number(e.target.value))}
                className="mt-1.5 w-full accent-zinc-900 dark:accent-white"
              />
              <p className="mt-1 text-[11px] text-zinc-400 dark:text-zinc-500">
                No effect on Qwen Image Edit 2511 (not guidance-distilled). Use True CFG Scale instead.
              </p>
            </div>
            </>
            )}

            {showLoraScale && (
            <div>
              <div className="flex justify-between text-zinc-700 dark:text-zinc-300">
                <span>LoRA strength</span>
                <span className="font-mono">{Number(params.lora_scale ?? 1.0).toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={Number(params.lora_scale ?? 1.0)}
                onChange={(e) => setVal("lora_scale", Number(e.target.value))}
                className="mt-1.5 w-full accent-zinc-900 dark:accent-white"
              />
            </div>
            )}

            <div>
              <label className="block text-zinc-700 dark:text-zinc-300">Seed (-1 = random)</label>
              <div className="mt-1 flex gap-1.5">
                <input
                  type="number"
                  value={Number(params.seed ?? -1)}
                  onChange={(e) => setVal("seed", Number(e.target.value))}
                  className="w-full rounded-xl border border-zinc-200 bg-white px-2.5 py-1.5 font-mono text-zinc-900 outline-none focus:border-zinc-400 dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100"
                />
                <button
                  type="button"
                  onClick={() => setVal("seed", -1)}
                  title="Randomize seed"
                  className="rounded-xl border border-zinc-200 bg-white px-2 text-zinc-600 hover:text-zinc-900 dark:border-zinc-700 dark:bg-chatdark-elevated dark:text-zinc-300 dark:hover:text-white"
                >
                  <Dices className="h-4 w-4" />
                </button>
              </div>
            </div>

            <div>
              <label className="block text-zinc-700 dark:text-zinc-300">Negative Prompt</label>
              <textarea
                rows={3}
                value={String(params.negative_prompt ?? " ")}
                onChange={(e) => setVal("negative_prompt", e.target.value)}
                className="mt-1 w-full rounded-xl border border-zinc-200 bg-white px-2.5 py-1.5 text-zinc-900 outline-none focus:border-zinc-400 dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100"
              />
            </div>
          </>
        ) : (
          <>
            <div>
              <label className="block text-zinc-700 dark:text-zinc-300">System Prompt</label>
              <textarea
                rows={4}
                value={String(params.system_prompt ?? "")}
                onChange={(e) => setVal("system_prompt", e.target.value)}
                className="mt-1 w-full rounded-xl border border-zinc-200 bg-white px-2.5 py-1.5 text-zinc-900 outline-none focus:border-zinc-400 dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100"
              />
            </div>

            <div>
              <div className="flex justify-between text-zinc-700 dark:text-zinc-300">
                <span>Temperature</span>
                <span className="font-mono">{Number(params.temperature ?? 0.7).toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={Number(params.temperature ?? 0.7)}
                onChange={(e) => setVal("temperature", Number(e.target.value))}
                className="mt-1.5 w-full accent-zinc-900 dark:accent-white"
              />
            </div>

            <div>
              <div className="flex justify-between text-zinc-700 dark:text-zinc-300">
                <span>Top-P</span>
                <span className="font-mono">{Number(params.top_p ?? 0.9).toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={1}
                step={0.05}
                value={Number(params.top_p ?? 0.9)}
                onChange={(e) => setVal("top_p", Number(e.target.value))}
                className="mt-1.5 w-full accent-zinc-900 dark:accent-white"
              />
            </div>

            <div>
              <div className="flex justify-between text-zinc-700 dark:text-zinc-300">
                <span>Top-K</span>
                <span className="font-mono">{Number(params.top_k ?? 40)}</span>
              </div>
              <input
                type="range"
                min={1}
                max={120}
                step={1}
                value={Number(params.top_k ?? 40)}
                onChange={(e) => setVal("top_k", Number(e.target.value))}
                className="mt-1.5 w-full accent-zinc-900 dark:accent-white"
              />
            </div>

            <div>
              <div className="flex justify-between text-zinc-700 dark:text-zinc-300">
                <span>Repeat Penalty</span>
                <span className="font-mono">{Number(params.repeat_penalty ?? 1.05).toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={1}
                max={1.5}
                step={0.01}
                value={Number(params.repeat_penalty ?? 1.05)}
                onChange={(e) => setVal("repeat_penalty", Number(e.target.value))}
                className="mt-1.5 w-full accent-zinc-900 dark:accent-white"
              />
            </div>

            <div>
              <label className="block text-zinc-700 dark:text-zinc-300">Max Tokens</label>
              <input
                type="number"
                min={64}
                max={16384}
                step={64}
                value={Number(params.max_tokens ?? 2048)}
                onChange={(e) => setVal("max_tokens", Number(e.target.value))}
                className="mt-1 w-full rounded-xl border border-zinc-200 bg-white px-2.5 py-1.5 font-mono text-zinc-900 outline-none focus:border-zinc-400 dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100"
              />
            </div>
          </>
        )}
      </div>

      {(onSaveDefaults || onRestoreFactoryDefaults) && (
        <div className="mt-3 space-y-1.5 border-t border-zinc-200 pt-3 dark:border-chatdark-border">
          <button
            type="button"
            onClick={() => void runSave("save")}
            disabled={saving !== null || isDefault}
            title={isDefault ? "These settings are already the default" : "Use these settings for new chats with this model"}
            className="flex w-full items-center justify-center gap-1.5 rounded-xl bg-zinc-900 px-3 py-2 text-xs font-semibold text-white transition hover:bg-zinc-700 disabled:cursor-default disabled:opacity-50 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
          >
            {saving === "save" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : savedFlash ? (
              <Check className="h-3.5 w-3.5" />
            ) : (
              <Save className="h-3.5 w-3.5" />
            )}
            {savedFlash ? "Saved as default" : isDefault ? "Current default" : "Set as default"}
          </button>
          {model.has_user_defaults && onRestoreFactoryDefaults && (
            <button
              type="button"
              onClick={() => void runSave("factory")}
              disabled={saving !== null}
              className="flex w-full items-center justify-center gap-1.5 rounded-xl px-3 py-1.5 text-[11px] text-zinc-500 transition hover:bg-zinc-200/70 hover:text-zinc-900 disabled:opacity-50 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-white"
            >
              {saving === "factory" && <Loader2 className="h-3 w-3 animate-spin" />}
              Restore factory defaults
            </button>
          )}
        </div>
      )}
    </aside>
  );
}
