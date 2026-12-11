import { Plus, ShieldAlert, X } from "lucide-react";
import { useState } from "react";
import type { RegistryPolicy } from "../types";

interface AddModelModalProps {
  open: boolean;
  policy: RegistryPolicy | null;
  onClose: () => void;
  onSubmit: (payload: Record<string, unknown>) => Promise<void>;
}

export function AddModelModal({ open, policy, onClose, onSubmit }: AddModelModalProps) {
  const [id, setId] = useState("");
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [adapter, setAdapter] = useState<"qwen_image_edit" | "llama_server">("llama_server");
  const [gpu, setGpu] = useState(policy?.allowed_gpus[0] ?? "L4");
  const [quantization, setQuantization] = useState("Q4_K_M");
  const [repoId, setRepoId] = useState("");
  const [loraRepoId, setLoraRepoId] = useState("");
  const [entryGlob, setEntryGlob] = useState("*.gguf");
  const [mmprojGlob, setMmprojGlob] = useState("");
  const [ctxSize, setCtxSize] = useState(32768);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  if (!open) return null;

  const allowedGpus = policy?.allowed_gpus ?? ["L4", "G4", "T4"];
  const blockedGpus = policy?.blocked_gpus ?? ["A100", "H100"];

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSaving(true);
    try {
      const modality = adapter === "qwen_image_edit" ? "image_edit" : "multimodal_chat";
      const source: Record<string, unknown> = {
        repo_id: repoId.trim(),
        revision: "main",
      };
      if (adapter === "qwen_image_edit" && loraRepoId.trim()) {
        source.loras = [{ id: "custom-lora", repo_id: loraRepoId.trim(), scale: 1.0 }];
      }
      if (adapter === "llama_server") {
        source.entry_model_glob = entryGlob.trim() || "*.gguf";
        if (mmprojGlob.trim()) {
          source.mmproj_glob = mmprojGlob.trim();
        }
      }

      const runtimeArgs =
        adapter === "llama_server"
          ? {
              n_gpu_layers: 99,
              load_mode: "mmap",
              lazy_mode: "on",
              ctx_size: Number(ctxSize),
              flash_attn: "on",
              threads: 8,
            }
          : {
              torch_dtype: "bfloat16",
              device_map: "cuda",
              enable_vae_tiling: true,
              enable_cpu_offload: gpu === "T4",
            };

      await onSubmit({
        id: id.trim(),
        name: name.trim(),
        description: description.trim(),
        adapter,
        modality,
        gpu,
        quantization: quantization.trim() || null,
        source,
        runtime_args: runtimeArgs,
      });
      setId("");
      setName("");
      setRepoId("");
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const inputCls =
    "mt-1 w-full rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs text-zinc-900 outline-none focus:border-zinc-400 dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100 dark:focus:border-zinc-500";

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm">
      <div className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-2xl border border-zinc-200 bg-white p-6 shadow-2xl dark:border-zinc-700/80 dark:bg-chatdark-elevated">
        <div className="flex items-center justify-between border-b border-zinc-200 pb-3 dark:border-zinc-700">
          <h3 className="text-base font-semibold text-zinc-900 dark:text-white">
            Add Model to Registry
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="text-zinc-400 hover:text-zinc-800 dark:hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-4 space-y-3.5 text-sm">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-zinc-500 dark:text-zinc-400">Model Slug ID</label>
              <input
                required
                pattern="[a-z0-9-]+"
                placeholder="my-model-slug"
                value={id}
                onChange={(e) => setId(e.target.value.toLowerCase())}
                className={`${inputCls} font-mono`}
              />
            </div>
            <div>
              <label className="block text-xs text-zinc-500 dark:text-zinc-400">Display Name</label>
              <input
                required
                placeholder="My Custom Model"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className={inputCls}
              />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div>
              <label className="block text-xs text-zinc-500 dark:text-zinc-400">Adapter</label>
              <select
                value={adapter}
                onChange={(e) =>
                  setAdapter(e.target.value as "qwen_image_edit" | "llama_server")
                }
                className={inputCls}
              >
                <option value="llama_server">llama_server (GGUF LLM)</option>
                <option value="qwen_image_edit">qwen_image_edit (Diffusers)</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-zinc-500 dark:text-zinc-400">Allowed GPU</label>
              <select
                value={gpu}
                onChange={(e) => setGpu(e.target.value)}
                className={`${inputCls} font-mono`}
              >
                {allowedGpus.map((g) => (
                  <option key={g} value={g}>
                    {g}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs text-zinc-500 dark:text-zinc-400">Quantization</label>
              <input
                value={quantization}
                onChange={(e) => setQuantization(e.target.value)}
                placeholder="nf4 / UD-IQ4_XS"
                className={inputCls}
              />
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-800 dark:text-amber-200">
            <ShieldAlert className="h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
            <span>
              Policy guardrail active: <span className="font-mono">{blockedGpus.join(", ")}</span> are hard-blocked to conserve compute units.
            </span>
          </div>

          <div>
            <label className="block text-xs text-zinc-500 dark:text-zinc-400">Hugging Face Repo ID</label>
            <input
              required
              placeholder="owner/repo-name"
              value={repoId}
              onChange={(e) => setRepoId(e.target.value)}
              className={`${inputCls} font-mono`}
            />
          </div>

          {adapter === "qwen_image_edit" ? (
            <div>
              <label className="block text-xs text-zinc-500 dark:text-zinc-400">
                Optional LoRA Repo ID
              </label>
              <input
                placeholder="owner/lora-repo"
                value={loraRepoId}
                onChange={(e) => setLoraRepoId(e.target.value)}
                className={`${inputCls} font-mono`}
              />
            </div>
          ) : (
            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="block text-xs text-zinc-500 dark:text-zinc-400">Entry GGUF Glob</label>
                <input
                  value={entryGlob}
                  onChange={(e) => setEntryGlob(e.target.value)}
                  className={`${inputCls} font-mono`}
                />
              </div>
              <div>
                <label className="block text-xs text-zinc-500 dark:text-zinc-400">mmproj Glob</label>
                <input
                  placeholder="*mmproj*.gguf"
                  value={mmprojGlob}
                  onChange={(e) => setMmprojGlob(e.target.value)}
                  className={`${inputCls} font-mono`}
                />
              </div>
              <div>
                <label className="block text-xs text-zinc-500 dark:text-zinc-400">Context Size</label>
                <input
                  type="number"
                  value={ctxSize}
                  onChange={(e) => setCtxSize(Number(e.target.value))}
                  className={`${inputCls} font-mono`}
                />
              </div>
            </div>
          )}

          <div>
            <label className="block text-xs text-zinc-500 dark:text-zinc-400">Description</label>
            <input
              placeholder="Short notes shown in model selector"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              className={inputCls}
            />
          </div>

          {error && (
            <div className="rounded-xl bg-rose-500/15 px-3 py-2 text-xs text-rose-700 dark:text-rose-300">
              {error}
            </div>
          )}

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
              <Plus className="h-3.5 w-3.5" />
              {saving ? "Saving..." : "Save Model"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
