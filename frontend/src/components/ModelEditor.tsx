import { CheckCircle2, FileCode2, Loader2, Plus, Search, Sparkles, Trash2, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { defaultTaskForModality, tasksByDomain, useCategories } from "../lib/categories";
import type {
  AdapterCatalog,
  AdapterSpec,
  CategoryCatalog,
  FieldSpec,
  InspectResult,
  ModelConfig,
  ModelTemplate,
  RegistryPolicy,
  ValidationResult,
} from "../types";

type Config = Record<string, unknown>;

interface ModelEditorProps {
  open: boolean;
  /** "edit" keeps the id fixed and saves with PUT; "create" also covers duplicates. */
  mode: "create" | "edit";
  /** Pre-filled config (edit / duplicate). Without it, create mode starts at "Start from". */
  initial?: Config | null;
  policy: RegistryPolicy | null;
  onClose: () => void;
  onSaved: (model: ModelConfig) => void;
}

const STATE_KEYS = ["drive_cached", "factory_defaults", "has_user_defaults"];

const inputCls =
  "w-full rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-sm text-zinc-900 outline-none focus:border-zinc-400 disabled:opacity-60 dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100";

function stripState(cfg: Config): Config {
  const out = { ...cfg };
  for (const k of STATE_KEYS) delete out[k];
  return out;
}

/** Drop empty strings / NaN / undefined recursively so optional fields go out as "unset". */
function clean(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value
      .map(clean)
      .filter((v) => v !== undefined && !(typeof v === "string" && v.trim() === ""));
  }
  if (value && typeof value === "object") {
    const out: Config = {};
    for (const [k, v] of Object.entries(value as Config)) {
      const c = clean(v);
      if (c === undefined || c === null) continue;
      if (typeof c === "string" && c.trim() === "") continue;
      if (typeof c === "number" && Number.isNaN(c)) continue;
      out[k] = c;
    }
    return out;
  }
  return value;
}

function getAt(obj: Config, path: string[]): unknown {
  return path.reduce<unknown>((o, k) => (o && typeof o === "object" ? (o as Config)[k] : undefined), obj);
}

function setAt(obj: Config, path: string[], value: unknown): Config {
  const [head, ...rest] = path;
  if (!rest.length) return { ...obj, [head]: value };
  const child = (obj[head] && typeof obj[head] === "object" ? obj[head] : {}) as Config;
  return { ...obj, [head]: setAt(child, rest, value) };
}

function blankConfig(spec: AdapterSpec, policy: RegistryPolicy | null): Config {
  const runtime: Config = {};
  for (const f of spec.runtime_fields) if (f.default !== undefined) runtime[f.key] = f.default;
  const allowed = policy?.allowed_gpus ?? ["L4", "T4"];
  return {
    id: "",
    name: "",
    description: "",
    adapter: spec.id,
    modality: spec.modalities[0],
    task: spec.modalities[0] === "task_pipeline" ? "automatic-speech-recognition" : defaultTaskForModality(spec.modalities[0]),
    tags: [],
    gpu: allowed.includes(spec.default_gpu) ? spec.default_gpu : allowed[0],
    fallback_gpus: [],
    source: { repo_id: "", revision: "main", ...(spec.supports_loras ? { loras: [] } : {}) },
    runtime_args: runtime,
    defaults: { ...spec.default_params },
  };
}

function FieldInput({
  spec,
  value,
  onChange,
  gpus,
  disabled,
}: {
  spec: FieldSpec;
  value: unknown;
  onChange: (v: unknown) => void;
  gpus: string[];
  disabled?: boolean;
}) {
  const [jsonDraft, setJsonDraft] = useState<string | null>(null);
  const [jsonError, setJsonError] = useState<string | null>(null);
  const label = (
    <span className="mb-1 block text-xs font-medium text-zinc-700 dark:text-zinc-300">
      {spec.label}
      {spec.required && <span className="text-rose-500"> *</span>}
    </span>
  );
  const help = spec.help && <span className="mt-1 block text-[11px] text-zinc-400 dark:text-zinc-500">{spec.help}</span>;

  if (spec.type === "bool") {
    return (
      <label className="flex items-start gap-2 text-sm text-zinc-800 dark:text-zinc-200">
        <input
          type="checkbox"
          checked={Boolean(value ?? spec.default)}
          disabled={disabled}
          onChange={(e) => onChange(e.target.checked)}
          className="mt-0.5 h-4 w-4 accent-zinc-900 dark:accent-white"
        />
        <span>
          <span className="block text-xs font-medium">{spec.label}</span>
          {help}
        </span>
      </label>
    );
  }
  if (spec.type === "select" || spec.type === "gpu") {
    const options = spec.type === "gpu" ? gpus : spec.options ?? [];
    return (
      <label className="block">
        {label}
        <select className={inputCls} value={String(value ?? "")} disabled={disabled} onChange={(e) => onChange(e.target.value || null)}>
          {!spec.required && <option value="">—</option>}
          {options.map((o) => (
            <option key={o} value={o}>
              {o}
            </option>
          ))}
        </select>
        {help}
      </label>
    );
  }
  if (spec.type === "string_list") {
    const text = Array.isArray(value) ? (value as string[]).join("\n") : "";
    return (
      <label className="block">
        {label}
        <textarea
          rows={Math.min(5, Math.max(2, text.split("\n").length))}
          className={`${inputCls} font-mono text-xs`}
          value={text}
          disabled={disabled}
          placeholder="one per line"
          onChange={(e) => onChange(e.target.value.split("\n"))}
        />
        {help}
      </label>
    );
  }
  if (spec.type === "json") {
    const shown = jsonDraft ?? (value === undefined || value === null ? "" : JSON.stringify(value, null, 2));
    return (
      <label className="block">
        {label}
        <textarea
          rows={Math.min(8, Math.max(2, shown.split("\n").length))}
          className={`${inputCls} font-mono text-xs`}
          value={shown}
          disabled={disabled}
          placeholder="{}"
          onChange={(e) => setJsonDraft(e.target.value)}
          onBlur={() => {
            if (jsonDraft === null) return;
            if (jsonDraft.trim() === "") {
              onChange(null);
              setJsonDraft(null);
              setJsonError(null);
              return;
            }
            try {
              onChange(JSON.parse(jsonDraft));
              setJsonDraft(null);
              setJsonError(null);
            } catch {
              setJsonError("Not valid JSON");
            }
          }}
        />
        {jsonError ? <span className="mt-1 block text-[11px] text-rose-500">{jsonError}</span> : help}
      </label>
    );
  }
  const numeric = spec.type === "int" || spec.type === "float";
  return (
    <label className="block">
      {label}
      <input
        className={inputCls}
        type={numeric ? "number" : "text"}
        step={spec.type === "float" ? "any" : undefined}
        value={value === undefined || value === null ? "" : String(value)}
        disabled={disabled}
        placeholder={spec.default !== undefined ? String(spec.default) : undefined}
        onChange={(e) => {
          const raw = e.target.value;
          if (!numeric) return onChange(raw);
          onChange(raw === "" ? null : spec.type === "int" ? parseInt(raw, 10) : parseFloat(raw));
        }}
      />
      {help}
    </label>
  );
}

function Section({ title, children, hint }: { title: string; children: React.ReactNode; hint?: string }) {
  return (
    <section className="rounded-xl border border-zinc-200 p-3 dark:border-zinc-800">
      <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">{title}</h4>
      {hint && <p className="-mt-1 mb-2 text-[11px] text-zinc-400 dark:text-zinc-500">{hint}</p>}
      <div className="grid gap-3 sm:grid-cols-2">{children}</div>
    </section>
  );
}

function CategoryField({
  catalog,
  value,
  adapter,
  editing,
  onPick,
}: {
  catalog: CategoryCatalog | null;
  value: string;
  adapter: string;
  editing: boolean;
  onPick: (taskId: string) => void;
}) {
  const known = catalog?.tasks.some((t) => t.id === value) ?? false;
  return (
    <label className="block sm:col-span-2">
      <span className="mb-1 block text-xs font-medium text-zinc-700 dark:text-zinc-300">Category</span>
      <select className={inputCls} value={value} onChange={(e) => onPick(e.target.value)} disabled={!catalog}>
        {value && !known && <option value={value}>{value}</option>}
        {catalog &&
          tasksByDomain(catalog).map((d) => (
            <optgroup key={d.id} label={d.label}>
              {d.tasks.map((t) => {
                const wrongType = editing && t.runners.length > 0 && !t.runners.some((r) => r.adapter === adapter);
                const disabled = t.runners.length === 0 || wrongType;
                return (
                  <option key={t.id} value={t.id} disabled={disabled && t.id !== value}>
                    {t.label}
                    {t.runners.length === 0 ? " (no runner yet)" : wrongType ? " (different model type)" : ""}
                  </option>
                );
              })}
            </optgroup>
          ))}
      </select>
      <span className="mt-1 block text-[11px] text-zinc-400 dark:text-zinc-500">
        Same categories as Hugging Face. Greyed-out ones have no runner in Lumen Bench yet; put those in Tags instead.
        {!editing && " Picking a category switches the model type to the one that runs it."}
      </span>
    </label>
  );
}

function TagsField({ value, onChange }: { value: string[]; onChange: (tags: string[]) => void }) {
  const [draft, setDraft] = useState("");
  const commit = () => {
    const tag = draft.trim().toLowerCase().replace(/\s+/g, "-");
    setDraft("");
    if (tag && !value.includes(tag) && value.length < 20) onChange([...value, tag]);
  };
  return (
    <label className="block sm:col-span-2">
      <span className="mb-1 block text-xs font-medium text-zinc-700 dark:text-zinc-300">Tags</span>
      <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-2 py-1.5 dark:border-zinc-700 dark:bg-chatdark-bg">
        {value.map((t) => (
          <span key={t} className="inline-flex items-center gap-1 rounded-full bg-zinc-100 px-2 py-0.5 text-xs text-zinc-700 dark:bg-zinc-800 dark:text-zinc-200">
            {t}
            <button type="button" aria-label={`Remove tag ${t}`} onClick={() => onChange(value.filter((x) => x !== t))} className="text-zinc-400 hover:text-rose-500">
              <X className="h-3 w-3" />
            </button>
          </span>
        ))}
        <input
          className="min-w-[8rem] flex-1 bg-transparent text-sm text-zinc-900 outline-none placeholder:text-zinc-400 dark:text-zinc-100"
          value={draft}
          placeholder={value.length ? "Add another…" : "vision, gguf, 4-bit… press Enter"}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === ",") {
              e.preventDefault();
              commit();
            } else if (e.key === "Backspace" && !draft && value.length) {
              onChange(value.slice(0, -1));
            }
          }}
        />
      </div>
      <span className="mt-1 block text-[11px] text-zinc-400 dark:text-zinc-500">
        Free-form labels to find models later, e.g. vision, uncensored, 4-bit. Lowercase; spaces become dashes.
      </span>
    </label>
  );
}

function ListEditor({
  title,
  hint,
  items,
  fields,
  gpus,
  onChange,
  addLabel,
}: {
  title: string;
  hint?: string;
  items: Config[];
  fields: FieldSpec[];
  gpus: string[];
  onChange: (items: Config[]) => void;
  addLabel: string;
}) {
  return (
    <section className="rounded-xl border border-zinc-200 p-3 dark:border-zinc-800">
      <div className="mb-2 flex items-center justify-between">
        <h4 className="text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">{title}</h4>
        <button
          type="button"
          onClick={() => onChange([...items, {}])}
          className="inline-flex items-center gap-1 rounded-full border border-zinc-300 px-2 py-0.5 text-[11px] text-zinc-700 hover:bg-zinc-100 dark:border-zinc-600 dark:text-zinc-200 dark:hover:bg-zinc-800"
        >
          <Plus className="h-3 w-3" /> {addLabel}
        </button>
      </div>
      {hint && <p className="mb-2 text-[11px] text-zinc-400 dark:text-zinc-500">{hint}</p>}
      {items.length === 0 && <p className="text-xs text-zinc-400">None.</p>}
      <div className="space-y-3">
        {items.map((item, idx) => (
          <div key={idx} className="relative rounded-lg bg-zinc-50 p-3 dark:bg-chatdark-sidebar">
            <button
              type="button"
              title="Remove"
              onClick={() => onChange(items.filter((_, i) => i !== idx))}
              className="absolute right-2 top-2 rounded p-1 text-zinc-400 hover:text-rose-500"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
            <div className="grid gap-3 pr-6 sm:grid-cols-2">
              {fields.map((f) => (
                <FieldInput
                  key={f.key}
                  spec={f}
                  value={item[f.key]}
                  gpus={gpus}
                  onChange={(v) => onChange(items.map((it, i) => (i === idx ? { ...it, [f.key]: v } : it)))}
                />
              ))}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export function ModelEditor({ open, mode, initial, policy, onClose, onSaved }: ModelEditorProps) {
  const [catalog, setCatalog] = useState<AdapterCatalog | null>(null);
  const [templates, setTemplates] = useState<ModelTemplate[]>([]);
  const [step, setStep] = useState<"start" | "form">("start");
  const [config, setConfig] = useState<Config>({});
  const [jsonMode, setJsonMode] = useState(false);
  const [jsonText, setJsonText] = useState("");
  const [validation, setValidation] = useState<ValidationResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [repoQuery, setRepoQuery] = useState("");
  const [inspect, setInspect] = useState<InspectResult | null>(null);
  const [importText, setImportText] = useState("");
  const [tplForm, setTplForm] = useState<{ id: string; name: string; description: string } | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const categories = useCategories();
  const gpus = policy?.allowed_gpus ?? ["L4", "T4"];
  const editing = mode === "edit";

  useEffect(() => {
    if (!open) return;
    setError(null);
    setValidation(null);
    setInspect(null);
    setNotice(null);
    setTplForm(null);
    setJsonMode(false);
    setImportText("");
    setRepoQuery("");
    if (initial) {
      setConfig(stripState(initial));
      setStep("form");
    } else {
      setConfig({});
      setStep("start");
    }
    api.getAdapters().then(setCatalog).catch((e) => setError(String(e)));
    api.listTemplates().then(setTemplates).catch(() => setTemplates([]));
  }, [open, initial]);

  const spec: AdapterSpec | undefined = useMemo(
    () => (catalog ? catalog.adapters[String(config.adapter ?? "")] : undefined),
    [catalog, config.adapter],
  );

  if (!open) return null;

  const update = (path: string[], value: unknown) => {
    setConfig((c) => setAt(c, path, value));
    setValidation(null);
  };

  /** Choosing a category that a different model type runs switches the type (new models only). */
  const pickCategory = (taskId: string) => {
    const runners = categories?.tasks.find((t) => t.id === taskId)?.runners ?? [];
    setValidation(null);
    if (!runners.length || !catalog) return;
    // Keep the current model type when it can run the category; otherwise use the preferred runner.
    const runner = runners.find((r) => r.adapter === config.adapter) ?? runners[0];
    const target = catalog.adapters[runner.adapter];
    if (!target) return;
    if (runner.adapter === config.adapter) {
      setConfig((c) => ({ ...c, task: taskId, modality: runner.modality }));
    } else if (!editing) {
      setConfig((c) => ({
        ...blankConfig(target, policy),
        id: c.id,
        name: c.name,
        description: c.description,
        tags: c.tags ?? [],
        task: taskId,
        modality: runner.modality,
      }));
    }
  };

  const currentConfig = (): Config | null => {
    if (!jsonMode) return clean(config) as Config;
    try {
      return JSON.parse(jsonText) as Config;
    } catch {
      setError("The JSON has a syntax error.");
      return null;
    }
  };

  const run = async (key: string, fn: () => Promise<void>) => {
    setBusy(key);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const startFrom = (cfg: Config) => {
    setConfig(stripState(cfg));
    setStep("form");
    setValidation(null);
  };

  const toggleJson = () => {
    if (!jsonMode) {
      setJsonText(JSON.stringify(clean(config), null, 2));
      setJsonMode(true);
      return;
    }
    try {
      setConfig(JSON.parse(jsonText));
      setJsonMode(false);
      setError(null);
    } catch {
      setError("Fix the JSON before switching back to the form.");
    }
  };

  const validate = () =>
    run("validate", async () => {
      const cfg = currentConfig();
      if (!cfg) return;
      setValidation(await api.validateModel(cfg, editing ? String(cfg.id) : null));
    });

  const save = () =>
    run("save", async () => {
      const cfg = currentConfig();
      if (!cfg) return;
      const saved = editing ? await api.replaceModel(String(cfg.id), cfg) : await api.createModel(cfg);
      onSaved(saved);
      onClose();
    });

  const saveTemplate = () =>
    run("template", async () => {
      const cfg = currentConfig();
      if (!cfg || !tplForm) return;
      await api.saveTemplate({ ...tplForm, model: cfg });
      setTemplates(await api.listTemplates());
      setTplForm(null);
      setNotice(`Saved template "${tplForm.name}". It appears under Start from → Templates.`);
    });

  const builtinTemplates = templates.filter((t) => t.builtin);
  const myTemplates = templates.filter((t) => !t.builtin);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-sm">
      <div className="flex max-h-[92vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-zinc-200 bg-white shadow-2xl dark:border-zinc-700 dark:bg-chatdark-elevated">
        <div className="flex items-center justify-between border-b border-zinc-200 px-5 py-3 dark:border-zinc-800">
          <div>
            <h3 className="text-base font-semibold text-zinc-900 dark:text-zinc-100">
              {editing ? `Edit ${String(config.name || config.id || "model")}` : step === "start" ? "Add a model" : "Model settings"}
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Nothing here boots a GPU or spends compute units.
            </p>
          </div>
          <button type="button" onClick={onClose} className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
          {error && (
            <div className="whitespace-pre-wrap rounded-lg border border-rose-300 bg-rose-50 px-3 py-2 text-xs text-rose-700 dark:border-rose-500/40 dark:bg-rose-500/10 dark:text-rose-200">
              {error}
            </div>
          )}
          {notice && (
            <div className="rounded-lg border border-emerald-300 bg-emerald-50 px-3 py-2 text-xs text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-500/10 dark:text-emerald-200">
              {notice}
            </div>
          )}

          {step === "start" && (
            <>
              <Section title="From Hugging Face" hint="Paste a repo id; Lumen Bench reads its file list and suggests settings.">
                <div className="sm:col-span-2">
                  <form
                    className="flex gap-2"
                    onSubmit={(e) => {
                      e.preventDefault();
                      if (repoQuery.trim()) void run("inspect", async () => setInspect(await api.inspectRepo(repoQuery.trim())));
                    }}
                  >
                    <input className={inputCls} placeholder="org/model-name" value={repoQuery} onChange={(e) => setRepoQuery(e.target.value)} />
                    <button
                      type="submit"
                      disabled={!repoQuery.trim() || busy !== null}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-900 px-3 text-xs font-semibold text-white disabled:opacity-50 dark:bg-white dark:text-zinc-900"
                    >
                      {busy === "inspect" ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
                      Inspect
                    </button>
                  </form>
                  {inspect && (
                    <div className="mt-3 rounded-lg bg-zinc-50 p-3 text-xs text-zinc-700 dark:bg-chatdark-sidebar dark:text-zinc-300">
                      {inspect.hf_task && (
                        <div className="mb-1.5 flex flex-wrap items-center gap-1.5">
                          <span className="rounded-full bg-zinc-200 px-2 py-0.5 text-[11px] font-medium text-zinc-700 dark:bg-zinc-700 dark:text-zinc-100">
                            {inspect.hf_task_label}
                          </span>
                          {inspect.hf_domain_label && <span className="text-[11px] text-zinc-500">{inspect.hf_domain_label}</span>}
                          <span
                            className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                              inspect.runnable
                                ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-200"
                                : "bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-200"
                            }`}
                          >
                            {inspect.runnable ? "Lumen Bench can run this category" : "No runner for this category yet"}
                          </span>
                        </div>
                      )}
                      <div className="font-medium">
                        {inspect.repo_id}:{" "}
                        {inspect.kind === "model"
                          ? `${String(inspect.suggestion?.adapter)} • ${String(inspect.suggestion?.modality)} • ~${String(inspect.suggestion?.estimated_disk_gb)} GB`
                          : inspect.kind}
                      </div>
                      {inspect.notes.map((n) => (
                        <p key={n} className="mt-1 text-zinc-500 dark:text-zinc-400">
                          {n}
                        </p>
                      ))}
                      {inspect.lora_files && <p className="mt-1 font-mono">{inspect.lora_files.join(", ")}</p>}
                      {inspect.suggestion && (
                        <button
                          type="button"
                          onClick={() => startFrom(inspect.suggestion as Config)}
                          className="mt-2 rounded-full bg-zinc-900 px-3 py-1 text-[11px] font-semibold text-white dark:bg-white dark:text-zinc-900"
                        >
                          Use these settings
                        </button>
                      )}
                    </div>
                  )}
                </div>
              </Section>

              <section className="rounded-xl border border-zinc-200 p-3 dark:border-zinc-800">
                <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">Templates</h4>
                <div className="grid gap-2 sm:grid-cols-2">
                  {[...builtinTemplates, ...myTemplates].map((t) => (
                    <div
                      key={t.id}
                      className="flex flex-col rounded-lg border border-zinc-200 p-3 dark:border-zinc-700"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <span className="text-sm font-medium text-zinc-900 dark:text-zinc-100">{t.name}</span>
                        <span className="shrink-0 rounded bg-zinc-100 px-1.5 py-0.5 text-[10px] text-zinc-500 dark:bg-zinc-800 dark:text-zinc-400">
                          {t.builtin ? "built-in" : "mine"}
                        </span>
                      </div>
                      <p className="mt-1 flex-1 text-[11px] text-zinc-500 dark:text-zinc-400">{t.description}</p>
                      <div className="mt-2 flex gap-2">
                        <button
                          type="button"
                          onClick={() => startFrom(t.model)}
                          className="rounded-full bg-zinc-900 px-3 py-1 text-[11px] font-semibold text-white dark:bg-white dark:text-zinc-900"
                        >
                          Use
                        </button>
                        {!t.builtin && (
                          <button
                            type="button"
                            onClick={() =>
                              void run(`deltpl:${t.id}`, async () => {
                                await api.deleteTemplate(t.id);
                                setTemplates(await api.listTemplates());
                              })
                            }
                            className="inline-flex items-center gap-1 rounded-full px-2 py-1 text-[11px] text-zinc-500 hover:text-rose-500"
                          >
                            <Trash2 className="h-3 w-3" /> Delete
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </section>

              <Section title="Start blank" hint="Pick the model type; you fill in the repo and settings.">
                {catalog &&
                  Object.values(catalog.adapters).map((a) => (
                    <button
                      key={a.id}
                      type="button"
                      onClick={() => startFrom(blankConfig(a, policy))}
                      className="rounded-lg border border-zinc-200 p-3 text-left hover:border-zinc-400 dark:border-zinc-700"
                    >
                      <span className="block text-sm font-medium text-zinc-900 dark:text-zinc-100">{a.label}</span>
                      <span className="mt-1 block text-[11px] text-zinc-500 dark:text-zinc-400">{a.description}</span>
                    </button>
                  ))}
              </Section>

              <Section title="Import YAML" hint="Paste an exported model or a shared template file.">
                <div className="sm:col-span-2">
                  <textarea
                    rows={4}
                    className={`${inputCls} font-mono text-xs`}
                    placeholder="id: my-model&#10;name: ..."
                    value={importText}
                    onChange={(e) => setImportText(e.target.value)}
                  />
                  <button
                    type="button"
                    disabled={!importText.trim() || busy !== null}
                    onClick={() =>
                      void run("import", async () => {
                        const created = await api.importModel(importText);
                        onSaved(created);
                        onClose();
                      })
                    }
                    className="mt-2 inline-flex items-center gap-1.5 rounded-full bg-zinc-900 px-3 py-1 text-[11px] font-semibold text-white disabled:opacity-50 dark:bg-white dark:text-zinc-900"
                  >
                    {busy === "import" && <Loader2 className="h-3 w-3 animate-spin" />}
                    Import
                  </button>
                </div>
              </Section>
            </>
          )}

          {step === "form" && catalog && (
            <>
              {jsonMode ? (
                <textarea
                  rows={24}
                  className={`${inputCls} font-mono text-xs`}
                  value={jsonText}
                  onChange={(e) => {
                    setJsonText(e.target.value);
                    setValidation(null);
                  }}
                />
              ) : (
                <>
                  <Section title="Basics">
                    {catalog.common_fields.map((f) =>
                      f.type === "task" ? (
                        <CategoryField
                          key={f.key}
                          catalog={categories}
                          value={String(config.task ?? defaultTaskForModality(config.modality as ModelConfig["modality"]))}
                          adapter={String(config.adapter ?? "")}
                          editing={editing}
                          onPick={pickCategory}
                        />
                      ) : f.type === "tags" ? (
                        <TagsField
                          key={f.key}
                          value={Array.isArray(config.tags) ? (config.tags as string[]) : []}
                          onChange={(tags) => update(["tags"], tags)}
                        />
                      ) : (
                        <FieldInput
                          key={f.key}
                          spec={f}
                          value={config[f.key]}
                          gpus={gpus}
                          disabled={editing && f.key === "id"}
                          onChange={(v) => update([f.key], v)}
                        />
                      ),
                    )}
                    <label className="block">
                      <span className="mb-1 block text-xs font-medium text-zinc-700 dark:text-zinc-300">Model type</span>
                      <select
                        className={inputCls}
                        value={String(config.adapter ?? "")}
                        disabled={editing}
                        onChange={(e) => {
                          const next = catalog.adapters[e.target.value];
                          if (next) setConfig((c) => ({ ...blankConfig(next, policy), id: c.id, name: c.name, description: c.description, tags: c.tags ?? [] }));
                        }}
                      >
                        {Object.values(catalog.adapters).map((a) => (
                          <option key={a.id} value={a.id}>
                            {a.label}
                          </option>
                        ))}
                      </select>
                    </label>
                    {spec && spec.modalities.length > 1 && (
                      <label className="block">
                        <span className="mb-1 block text-xs font-medium text-zinc-700 dark:text-zinc-300">Mode</span>
                        <select
                          className={inputCls}
                          value={String(config.modality ?? "")}
                          onChange={(e) => {
                            const modality = e.target.value as ModelConfig["modality"];
                            setConfig((c) => ({ ...c, modality, task: defaultTaskForModality(modality) }));
                            setValidation(null);
                          }}
                        >
                          {spec.modalities.map((m) => (
                            <option key={m} value={m}>
                              {m === "multimodal_chat" ? "Chat with images" : m === "text_chat" ? "Text chat" : m}
                            </option>
                          ))}
                        </select>
                      </label>
                    )}
                  </Section>

                  {spec && (
                    <>
                      <Section title="Source">
                        {spec.source_fields.map((f) => (
                          <FieldInput key={f.key} spec={f} value={getAt(config, ["source", f.key])} gpus={gpus} onChange={(v) => update(["source", f.key], v)} />
                        ))}
                      </Section>
                      {spec.supports_components && (
                        <ListEditor
                          title="Components"
                          hint="Extra repos staged next to the base, e.g. GGUF experts (id gguf) or a replacement transformer."
                          items={(getAt(config, ["source", "components"]) as Config[]) ?? []}
                          fields={catalog.component_fields}
                          gpus={gpus}
                          addLabel="Add component"
                          onChange={(items) => update(["source", "components"], items)}
                        />
                      )}
                      {spec.supports_loras && (
                        <ListEditor
                          title="LoRAs"
                          hint="Strength slider: set its param to lora_scale. On/off toggle (e.g. a Lightning LoRA): set a toggle param and its presets."
                          items={(getAt(config, ["source", "loras"]) as Config[]) ?? []}
                          fields={catalog.lora_fields}
                          gpus={gpus}
                          addLabel="Add LoRA"
                          onChange={(items) => update(["source", "loras"], items)}
                        />
                      )}
                      <Section title="Runtime">
                        {spec.runtime_fields.map((f) => (
                          <FieldInput
                            key={f.key}
                            spec={f}
                            value={getAt(config, ["runtime_args", f.key])}
                            gpus={gpus}
                            onChange={(v) => update(["runtime_args", f.key], v)}
                          />
                        ))}
                      </Section>
                      <Section title="Default parameters" hint="What a new chat starts with. Capabilities and GPU-specific overrides: use Edit as JSON.">
                        <div className="sm:col-span-2">
                          <FieldInput
                            spec={{ key: "defaults", label: "Defaults (JSON)", type: "json" }}
                            value={config.defaults}
                            gpus={gpus}
                            onChange={(v) => update(["defaults"], v ?? {})}
                          />
                        </div>
                      </Section>
                    </>
                  )}
                </>
              )}

              {validation && (
                <div
                  className={`rounded-lg border px-3 py-2 text-xs ${
                    validation.ok
                      ? "border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-500/40 dark:bg-emerald-500/10 dark:text-emerald-200"
                      : "border-rose-300 bg-rose-50 text-rose-800 dark:border-rose-500/40 dark:bg-rose-500/10 dark:text-rose-200"
                  }`}
                >
                  <div className="flex items-center gap-1.5 font-semibold">
                    {validation.ok && <CheckCircle2 className="h-3.5 w-3.5" />}
                    {validation.ok ? "Looks good" : "Needs fixing"}
                    {validation.download_gb ? ` • ~${validation.download_gb} GB download` : ""}
                  </div>
                  {validation.errors.map((e) => (
                    <p key={e} className="mt-1">✕ {e}</p>
                  ))}
                  {validation.warnings.map((w) => (
                    <p key={w} className="mt-1 text-amber-700 dark:text-amber-300">! {w}</p>
                  ))}
                  {validation.files.map((f) => (
                    <p key={`${f.what}-${f.repo_id}`} className="mt-1 font-mono text-[11px] opacity-80">
                      {f.what}: {f.repo_id} — {f.files} files, {f.gb} GB
                    </p>
                  ))}
                </div>
              )}

              {tplForm && (
                <div className="grid gap-2 rounded-lg border border-zinc-200 p-3 sm:grid-cols-3 dark:border-zinc-700">
                  <input className={inputCls} placeholder="template-id" value={tplForm.id} onChange={(e) => setTplForm({ ...tplForm, id: e.target.value })} />
                  <input className={inputCls} placeholder="Name" value={tplForm.name} onChange={(e) => setTplForm({ ...tplForm, name: e.target.value })} />
                  <input
                    className={inputCls}
                    placeholder="Description"
                    value={tplForm.description}
                    onChange={(e) => setTplForm({ ...tplForm, description: e.target.value })}
                  />
                  <div className="flex gap-2 sm:col-span-3">
                    <button
                      type="button"
                      disabled={!tplForm.id || !tplForm.name || busy !== null}
                      onClick={() => void saveTemplate()}
                      className="rounded-full bg-zinc-900 px-3 py-1 text-[11px] font-semibold text-white disabled:opacity-50 dark:bg-white dark:text-zinc-900"
                    >
                      {busy === "template" ? "Saving..." : "Save template"}
                    </button>
                    <button type="button" onClick={() => setTplForm(null)} className="text-[11px] text-zinc-500">
                      Cancel
                    </button>
                  </div>
                </div>
              )}
            </>
          )}
        </div>

        {step === "form" && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-200 px-5 py-3 dark:border-zinc-800">
            <div className="flex flex-wrap gap-2">
              {!editing && !initial && (
                <button type="button" onClick={() => setStep("start")} className="rounded-full px-3 py-1.5 text-xs text-zinc-600 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800">
                  ← Start from
                </button>
              )}
              <button
                type="button"
                onClick={toggleJson}
                className="inline-flex items-center gap-1 rounded-full border border-zinc-300 px-3 py-1.5 text-xs text-zinc-700 hover:bg-zinc-100 dark:border-zinc-600 dark:text-zinc-200 dark:hover:bg-zinc-800"
              >
                <FileCode2 className="h-3.5 w-3.5" />
                {jsonMode ? "Back to form" : "Edit as JSON"}
              </button>
              <button
                type="button"
                onClick={() =>
                  setTplForm({
                    id: String(config.id || "my-template").toLowerCase().replace(/[^a-z0-9-]+/g, "-"),
                    name: String(config.name || ""),
                    description: String(config.description || ""),
                  })
                }
                className="inline-flex items-center gap-1 rounded-full border border-zinc-300 px-3 py-1.5 text-xs text-zinc-700 hover:bg-zinc-100 dark:border-zinc-600 dark:text-zinc-200 dark:hover:bg-zinc-800"
              >
                <Sparkles className="h-3.5 w-3.5" /> Save as template
              </button>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => void validate()}
                disabled={busy !== null}
                className="inline-flex items-center gap-1.5 rounded-full border border-zinc-300 px-3 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-600 dark:text-zinc-100 dark:hover:bg-zinc-800"
              >
                {busy === "validate" && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                Validate
              </button>
              <button
                type="button"
                onClick={() => void save()}
                disabled={busy !== null}
                className="inline-flex items-center gap-1.5 rounded-full bg-zinc-900 px-4 py-1.5 text-xs font-semibold text-white hover:bg-zinc-700 disabled:opacity-50 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
              >
                {busy === "save" && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {editing ? "Save changes" : "Add model"}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
