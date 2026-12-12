import {
  Check,
  ChevronDown,
  Copy,
  Download,
  Pencil,
  Trash2,
  Loader2,
  Moon,
  PanelLeftOpen,
  Play,
  Plus,
  SlidersHorizontal,
  Square,
  SquarePen,
  Sun,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useLatchedAction } from "../hooks/useAsyncAction";
import { domainOfTask, prettyTask, taskIdOf, useCategories } from "../lib/categories";
import { onTourAction } from "../lib/tourBus";
import type { ThemeMode } from "../hooks/useTheme";
import type {
  ModelConfig,
  RuntimeSessionStatus,
  RuntimeState,
  VMMode,
} from "../types";

interface RuntimeBarProps {
  session: RuntimeSessionStatus;
  activeVmCount: number;
  vmMode: VMMode;
  models: ModelConfig[];
  selectedModelId: string;
  sidebarOpen: boolean;
  showParams: boolean;
  theme: ThemeMode;
  onToggleSidebar: () => void;
  onCreateConversation: () => void;
  onSelectModel: (modelId: string) => Promise<unknown> | void;
  onStartGpu: () => Promise<unknown> | void;
  onStopGpu: () => Promise<unknown> | void;
  onStopAllGpus: () => Promise<unknown> | void;
  onOpenAddModel: () => void;
  onEditModel?: (model: ModelConfig) => void;
  onDuplicateModel?: (model: ModelConfig) => void;
  onExportModel?: (model: ModelConfig) => Promise<unknown> | void;
  onDeleteModel?: (model: ModelConfig) => Promise<unknown> | void;
  onToggleParams: () => void;
  onToggleTheme: () => void;
}

const STATE_LABELS: Record<RuntimeState, { label: string; dot: string }> = {
  STOPPED: { label: "Idle • 0 CU/hr", dot: "bg-zinc-400" },
  PROVISIONING: { label: "Provisioning", dot: "bg-amber-500 animate-pulse" },
  AWAITING_DRIVE_AUTH: { label: "Drive Auth", dot: "bg-sky-500 animate-pulse" },
  BOOTSTRAPPING: { label: "Connecting", dot: "bg-amber-500 animate-pulse" },
  IDLE_NO_MODEL: { label: "VM Ready", dot: "bg-emerald-500" },
  STAGING_MODEL: { label: "Staging", dot: "bg-blue-500 animate-pulse" },
  LOADING_MODEL: { label: "Loading", dot: "bg-blue-500 animate-pulse" },
  READY: { label: "Ready", dot: "bg-emerald-500" },
  GENERATING: { label: "Generating", dot: "bg-violet-500 animate-pulse" },
  UNLOADING: { label: "Switching", dot: "bg-amber-500 animate-pulse" },
  STOPPING: { label: "Stopping", dot: "bg-rose-500 animate-pulse" },
  ERROR: { label: "Error", dot: "bg-rose-500" },
};

function formatCountdown(seconds: number | null): string | null {
  if (seconds === null) return null;
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function RuntimeBar({
  session,
  activeVmCount,
  vmMode,
  models,
  selectedModelId,
  sidebarOpen,
  showParams,
  theme,
  onToggleSidebar,
  onCreateConversation,
  onSelectModel,
  onStartGpu,
  onStopGpu,
  onStopAllGpus,
  onOpenAddModel,
  onEditModel,
  onDuplicateModel,
  onExportModel,
  onDeleteModel,
  onToggleParams,
  onToggleTheme,
}: RuntimeBarProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const categories = useCategories();
  const [modelQuery, setModelQuery] = useState("");
  const [modelDomain, setModelDomain] = useState<string | null>(null);
  // Spinner persists until the runtime actually reacts (state/model/VM count change via SSE).
  const { active: pendingAction, trigger } = useLatchedAction(
    `${session.state}|${session.active_model_id ?? ""}|${activeVmCount}|${selectedModelId}`,
  );
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      // Clicks on the product tour's own layer must not close a menu the tour opened.
      if ((e.target as Element | null)?.closest?.("[data-tour-ui]")) return;
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  // The product tour opens the model menu to point at "Add a model".
  useEffect(
    () =>
      onTourAction((action) => {
        if (action === "open-model-menu") setMenuOpen(true);
        if (action === "close-model-menu") setMenuOpen(false);
      }),
    [],
  );

  const currentModel = models.find((m) => m.id === selectedModelId);

  // Domain chips only for domains that have a model; the filter and search narrow the menu list.
  const domainLabel = (id: string) => categories?.domains.find((d) => d.id === id)?.label ?? id;
  const domainIds = Array.from(
    new Set(models.map((m) => domainOfTask(taskIdOf(m), categories)).filter((d): d is string => Boolean(d))),
  );
  const domainChips = domainIds.map((id) => ({ id, label: domainLabel(id) }));
  const q = modelQuery.trim().toLowerCase();
  const visibleModels = models.filter((m) => {
    if (modelDomain && domainOfTask(taskIdOf(m), categories) !== modelDomain) return false;
    if (!q) return true;
    const hay = [m.name, m.description, m.source.repo_id, prettyTask(taskIdOf(m), categories), ...(m.tags ?? [])]
      .join(" ")
      .toLowerCase();
    return q.split(/\s+/).every((word) => hay.includes(word));
  });
  const stateInfo = STATE_LABELS[session.state] ?? STATE_LABELS.STOPPED;
  const canBoot =
    session.state === "STOPPED" ||
    (session.state === "ERROR" && session.session_name === null);
  const isBusy =
    session.state === "PROVISIONING" ||
    session.state === "BOOTSTRAPPING" ||
    session.state === "STAGING_MODEL" ||
    session.state === "LOADING_MODEL" ||
    session.state === "UNLOADING" ||
    session.state === "STOPPING";

  const countdown = formatCountdown(session.idle_seconds_remaining);
  const vramText =
    session.vram_used_mb !== null && session.vram_total_mb !== null
      ? `${(session.vram_used_mb / 1024).toFixed(1)}/${(session.vram_total_mb / 1024).toFixed(0)}G`
      : null;

  return (
    // relative z-30: backdrop-blur makes the header its own stacking context, so without an
    // explicit z-index the model menu would render under the (positioned) chat thread.
    <header className="relative z-30 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-zinc-200/70 bg-white/85 px-4 backdrop-blur dark:border-chatdark-border/80 dark:bg-chatdark-bg/90">
      {/* Left: Sidebar trigger (when collapsed) + ChatGPT/Gemini style Model Selector Popover */}
      <div className="flex items-center gap-1.5">
        {!sidebarOpen && (
          <>
            <button
              type="button"
              onClick={onToggleSidebar}
              title="Open sidebar"
              className="rounded-lg p-2 text-zinc-600 transition hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={onCreateConversation}
              title="New chat"
              className="rounded-lg p-2 text-zinc-600 transition hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
            >
              <SquarePen className="h-4 w-4" />
            </button>
          </>
        )}

        <div className="relative" ref={menuRef}>
          <button
            type="button"
            data-tour="model-menu"
            onClick={() => setMenuOpen((v) => !v)}
            className="inline-flex items-center gap-2 rounded-xl px-3 py-1.5 text-left transition hover:bg-zinc-100 dark:hover:bg-chatdark-elevated"
          >
            <span className="text-[15px] font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
              {currentModel?.name ?? "Select Model"}
            </span>
            {currentModel && (
              <span className="rounded-md bg-zinc-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-zinc-600 dark:bg-chatdark-elevated dark:text-zinc-300">
                {currentModel.gpu}
              </span>
            )}
            {pendingAction === "switch" ? (
              <Loader2 className="h-4 w-4 animate-spin text-zinc-400" />
            ) : (
              <ChevronDown className="h-4 w-4 text-zinc-400" />
            )}
          </button>

          {menuOpen && (
            <div className="absolute left-0 top-full z-40 mt-1.5 w-80 rounded-2xl border border-zinc-200 bg-white p-1.5 shadow-xl dark:border-zinc-700/80 dark:bg-[#2a2a2a]">
              <div className="px-2.5 py-1.5 text-[11px] font-medium text-zinc-400 dark:text-zinc-400">
                {vmMode === "shared_vm"
                  ? "Shared single Colab VM • fast NVMe hot-swap between models"
                  : "Each chat runs its own dedicated Colab VM"}
              </div>
              {models.length >= 4 && (
                <div className="px-1.5 pb-1.5">
                  <input
                    value={modelQuery}
                    onChange={(e) => setModelQuery(e.target.value)}
                    placeholder="Search by name, category or tag"
                    aria-label="Search models"
                    className="w-full rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-xs text-zinc-900 outline-none placeholder:text-zinc-400 focus:border-zinc-400 dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-100"
                  />
                </div>
              )}
              {domainChips.length > 1 && (
                <div className="flex flex-wrap gap-1 px-1.5 pb-1.5">
                  {[{ id: null as string | null, label: "All" }, ...domainChips].map((d) => (
                    <button
                      key={d.id ?? "all"}
                      type="button"
                      aria-pressed={modelDomain === d.id}
                      onClick={() => setModelDomain(d.id)}
                      className={`rounded-full px-2 py-0.5 text-[11px] transition ${
                        modelDomain === d.id
                          ? "bg-zinc-900 text-white dark:bg-white dark:text-zinc-900"
                          : "bg-zinc-100 text-zinc-600 hover:bg-zinc-200 dark:bg-white/10 dark:text-zinc-300 dark:hover:bg-white/15"
                      }`}
                    >
                      {d.label}
                    </button>
                  ))}
                </div>
              )}
              <div className="max-h-72 space-y-0.5 overflow-y-auto">
                {models.length > 0 && visibleModels.length === 0 && (
                  <p className="px-2.5 py-3 text-xs text-zinc-500 dark:text-zinc-400">No models match.</p>
                )}
                {visibleModels.map((m) => {
                  const selected = m.id === selectedModelId;
                  const loaded = session.active_model_id === m.id;
                  return (
                    <div key={m.id} className="group relative">
                    <button
                      type="button"
                      onClick={() => {
                        setMenuOpen(false);
                        if (m.id !== selectedModelId) trigger("switch", () => onSelectModel(m.id));
                      }}
                      className={`flex w-full items-start justify-between gap-2 rounded-xl px-2.5 py-2 text-left transition ${
                        selected
                          ? "bg-zinc-100 dark:bg-white/10"
                          : "hover:bg-zinc-50 dark:hover:bg-white/5"
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span className="truncate text-sm font-medium text-zinc-900 dark:text-zinc-100">
                            {m.name}
                          </span>
                          {loaded && (
                            <span className="h-2 w-2 shrink-0 rounded-full bg-emerald-500" title="Loaded in VRAM" />
                          )}
                        </div>
                        <div className="mt-0.5 line-clamp-1 text-xs text-zinc-500 dark:text-zinc-400">
                          {m.description || m.source.repo_id}
                        </div>
                        <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[10px] text-zinc-500 dark:text-zinc-400 [&>span]:whitespace-nowrap">
                          <span className="rounded bg-zinc-200/70 px-1.5 py-0.5 font-mono dark:bg-zinc-800">
                            {m.gpu}
                          </span>
                          <span className="rounded bg-zinc-200/70 px-1.5 py-0.5 dark:bg-zinc-800">
                            {prettyTask(taskIdOf(m), categories)}
                          </span>
                          {m.quantization && (
                            <span className="rounded bg-zinc-200/70 px-1.5 py-0.5 dark:bg-zinc-800">
                              {m.quantization}
                            </span>
                          )}
                          {(m.tags ?? []).slice(0, 3).map((t) => (
                            <span key={t} className="rounded-full border border-zinc-300 px-1.5 py-0.5 dark:border-zinc-600">
                              {t}
                            </span>
                          ))}
                        </div>
                      </div>
                      {selected && <Check className="mt-0.5 h-4 w-4 shrink-0 text-zinc-900 dark:text-white" />}
                    </button>
                    <div className="absolute right-1.5 top-1.5 hidden items-center gap-0.5 rounded-lg bg-white/95 p-0.5 shadow-sm group-hover:flex dark:bg-[#2a2a2a]/95">
                      {(
                        [
                          ["Edit", Pencil, onEditModel],
                          ["Duplicate", Copy, onDuplicateModel],
                          ["Export YAML", Download, onExportModel],
                          ["Delete", Trash2, onDeleteModel],
                        ] as const
                      ).map(([title, Icon, handler]) =>
                        handler ? (
                          <button
                            key={title}
                            type="button"
                            title={title}
                            aria-label={`${title} ${m.name}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              setMenuOpen(false);
                              void handler(m);
                            }}
                            className={`rounded-md p-1 text-zinc-500 hover:bg-zinc-100 dark:text-zinc-400 dark:hover:bg-white/10 ${
                              title === "Delete" ? "hover:text-rose-600" : "hover:text-zinc-900 dark:hover:text-white"
                            }`}
                          >
                            <Icon className="h-3.5 w-3.5" />
                          </button>
                        ) : null,
                      )}
                    </div>
                    </div>
                  );
                })}
              </div>

              <div className="mt-1 border-t border-zinc-200 pt-1 dark:border-zinc-700/80">
                <button
                  type="button"
                  data-tour="add-model"
                  onClick={() => {
                    setMenuOpen(false);
                    onOpenAddModel();
                  }}
                  className="flex w-full items-center gap-2 rounded-xl px-2.5 py-2 text-xs font-medium text-zinc-700 transition hover:bg-zinc-100 dark:text-zinc-200 dark:hover:bg-white/10"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Add a model
                </button>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Right: Runtime Status Pill + GPU Toggle + Params + Light/Dark Toggle */}
      <div className="flex items-center gap-2">
        <div
          title={session.stage_message ?? undefined}
          data-tour="runtime-status"
          className="hidden items-center gap-2 rounded-full border border-zinc-200 bg-zinc-50 px-3 py-1 text-xs text-zinc-700 dark:border-zinc-700/80 dark:bg-chatdark-elevated dark:text-zinc-200 sm:inline-flex"
        >
          <span className={`h-2 w-2 rounded-full ${stateInfo.dot}`} />
          <span className="font-medium">{stateInfo.label}</span>
          {session.gpu && (
            <span className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
              {vmMode === "shared_vm" ? `Shared ${session.gpu}` : session.gpu}
            </span>
          )}
          {vramText && (
            <span className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
              • {vramText}
            </span>
          )}
          {countdown && (
            <span className="font-mono text-[11px] text-zinc-400 dark:text-zinc-400">
              • {countdown}
            </span>
          )}
        </div>

        {canBoot ? (
          <button
            type="button"
            data-tour="gpu-button"
            onClick={() => trigger("boot", onStartGpu)}
            disabled={!selectedModelId || pendingAction === "boot"}
            className="inline-flex items-center gap-1.5 rounded-full bg-zinc-900 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-zinc-700 disabled:opacity-40 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
          >
            {pendingAction === "boot" ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Play className="h-3 w-3 fill-current" />
            )}
            {pendingAction === "boot"
              ? "Requesting VM..."
              : session.state === "ERROR"
                ? "Retry Boot"
                : "Boot GPU"}
          </button>
        ) : (
          <button
            type="button"
            data-tour="gpu-button"
            onClick={() => trigger("stop", onStopGpu)}
            disabled={pendingAction === "stop" || session.state === "STOPPING"}
            className="inline-flex items-center gap-1.5 rounded-full bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-500 disabled:opacity-70"
          >
            {pendingAction === "stop" || session.state === "STOPPING" ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Square className="h-3 w-3 fill-current" />
            )}
            {pendingAction === "stop" || session.state === "STOPPING"
              ? "Stopping..."
              : isBusy
                ? "Abort"
                : "Stop GPU"}
          </button>
        )}

        {activeVmCount > 0 && (activeVmCount > 1 || canBoot) && (
          <button
            type="button"
            onClick={() => trigger("stopAll", onStopAllGpus)}
            disabled={pendingAction === "stopAll"}
            title="Stop all active Colab VM sessions"
            className="inline-flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 text-[11px] font-semibold text-rose-600 transition hover:bg-rose-500/20 disabled:opacity-70 dark:text-rose-300"
          >
            {pendingAction === "stopAll" && <Loader2 className="h-3 w-3 animate-spin" />}
            {pendingAction === "stopAll" ? "Stopping..." : `Stop All (${activeVmCount})`}
          </button>
        )}

        <button
          type="button"
          data-tour="params"
          onClick={onToggleParams}
          title="Inference parameters"
          className={`rounded-full p-2 transition ${
            showParams
              ? "bg-zinc-200 text-zinc-900 dark:bg-chatdark-elevated dark:text-white"
              : "text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
          }`}
        >
          <SlidersHorizontal className="h-4 w-4" />
        </button>

        <button
          type="button"
          onClick={onToggleTheme}
          title={theme === "dark" ? "Switch to Light mode" : "Switch to Dark mode"}
          className="rounded-full p-2 text-zinc-500 transition hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
        >
          {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>
    </header>
  );
}
