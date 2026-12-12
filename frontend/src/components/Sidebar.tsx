import {
  Check,
  Edit2,
  HardDrive,
  Images,
  Loader2,
  Moon,
  PanelLeftClose,
  Power,
  RefreshCw,
  Search,
  Settings,
  CircleHelp,
  SquarePen,
  Sun,
  Terminal,
  Trash2,
  X,
  Zap,
} from "lucide-react";
import { useState } from "react";
import { usePending } from "../hooks/useAsyncAction";
import type { ThemeMode } from "../hooks/useTheme";
import type {
  Conversation,
  ModelConfig,
  RuntimeSessionStatus,
  RuntimeState,
  UsageInfo,
  VMMode,
} from "../types";

interface SidebarProps {
  open: boolean;
  conversations: Conversation[];
  activeConversationId: string | null;
  /** Conversations with a generation in flight (from any tab). */
  busyConversationIds?: Set<string>;
  models: ModelConfig[];
  sessions: Record<string, RuntimeSessionStatus>;
  activeVmCount: number;
  vmMode: VMMode;
  usage: UsageInfo;
  theme: ThemeMode;
  showLogs: boolean;
  artifactsOpen: boolean;
  onOpenArtifacts: () => void;
  onToggleSidebar: () => void;
  onToggleTheme: () => void;
  onSelect: (id: string) => void;
  onCreate: () => void;
  onRename: (id: string, title: string) => Promise<unknown> | void;
  onDelete: (id: string) => Promise<unknown> | void;
  onStopSession: (id: string) => Promise<unknown> | void;
  onStopAllGpus: () => Promise<unknown> | void;
  onRefreshUsage: () => Promise<unknown> | void;
  onOpenDriveCache: () => void;
  onToggleLogs: () => void;
  onOpenSettings: () => void;
  onOpenGuide: () => void;
}

const DOT_COLOR_BY_STATE: Record<RuntimeState, string> = {
  STOPPED: "bg-zinc-400",
  PROVISIONING: "bg-amber-500 animate-pulse",
  AWAITING_DRIVE_AUTH: "bg-sky-500 animate-pulse",
  BOOTSTRAPPING: "bg-amber-500 animate-pulse",
  IDLE_NO_MODEL: "bg-emerald-500",
  STAGING_MODEL: "bg-blue-500 animate-pulse",
  LOADING_MODEL: "bg-blue-500 animate-pulse",
  READY: "bg-emerald-500",
  GENERATING: "bg-violet-500 animate-pulse",
  UNLOADING: "bg-amber-500 animate-pulse",
  STOPPING: "bg-rose-500 animate-pulse",
  ERROR: "bg-rose-500",
};

type DateGroup = "Today" | "Yesterday" | "Previous 7 days" | "Older";

function groupForTimestamp(iso: string): DateGroup {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return "Older";
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const itemDay = new Date(dt.getFullYear(), dt.getMonth(), dt.getDate()).getTime();
  const diffDays = Math.round((startOfToday - itemDay) / 86_400_000);
  if (diffDays <= 0) return "Today";
  if (diffDays === 1) return "Yesterday";
  if (diffDays <= 7) return "Previous 7 days";
  return "Older";
}

export function Sidebar({
  open,
  conversations,
  activeConversationId,
  busyConversationIds,
  models,
  sessions,
  activeVmCount,
  vmMode,
  usage,
  theme,
  showLogs,
  artifactsOpen,
  onOpenArtifacts,
  onToggleSidebar,
  onToggleTheme,
  onSelect,
  onCreate,
  onRename,
  onDelete,
  onStopSession,
  onStopAllGpus,
  onRefreshUsage,
  onOpenDriveCache,
  onToggleLogs,
  onOpenSettings,
  onOpenGuide,
}: SidebarProps) {
  const [query, setQuery] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState("");
  const { run, isPending } = usePending();

  if (!open) return null;

  const sharedSession = sessions["default"];
  const modelLookup = new Map(models.map((m) => [m.id, m]));
  const filtered = conversations.filter((c) =>
    c.title.toLowerCase().includes(query.toLowerCase()),
  );

  const grouped: Record<DateGroup, Conversation[]> = {
    Today: [],
    Yesterday: [],
    "Previous 7 days": [],
    Older: [],
  };
  for (const conv of filtered) {
    grouped[groupForTimestamp(conv.updated_at || conv.created_at)].push(conv);
  }
  const groupOrder: DateGroup[] = ["Today", "Yesterday", "Previous 7 days", "Older"];

  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-zinc-200 bg-[#f9f9f9] dark:border-chatdark-border dark:bg-chatdark-sidebar">
      {/* Top Action Row */}
      <div className="flex h-14 items-center justify-between px-3">
        <button
          type="button"
          onClick={onToggleSidebar}
          title="Collapse sidebar"
          className="rounded-lg p-2 text-zinc-600 transition hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
        >
          <PanelLeftClose className="h-4 w-4" />
        </button>

        <button
          type="button"
          data-tour="new-chat"
          onClick={onCreate}
          title="New chat"
          className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-zinc-700 transition hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-200 dark:hover:bg-chatdark-elevated dark:hover:text-white"
        >
          <SquarePen className="h-4 w-4" />
          New chat
        </button>
      </div>

      {/* Search */}
      <div className="px-3 pb-2">
        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-zinc-400 dark:text-zinc-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search chats..."
            className="w-full rounded-xl border border-zinc-200/90 bg-white py-1.5 pl-8 pr-3 text-xs text-zinc-900 placeholder-zinc-400 outline-none transition focus:border-zinc-400 dark:border-zinc-800 dark:bg-chatdark-bg dark:text-zinc-100 dark:placeholder-zinc-500 dark:focus:border-zinc-600"
          />
        </div>
      </div>

      <div className="px-2 pb-1">
        <button
          type="button"
          data-tour="artifacts"
          onClick={onOpenArtifacts}
          aria-current={artifactsOpen ? "page" : undefined}
          className={`flex w-full items-center gap-2 rounded-xl px-2.5 py-2 text-[13px] font-medium transition ${
            artifactsOpen
              ? "bg-zinc-200/80 text-zinc-900 dark:bg-chatdark-elevated dark:text-white"
              : "text-zinc-700 hover:bg-zinc-200/50 dark:text-zinc-300 dark:hover:bg-chatdark-elevated/60"
          }`}
        >
          <Images className="h-4 w-4" />
          Artifacts
        </button>
      </div>

      {/* Date-grouped Conversation History */}
      <div className="flex-1 space-y-4 overflow-y-auto px-2 py-2">
        {filtered.length === 0 ? (
          <div className="px-3 py-8 text-center text-xs text-zinc-400 dark:text-zinc-500">
            No conversations yet.
          </div>
        ) : (
          groupOrder.map((groupName) => {
            const items = grouped[groupName];
            if (items.length === 0) return null;
            return (
              <div key={groupName}>
                <div className="mb-1 px-2.5 text-[11px] font-medium text-zinc-400 dark:text-zinc-500">
                  {groupName}
                </div>
                <div className="space-y-0.5">
                  {items.map((conv) => {
                    const isActive = !artifactsOpen && conv.id === activeConversationId;
                    const model = modelLookup.get(conv.model_id);
                    const isMultiVm = vmMode === "multi_vm";
                    const convSession = isMultiVm ? sessions[conv.id] : undefined;
                    const hasLiveVm =
                      convSession &&
                      convSession.state !== "STOPPED" &&
                      convSession.state !== "ERROR";
                    const isSharedModelLoaded =
                      !isMultiVm &&
                      sharedSession &&
                      sharedSession.state !== "STOPPED" &&
                      sharedSession.state !== "ERROR" &&
                      sharedSession.active_model_id === conv.model_id;
                    const isEditing = editingId === conv.id;

                    return (
                      <div
                        key={conv.id}
                        className={`group flex items-center justify-between rounded-xl px-2.5 py-2 text-sm transition ${
                          isActive
                            ? "bg-zinc-200/80 text-zinc-900 dark:bg-chatdark-elevated dark:text-white"
                            : "text-zinc-700 hover:bg-zinc-200/50 dark:text-zinc-300 dark:hover:bg-chatdark-elevated/60"
                        }`}
                      >
                        {isEditing ? (
                          <div className="flex flex-1 items-center gap-1">
                            <input
                              autoFocus
                              value={draftTitle}
                              onChange={(e) => setDraftTitle(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter" && draftTitle.trim()) {
                                  void run(`rename:${conv.id}`, () => onRename(conv.id, draftTitle.trim()));
                                  setEditingId(null);
                                } else if (e.key === "Escape") {
                                  setEditingId(null);
                                }
                              }}
                              className="min-w-0 flex-1 rounded-md border border-zinc-400 bg-white px-1.5 py-0.5 text-xs text-zinc-900 outline-none dark:border-zinc-600 dark:bg-chatdark-bg dark:text-white"
                            />
                            <button
                              type="button"
                              onClick={() => {
                                if (draftTitle.trim())
                                  void run(`rename:${conv.id}`, () => onRename(conv.id, draftTitle.trim()));
                                setEditingId(null);
                              }}
                              className="text-emerald-600 dark:text-emerald-400"
                            >
                              <Check className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => setEditingId(null)}
                              className="text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-200"
                            >
                              <X className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        ) : (
                          <>
                            <button
                              type="button"
                              onClick={() => onSelect(conv.id)}
                              className="min-w-0 flex-1 text-left"
                            >
                              <div className="flex items-center gap-1.5">
                                {convSession && convSession.state !== "STOPPED" && (
                                  <span
                                    title={`Colab VM: ${convSession.state}`}
                                    className={`h-2 w-2 shrink-0 rounded-full ${
                                      DOT_COLOR_BY_STATE[convSession.state] ?? "bg-zinc-400"
                                    }`}
                                  />
                                )}
                                {isSharedModelLoaded && (
                                  <span
                                    title={`Loaded on shared ${sharedSession?.gpu ?? "Colab"} VM`}
                                    className="h-2 w-2 shrink-0 rounded-full bg-emerald-500"
                                  />
                                )}
                                {busyConversationIds?.has(conv.id) && (
                                  <Loader2
                                    aria-label="Generating"
                                    className="h-3 w-3 shrink-0 animate-spin text-violet-500"
                                  />
                                )}
                                <span className="truncate text-[13px] font-medium leading-tight">
                                  {conv.title}
                                </span>
                              </div>
                              <div className="mt-0.5 flex items-center gap-1 truncate text-[10px] text-zinc-400 dark:text-zinc-500">
                                <span className="truncate">
                                  {model ? model.name : conv.model_id}
                                </span>
                                {hasLiveVm && convSession.gpu && (
                                  <span className="shrink-0 rounded bg-zinc-200/80 px-1 font-mono text-[9px] text-zinc-600 dark:bg-zinc-800 dark:text-zinc-300">
                                    {convSession.gpu}
                                  </span>
                                )}
                              </div>
                            </button>

                            <div
                              className={`ml-1 items-center gap-0.5 group-hover:flex ${
                                isPending(`stop:${conv.id}`) || isPending(`delete:${conv.id}`) ? "flex" : "hidden"
                              }`}
                            >
                              {hasLiveVm && (
                                <button
                                  type="button"
                                  disabled={isPending(`stop:${conv.id}`)}
                                  onClick={() => run(`stop:${conv.id}`, () => onStopSession(conv.id))}
                                  title={isPending(`stop:${conv.id}`) ? "Stopping VM..." : "Stop this chat's Colab VM"}
                                  className="rounded-md p-1 text-rose-500 hover:bg-rose-500/15 disabled:opacity-70"
                                >
                                  {isPending(`stop:${conv.id}`) ? (
                                    <Loader2 className="h-3 w-3 animate-spin" />
                                  ) : (
                                    <Power className="h-3 w-3" />
                                  )}
                                </button>
                              )}
                              <button
                                type="button"
                                onClick={() => {
                                  setEditingId(conv.id);
                                  setDraftTitle(conv.title);
                                }}
                                title="Rename"
                                className="rounded-md p-1 text-zinc-400 hover:bg-zinc-300/60 hover:text-zinc-800 dark:hover:bg-zinc-700 dark:hover:text-zinc-100"
                              >
                                <Edit2 className="h-3 w-3" />
                              </button>
                              <button
                                type="button"
                                disabled={isPending(`delete:${conv.id}`)}
                                onClick={() => run(`delete:${conv.id}`, () => onDelete(conv.id))}
                                title={isPending(`delete:${conv.id}`) ? "Deleting..." : "Delete"}
                                className="rounded-md p-1 text-zinc-400 hover:bg-rose-500/15 hover:text-rose-600 disabled:opacity-70 dark:hover:text-rose-400"
                              >
                                {isPending(`delete:${conv.id}`) ? (
                                  <Loader2 className="h-3 w-3 animate-spin" />
                                ) : (
                                  <Trash2 className="h-3 w-3" />
                                )}
                              </button>
                            </div>
                          </>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })
        )}
      </div>

      {/* Bottom Utility Footer */}
      <div className="border-t border-zinc-200 p-2.5 dark:border-chatdark-border">
        {activeVmCount > 0 && (
          <div className="mb-1.5 flex items-center justify-between rounded-xl border border-emerald-500/25 bg-emerald-500/10 px-2.5 py-1.5 text-[11px]">
            <span className="font-medium text-emerald-700 dark:text-emerald-300">
              {vmMode === "shared_vm"
                ? `Shared VM${sharedSession?.gpu ? ` (${sharedSession.gpu})` : ""}`
                : `${activeVmCount} Active VM${activeVmCount > 1 ? "s" : ""}`}
            </span>
            <button
              type="button"
              disabled={isPending("stopAll")}
              onClick={() => run("stopAll", onStopAllGpus)}
              className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2 py-0.5 text-[10px] font-semibold text-white transition hover:bg-rose-500 disabled:opacity-70"
            >
              {isPending("stopAll") && <Loader2 className="h-2.5 w-2.5 animate-spin" />}
              {isPending("stopAll") ? "Stopping..." : vmMode === "shared_vm" ? "Stop GPU" : "Stop All"}
            </button>
          </div>
        )}

        <button
          type="button"
          data-tour="compute-units"
          disabled={isPending("usage")}
          onClick={() => run("usage", onRefreshUsage)}
          title={isPending("usage") ? "Refreshing..." : "Refresh Colab Compute Unit balance"}
          className={`mb-1.5 flex w-full items-center justify-between rounded-xl px-2.5 py-2 text-xs transition ${
            usage.alert_triggered
              ? "bg-rose-50 text-rose-700 dark:bg-rose-500/15 dark:text-rose-300"
              : "text-zinc-700 hover:bg-zinc-200/60 dark:text-zinc-300 dark:hover:bg-chatdark-elevated/70"
          }`}
        >
          <span className="inline-flex items-center gap-2 font-medium">
            <Zap className="h-3.5 w-3.5 text-amber-500" />
            <span className="font-mono">
              {usage.balance_cu !== null ? `${usage.balance_cu.toFixed(1)} CU` : "-- CU"}
            </span>
            {usage.burn_rate_cu_per_hour !== null && usage.burn_rate_cu_per_hour > 0 && (
              <span className="text-[11px] text-zinc-400 dark:text-zinc-500">
                ({usage.burn_rate_cu_per_hour.toFixed(1)}/hr)
              </span>
            )}
          </span>
          <RefreshCw className={`h-3 w-3 text-zinc-400 ${isPending("usage") ? "animate-spin" : ""}`} />
        </button>

        <div className="grid grid-cols-4 gap-1" data-tour="sidebar-tools">
          <button
            type="button"
            onClick={onOpenDriveCache}
            title="Google Drive Cache"
            className="flex items-center justify-center rounded-xl py-2 text-zinc-600 transition hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
          >
            <HardDrive className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onToggleLogs}
            title="Worker & Gateway Logs"
            className={`flex items-center justify-center rounded-xl py-2 transition ${
              showLogs
                ? "bg-zinc-200 text-zinc-900 dark:bg-chatdark-elevated dark:text-white"
                : "text-zinc-600 hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
            }`}
          >
            <Terminal className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onOpenGuide}
            title="Get started guide"
            aria-label="Get started guide"
            className="flex items-center justify-center rounded-xl py-2 text-zinc-600 transition hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
          >
            <CircleHelp className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onOpenSettings}
            title="Settings"
            className="flex items-center justify-center rounded-xl py-2 text-zinc-600 transition hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
          >
            <Settings className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onToggleTheme}
            title={theme === "dark" ? "Switch to Light mode" : "Switch to Dark mode"}
            className="flex items-center justify-center rounded-xl py-2 text-zinc-600 transition hover:bg-zinc-200/70 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
          >
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </div>
    </aside>
  );
}
