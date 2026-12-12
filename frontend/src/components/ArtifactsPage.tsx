import {
  ArrowLeft,
  ArrowRightCircle,
  AudioLines,
  Check,
  Copy,
  Download,
  ImageOff,
  Images,
  Loader2,
  MessageSquare,
  RefreshCw,
  Search,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { usePending } from "../hooks/useAsyncAction";
import type { Artifact, ArtifactCategory, ModelConfig } from "../types";
import { isAudioMime, isVideoMime } from "../types";

interface ArtifactsPageProps {
  models: ModelConfig[];
  onBack: () => void;
  onOpenConversation: (conversationId: string) => void;
  onUseAsInput: (artifact: Artifact) => void;
  onError: (message: string) => void;
}

type CategoryFilter = "all" | ArtifactCategory;
type LinkFilter = "any" | "linked" | "detached";
type SortKey = "newest" | "oldest" | "largest";
type DateGroup = "Today" | "Yesterday" | "Previous 7 days" | "Previous 30 days" | "Older";

const DATE_GROUPS: DateGroup[] = ["Today", "Yesterday", "Previous 7 days", "Previous 30 days", "Older"];
const NO_CHAT = "__none__";

function dateGroup(iso: string): DateGroup {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return "Older";
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const diffDays = (startOfToday - new Date(dt.getFullYear(), dt.getMonth(), dt.getDate()).getTime()) / 86400000;
  if (diffDays <= 0) return "Today";
  if (diffDays <= 1) return "Yesterday";
  if (diffDays <= 7) return "Previous 7 days";
  if (diffDays <= 30) return "Previous 30 days";
  return "Older";
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function fileExt(mime: string): string {
  if (mime === "video/mp4") return "mp4";
  if (mime === "image/jpeg") return "jpg";
  if (mime === "image/webp") return "webp";
  return "png";
}

const selectCls =
  "rounded-xl border border-zinc-200 bg-white px-2.5 py-1.5 text-xs text-zinc-800 outline-none transition focus:border-zinc-400 dark:border-zinc-700 dark:bg-chatdark-elevated dark:text-zinc-200 dark:focus:border-zinc-500";

export function ArtifactsPage({
  models,
  onBack,
  onOpenConversation,
  onUseAsInput,
  onError,
}: ArtifactsPageProps) {
  const [artifacts, setArtifacts] = useState<Artifact[] | null>(null);
  const [category, setCategory] = useState<CategoryFilter>("all");
  const [query, setQuery] = useState("");
  const [chatFilter, setChatFilter] = useState("");
  const [modelFilter, setModelFilter] = useState("");
  const [linkFilter, setLinkFilter] = useState<LinkFilter>("any");
  const [sort, setSort] = useState<SortKey>("newest");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const { run, isPending } = usePending();
  // Keep a stable reference so an inline `onError` prop never retriggers loading.
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;
  const reportError = useCallback((err: unknown) => {
    onErrorRef.current(err instanceof Error ? err.message : String(err));
  }, []);

  const modelName = useCallback(
    (id: string | null) => (id ? models.find((m) => m.id === id)?.name ?? id : "Unknown model"),
    [models],
  );

  const load = useCallback(async () => {
    try {
      setArtifacts(await api.listArtifacts());
    } catch (err) {
      reportError(err);
      setArtifacts((prev) => prev ?? []);
    }
  }, [reportError]);

  useEffect(() => {
    void run("load", load);
  }, [load, run]);

  const all = artifacts ?? [];

  const counts = useMemo(
    () => ({
      all: all.length,
      uploaded: all.filter((a) => a.category === "uploaded").length,
      generated: all.filter((a) => a.category === "generated").length,
    }),
    [all],
  );

  const chatOptions = useMemo(() => {
    const map = new Map<string, string>();
    for (const a of all) {
      if (!a.conversation_id) continue;
      const label = a.conversation_exists
        ? a.conversation_title ?? a.conversation_id
        : `${a.conversation_title ?? "Deleted chat"} (deleted)`;
      map.set(a.conversation_id, label);
    }
    return Array.from(map.entries()).sort((x, y) => x[1].localeCompare(y[1]));
  }, [all]);

  const modelOptions = useMemo(
    () => Array.from(new Set(all.map((a) => a.model_id).filter((m): m is string => Boolean(m)))),
    [all],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = all.filter((a) => {
      if (category !== "all" && a.category !== category) return false;
      if (chatFilter === NO_CHAT ? a.conversation_id !== null : chatFilter && a.conversation_id !== chatFilter)
        return false;
      if (modelFilter && a.model_id !== modelFilter) return false;
      if (linkFilter === "linked" && a.linked_message_count === 0) return false;
      if (linkFilter === "detached" && a.linked_message_count > 0) return false;
      if (q) {
        const hay = `${a.prompt ?? ""} ${a.conversation_title ?? ""} ${a.model_id ?? ""} ${a.seed ?? ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    list.sort((x, y) => {
      if (sort === "largest") return y.size_bytes - x.size_bytes;
      const diff = new Date(x.created_at).getTime() - new Date(y.created_at).getTime();
      return sort === "oldest" ? diff : -diff;
    });
    return list;
  }, [all, category, chatFilter, modelFilter, linkFilter, query, sort]);

  const grouped = useMemo(() => {
    if (sort === "largest") return [{ label: null as DateGroup | null, items: filtered }];
    const buckets = new Map<DateGroup, Artifact[]>();
    for (const a of filtered) {
      const g = dateGroup(a.created_at);
      buckets.set(g, [...(buckets.get(g) ?? []), a]);
    }
    const order = sort === "oldest" ? [...DATE_GROUPS].reverse() : DATE_GROUPS;
    return order
      .filter((g) => buckets.has(g))
      .map((g) => ({ label: g as DateGroup | null, items: buckets.get(g) ?? [] }));
  }, [filtered, sort]);

  const selected = all.find((a) => a.id === selectedId) ?? null;
  const filtersActive =
    category !== "all" || query || chatFilter || modelFilter || linkFilter !== "any";

  const resetFilters = () => {
    setCategory("all");
    setQuery("");
    setChatFilter("");
    setModelFilter("");
    setLinkFilter("any");
  };

  const deleteArtifact = async (id: string) => {
    try {
      await api.deleteArtifact(id);
      setArtifacts((prev) => (prev ?? []).filter((a) => a.id !== id));
      setSelectedId(null);
      setConfirmDeleteId(null);
    } catch (err) {
      reportError(err);
      throw err;
    }
  };

  // Keyboard: Esc closes, arrows navigate within the filtered list.
  useEffect(() => {
    if (!selected) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSelectedId(null);
        setConfirmDeleteId(null);
      } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const idx = filtered.findIndex((a) => a.id === selected.id);
        if (idx === -1) return;
        const next = filtered[idx + (e.key === "ArrowRight" ? 1 : -1)];
        if (next) {
          setSelectedId(next.id);
          setConfirmDeleteId(null);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selected, filtered]);

  const categoryTabs: { key: CategoryFilter; label: string; icon: ReactNode }[] = [
    { key: "all", label: "All", icon: <Images className="h-3.5 w-3.5" /> },
    { key: "uploaded", label: "Uploaded", icon: <Upload className="h-3.5 w-3.5" /> },
    { key: "generated", label: "Generated", icon: <Sparkles className="h-3.5 w-3.5" /> },
  ];

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {/* Header */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-zinc-200/70 bg-white/85 px-4 backdrop-blur dark:border-chatdark-border/80 dark:bg-chatdark-bg/90">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onBack}
            title="Back to chat"
            className="rounded-lg p-2 text-zinc-600 transition hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-100"
          >
            <ArrowLeft className="h-4 w-4" />
          </button>
          <h1 className="text-[15px] font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
            Artifacts
          </h1>
          {artifacts && (
            <span className="rounded-md bg-zinc-100 px-1.5 py-0.5 font-mono text-[11px] text-zinc-600 dark:bg-chatdark-elevated dark:text-zinc-300">
              {artifacts.length}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={() => run("load", load)}
          disabled={isPending("load")}
          title="Refresh"
          className="inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium text-zinc-600 transition hover:bg-zinc-100 hover:text-zinc-900 disabled:opacity-60 dark:text-zinc-300 dark:hover:bg-chatdark-elevated dark:hover:text-white"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isPending("load") ? "animate-spin" : ""}`} />
          {isPending("load") ? "Refreshing..." : "Refresh"}
        </button>
      </header>

      {/* Toolbar */}
      <div className="border-b border-zinc-200/70 px-4 py-3 dark:border-chatdark-border/80">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl border border-zinc-200 bg-zinc-50 p-0.5 dark:border-zinc-700 dark:bg-chatdark-sidebar">
            {categoryTabs.map((tab) => (
              <button
                key={tab.key}
                type="button"
                onClick={() => setCategory(tab.key)}
                aria-pressed={category === tab.key}
                className={`inline-flex items-center gap-1.5 rounded-[10px] px-3 py-1.5 text-xs font-medium transition ${
                  category === tab.key
                    ? "bg-white text-zinc-900 shadow-sm dark:bg-chatdark-elevated dark:text-white"
                    : "text-zinc-500 hover:text-zinc-800 dark:text-zinc-400 dark:hover:text-zinc-200"
                }`}
              >
                {tab.icon}
                {tab.label}
                <span className="font-mono text-[10px] text-zinc-400">{counts[tab.key]}</span>
              </button>
            ))}
          </div>

          <div className="relative min-w-[180px] flex-1">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-zinc-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search prompts, chats, seeds..."
              className="w-full rounded-xl border border-zinc-200 bg-white py-1.5 pl-8 pr-3 text-xs text-zinc-900 placeholder-zinc-400 outline-none transition focus:border-zinc-400 dark:border-zinc-700 dark:bg-chatdark-elevated dark:text-zinc-100 dark:focus:border-zinc-500"
            />
          </div>

          <select
            value={chatFilter}
            onChange={(e) => setChatFilter(e.target.value)}
            className={`${selectCls} max-w-[200px]`}
            aria-label="Filter by chat"
          >
            <option value="">All chats</option>
            <option value={NO_CHAT}>Not used in a chat</option>
            {chatOptions.map(([id, label]) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
          </select>

          <select
            value={modelFilter}
            onChange={(e) => setModelFilter(e.target.value)}
            className={`${selectCls} max-w-[200px]`}
            aria-label="Filter by model"
          >
            <option value="">All models</option>
            {modelOptions.map((id) => (
              <option key={id} value={id}>
                {modelName(id)}
              </option>
            ))}
          </select>

          <select
            value={linkFilter}
            onChange={(e) => setLinkFilter(e.target.value as LinkFilter)}
            className={selectCls}
            aria-label="Filter by chat status"
            title="Detached = replaced by an edit/regenerate, or never sent"
          >
            <option value="any">Any status</option>
            <option value="linked">Shown in chat</option>
            <option value="detached">Detached / replaced</option>
          </select>

          <select
            value={sort}
            onChange={(e) => setSort(e.target.value as SortKey)}
            className={selectCls}
            aria-label="Sort"
          >
            <option value="newest">Newest first</option>
            <option value="oldest">Oldest first</option>
            <option value="largest">Largest first</option>
          </select>

          {filtersActive && (
            <button
              type="button"
              onClick={resetFilters}
              className="inline-flex items-center gap-1 rounded-xl px-2 py-1.5 text-xs text-zinc-500 transition hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-white"
            >
              <X className="h-3 w-3" /> Clear
            </button>
          )}
        </div>
      </div>

      {/* Grid */}
      <div className="flex-1 overflow-y-auto px-4 py-4">
        <div className="mx-auto max-w-6xl">
          {artifacts === null ? (
            <div className="flex min-h-[40vh] items-center justify-center gap-2 text-sm text-zinc-500">
              <Loader2 className="h-4 w-4 animate-spin" /> Loading artifacts...
            </div>
          ) : filtered.length === 0 ? (
            <div className="flex min-h-[40vh] flex-col items-center justify-center gap-2 text-center text-sm text-zinc-500 dark:text-zinc-400">
              <ImageOff className="h-8 w-8 text-zinc-300 dark:text-zinc-600" />
              {all.length === 0
                ? "No artifacts yet. Uploaded and generated images will appear here."
                : "No artifacts match these filters."}
              {filtersActive && all.length > 0 && (
                <button
                  type="button"
                  onClick={resetFilters}
                  className="mt-1 rounded-full border border-zinc-300 px-3 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-100 dark:border-zinc-600 dark:text-zinc-200 dark:hover:bg-chatdark-elevated"
                >
                  Clear filters
                </button>
              )}
            </div>
          ) : (
            <div className="space-y-6">
              {grouped.map((group) => (
                <section key={group.label ?? "all"}>
                  {group.label && (
                    <h2 className="mb-2 text-[11px] font-medium uppercase tracking-wide text-zinc-400 dark:text-zinc-500">
                      {group.label} <span className="font-mono normal-case">({group.items.length})</span>
                    </h2>
                  )}
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
                    {group.items.map((a) => (
                      <button
                        key={a.id}
                        type="button"
                        onClick={() => {
                          setSelectedId(a.id);
                          setConfirmDeleteId(null);
                        }}
                        className="group relative aspect-square overflow-hidden rounded-2xl border border-zinc-200 bg-zinc-100 text-left transition hover:border-zinc-400 focus:outline-none focus:ring-2 focus:ring-zinc-400 dark:border-zinc-800 dark:bg-chatdark-sidebar dark:hover:border-zinc-600"
                      >
                        {isAudioMime(a.mime_type) ? (
                          <div className="flex h-full w-full flex-col items-center justify-center gap-1 text-zinc-500 transition group-hover:scale-[1.02] dark:text-zinc-400">
                            <AudioLines className="h-8 w-8" />
                            <span className="text-[11px] font-medium">Audio</span>
                          </div>
                        ) : isVideoMime(a.mime_type) ? (
                          <>
                            <video
                              src={`${a.url}#t=0.1`}
                              muted
                              playsInline
                              preload="metadata"
                              className="h-full w-full object-cover transition group-hover:scale-[1.02]"
                            />
                            <span className="absolute bottom-2 right-2 rounded-full bg-black/70 px-2 py-0.5 text-[10px] font-semibold text-white">
                              ▶ Video
                            </span>
                          </>
                        ) : (
                          <img
                            src={a.url}
                            alt={a.prompt ?? a.category}
                            loading="lazy"
                            className="h-full w-full object-cover transition group-hover:scale-[1.02]"
                          />
                        )}
                        <span
                          className={`absolute left-2 top-2 inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold backdrop-blur ${
                            a.category === "generated"
                              ? "bg-violet-600/85 text-white"
                              : "bg-sky-600/85 text-white"
                          }`}
                        >
                          {a.category === "generated" ? (
                            <Sparkles className="h-2.5 w-2.5" />
                          ) : (
                            <Upload className="h-2.5 w-2.5" />
                          )}
                          {a.category === "generated" ? "Generated" : "Uploaded"}
                        </span>
                        {a.linked_message_count === 0 && (
                          <span
                            title="Not currently shown in any chat (replaced by an edit/regenerate, or never sent)"
                            className="absolute right-2 top-2 rounded-full bg-black/60 px-2 py-0.5 text-[10px] font-medium text-white backdrop-blur"
                          >
                            Detached
                          </span>
                        )}
                        <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/75 to-transparent px-2.5 pb-2 pt-6 text-white">
                          <p className="line-clamp-2 text-[11px] leading-snug">
                            {a.prompt || <span className="italic opacity-70">No prompt</span>}
                          </p>
                          <p className="mt-0.5 truncate font-mono text-[10px] opacity-70">
                            {a.width && a.height ? `${a.width}×${a.height}` : ""}
                            {a.conversation_title ? ` • ${a.conversation_title}` : ""}
                          </p>
                        </div>
                      </button>
                    ))}
                  </div>
                </section>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Detail viewer */}
      {selected && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
          onClick={() => {
            setSelectedId(null);
            setConfirmDeleteId(null);
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="flex max-h-[92vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-zinc-700/60 bg-white shadow-2xl dark:bg-chatdark-elevated md:flex-row"
          >
            <div className="flex min-h-0 flex-1 items-center justify-center bg-zinc-950 p-3">
              {isAudioMime(selected.mime_type) ? (
                <audio key={selected.id} src={selected.url} controls autoPlay className="w-full max-w-md" />
              ) : isVideoMime(selected.mime_type) ? (
                <video
                  key={selected.id}
                  src={selected.url}
                  controls
                  autoPlay
                  loop
                  playsInline
                  className="max-h-[60vh] max-w-full object-contain md:max-h-[88vh]"
                />
              ) : (
                <img
                  src={selected.url}
                  alt={selected.prompt ?? "Artifact"}
                  className="max-h-[60vh] max-w-full object-contain md:max-h-[88vh]"
                />
              )}
            </div>

            <aside className="flex w-full shrink-0 flex-col gap-3 overflow-y-auto p-4 text-sm md:w-80">
              <div className="flex items-start justify-between gap-2">
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                    selected.category === "generated"
                      ? "bg-violet-500/15 text-violet-700 dark:text-violet-300"
                      : "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                  }`}
                >
                  {selected.category === "generated" ? "Generated" : "Uploaded"}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedId(null);
                    setConfirmDeleteId(null);
                  }}
                  title="Close (Esc)"
                  className="rounded-full p-1 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900 dark:hover:bg-zinc-700 dark:hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              {selected.prompt && (
                <div>
                  <div className="mb-1 flex items-center justify-between text-[11px] font-medium uppercase tracking-wide text-zinc-400">
                    Prompt
                    <button
                      type="button"
                      onClick={async () => {
                        await navigator.clipboard.writeText(selected.prompt ?? "");
                        setCopied(true);
                        setTimeout(() => setCopied(false), 1500);
                      }}
                      title="Copy prompt"
                      className="rounded p-0.5 normal-case hover:text-zinc-700 dark:hover:text-zinc-200"
                    >
                      {copied ? <Check className="h-3 w-3 text-emerald-500" /> : <Copy className="h-3 w-3" />}
                    </button>
                  </div>
                  <p className="max-h-40 overflow-y-auto whitespace-pre-wrap rounded-xl bg-zinc-50 p-2.5 text-[13px] text-zinc-800 dark:bg-chatdark-sidebar dark:text-zinc-200">
                    {selected.prompt}
                  </p>
                </div>
              )}

              <dl className="grid grid-cols-[auto,1fr] gap-x-3 gap-y-1.5 text-xs">
                <dt className="text-zinc-400">Chat</dt>
                <dd className="truncate text-zinc-800 dark:text-zinc-200">
                  {selected.conversation_id
                    ? `${selected.conversation_title ?? selected.conversation_id}${
                        selected.conversation_exists ? "" : " (deleted)"
                      }`
                    : "—"}
                </dd>
                <dt className="text-zinc-400">Model</dt>
                <dd className="truncate text-zinc-800 dark:text-zinc-200">
                  {selected.model_id ? modelName(selected.model_id) : "—"}
                </dd>
                {selected.seed !== null && (
                  <>
                    <dt className="text-zinc-400">Seed</dt>
                    <dd className="font-mono text-zinc-800 dark:text-zinc-200">{selected.seed}</dd>
                  </>
                )}
                {Object.entries(selected.params)
                  .filter(([k, v]) => k !== "seed" && v !== null && v !== "" && typeof v !== "object")
                  .map(([k, v]) => (
                    <div key={k} className="contents">
                      <dt className="text-zinc-400">{k}</dt>
                      <dd className="truncate font-mono text-zinc-800 dark:text-zinc-200">{String(v)}</dd>
                    </div>
                  ))}
                <dt className="text-zinc-400">Size</dt>
                <dd className="font-mono text-zinc-800 dark:text-zinc-200">
                  {selected.width && selected.height ? `${selected.width}×${selected.height} • ` : ""}
                  {formatBytes(selected.size_bytes)}
                </dd>
                <dt className="text-zinc-400">Created</dt>
                <dd className="text-zinc-800 dark:text-zinc-200">
                  {new Date(selected.created_at).toLocaleString()}
                </dd>
                <dt className="text-zinc-400">In chat</dt>
                <dd className="text-zinc-800 dark:text-zinc-200">
                  {selected.linked_message_count > 0
                    ? `Used in ${selected.linked_message_count} message${selected.linked_message_count > 1 ? "s" : ""}`
                    : "Detached (replaced or never sent)"}
                </dd>
              </dl>

              <div className="mt-auto flex flex-col gap-2 pt-2">
                {!isVideoMime(selected.mime_type) && (
                  <button
                    type="button"
                    onClick={() => onUseAsInput(selected)}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-zinc-900 px-3 py-2 text-xs font-semibold text-white transition hover:bg-zinc-700 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
                  >
                    <ArrowRightCircle className="h-3.5 w-3.5" /> Use as input in current chat
                  </button>
                )}
                {selected.conversation_id && selected.conversation_exists && (
                  <button
                    type="button"
                    onClick={() => onOpenConversation(selected.conversation_id as string)}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-zinc-200 px-3 py-2 text-xs font-medium text-zinc-700 transition hover:bg-zinc-100 dark:border-zinc-600 dark:text-zinc-200 dark:hover:bg-zinc-700"
                  >
                    <MessageSquare className="h-3.5 w-3.5" /> Open chat
                  </button>
                )}
                <a
                  href={selected.url}
                  download={`${selected.id}.${fileExt(selected.mime_type)}`}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-zinc-200 px-3 py-2 text-xs font-medium text-zinc-700 transition hover:bg-zinc-100 dark:border-zinc-600 dark:text-zinc-200 dark:hover:bg-zinc-700"
                >
                  <Download className="h-3.5 w-3.5" /> Download
                </a>
                {confirmDeleteId === selected.id ? (
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteId(null)}
                      disabled={isPending(`delete:${selected.id}`)}
                      className="flex-1 rounded-xl border border-zinc-200 px-3 py-2 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-50 dark:border-zinc-600 dark:text-zinc-200 dark:hover:bg-zinc-700"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={() => run(`delete:${selected.id}`, () => deleteArtifact(selected.id))}
                      disabled={isPending(`delete:${selected.id}`)}
                      className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-rose-600 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-500 disabled:opacity-70"
                    >
                      {isPending(`delete:${selected.id}`) ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Trash2 className="h-3.5 w-3.5" />
                      )}
                      {isPending(`delete:${selected.id}`) ? "Deleting..." : "Confirm delete"}
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => setConfirmDeleteId(selected.id)}
                    title={
                      selected.linked_message_count > 0
                        ? "Deleting also removes it from the chat messages that use it"
                        : "Delete permanently"
                    }
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium text-rose-600 transition hover:bg-rose-500/10 dark:text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" /> Delete
                  </button>
                )}
                {confirmDeleteId === selected.id && selected.linked_message_count > 0 && (
                  <p className="text-[11px] text-rose-600 dark:text-rose-400">
                    This image also disappears from the chat messages that use it.
                  </p>
                )}
                <p className="text-center text-[10px] text-zinc-400">← → to browse • Esc to close</p>
              </div>
            </aside>
          </div>
        </div>
      )}
    </div>
  );
}
