import { AlertTriangle, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, sendMessageStream } from "./api";
import { ModelEditor } from "./components/ModelEditor";
import { ArtifactsPage } from "./components/ArtifactsPage";
import { ChatThread } from "./components/ChatThread";
import { Composer } from "./components/Composer";
import { DriveAuthModal } from "./components/DriveAuthModal";
import { DriveCacheModal } from "./components/DriveCacheModal";
import { ProductTour, hasSeenGuide } from "./components/ProductTour";
import { LogsDrawer } from "./components/LogsDrawer";
import { ParamsDrawer } from "./components/ParamsDrawer";
import { RuntimeBar } from "./components/RuntimeBar";
import { SettingsModal } from "./components/SettingsModal";
import { Sidebar } from "./components/Sidebar";
import { useTheme } from "./hooks/useTheme";
import type {
  GenerationState,
  AppSettings,
  Artifact,
  Conversation,
  DriveCacheStatus,
  LogEntry,
  MediaAsset,
  Message,
  ModelConfig,
  RegistryPolicy,
  RuntimeSessionStatus,
  RuntimeStatus,
  VMMode,
} from "./types";
import { attachmentLimit } from "./lib/attachments";
import { extractLastFrame } from "./lib/videoFrames";

const isVideoFile = (file: File) => file.type.startsWith("video/") || /\.(mp4|m4v|mov|webm)$/i.test(file.name);

interface ConvStreamState {
  isStreaming: boolean;
  text: string;
  status: string | null;
  progress: { step: number; total_steps: number; percent: number } | null;
}

function emptySession(conversationId = "default", idleTimeoutMinutes = 15): RuntimeSessionStatus {
  return {
    conversation_id: conversationId,
    state: "STOPPED",
    session_name: null,
    gpu: null,
    active_model_id: null,
    local_port: null,
    drive_mounted: false,
    drive_auth_url: null,
    tunnel_connected: false,
    vram_used_mb: null,
    vram_total_mb: null,
    ram_used_mb: null,
    ram_total_mb: null,
    idle_timeout_minutes: idleTimeoutMinutes,
    idle_seconds_remaining: null,
    stage_message: null,
    stage_progress: null,
    last_error: null,
  };
}

const INITIAL_RUNTIME: RuntimeStatus = {
  ...emptySession("default", 15),
  sessions: {},
  active_vm_count: 0,
  max_concurrent_vms: 3,
  vm_mode: "shared_vm",
  usage: {
    balance_cu: null,
    burn_rate_cu_per_hour: null,
    active_assignments: null,
    last_checked_at: null,
    alert_triggered: false,
  },
};

export function App() {
  const { theme, toggleTheme } = useTheme();
  const [models, setModels] = useState<ModelConfig[]>([]);
  const [policy, setPolicy] = useState<RegistryPolicy | null>(null);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [runtime, setRuntime] = useState<RuntimeStatus>(INITIAL_RUNTIME);
  const [settings, setSettings] = useState<AppSettings | null>(null);

  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);

  const [attachedImages, setAttachedImages] = useState<MediaAsset[]>([]);
  const [params, setParams] = useState<Record<string, unknown>>({});

  const [streamingByConv, setStreamingByConv] = useState<Record<string, ConvStreamState>>({});
  // Generations running on the gateway (from any tab), so this tab can show them too.
  const [serverGens, setServerGens] = useState<Record<string, GenerationState>>({});

  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [driveCache, setDriveCache] = useState<DriveCacheStatus | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  // Add / Edit / Duplicate model dialog (null = closed).
  const [modelEditor, setModelEditor] = useState<{ mode: "create" | "edit"; initial: Record<string, unknown> | null } | null>(null);
  const openAddModel = () => setModelEditor({ mode: "create", initial: null });
  const refreshModels = async () => {
    const res = await api.getModels();
    setModels(res.models);
    return res.models;
  };
  const [showDriveCache, setShowDriveCache] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [showGuide, setShowGuide] = useState(false);
  const guideChecked = useRef(false);
  /** The tour points at the chat screen and the sidebar, so make sure both are showing. */
  const openGuide = () => {
    setView("chat");
    setSidebarOpen(true);
    setShowGuide(true);
  };
  const [showLogs, setShowLogs] = useState(false);
  const [showParams, setShowParams] = useState(false);
  const [view, setView] = useState<"chat" | "artifacts">("chat");

  const reportError = useCallback((err: unknown) => {
    setErrorBanner(err instanceof Error ? err.message : String(err));
  }, []);
  /** Surface failures in the banner but keep the rejection so buttons can reset their spinners. */
  const withBanner = useCallback(
    <T,>(promise: Promise<T>): Promise<T> =>
      promise.catch((err) => {
        reportError(err);
        throw err;
      }),
    [reportError],
  );

  const abortControllersRef = useRef<Record<string, AbortController>>({});
  const activeConvIdRef = useRef<string | null>(null);
  activeConvIdRef.current = activeConvId;

  const vmMode: VMMode = runtime.vm_mode ?? settings?.vm_mode ?? "shared_vm";
  const vmModeRef = useRef<VMMode>("shared_vm");
  vmModeRef.current = vmMode;

  const activeModel = models.find((m) => m.id === selectedModelId);
  const currentSession: RuntimeSessionStatus =
    vmMode === "shared_vm"
      ? runtime.sessions?.["default"] ||
        emptySession(
          "default",
          settings?.idle_timeout_minutes ?? runtime.idle_timeout_minutes,
        )
      : (activeConvId && runtime.sessions?.[activeConvId]) ||
        emptySession(
          activeConvId ?? "default",
          settings?.idle_timeout_minutes ?? runtime.idle_timeout_minutes,
        );
  const serverGen = activeConvId ? serverGens[activeConvId] : undefined;
  // Prefer this tab's own stream (smoother); fall back to the gateway's shared state.
  const currentStream: ConvStreamState | null =
    (activeConvId && streamingByConv[activeConvId]) ||
    (serverGen
      ? { isStreaming: true, text: serverGen.text, status: serverGen.status, progress: serverGen.progress }
      : null);
  const busyConversationIds = new Set([
    ...Object.keys(serverGens),
    ...Object.keys(streamingByConv).filter((id) => streamingByConv[id]?.isStreaming),
  ]);
  const isStreaming = currentStream?.isStreaming ?? false;
  const streamingText = currentStream?.text ?? "";
  const streamingStatus = currentStream?.status ?? null;
  const progressStep = currentStream?.progress ?? null;

  const loadModelsAndSettings = useCallback(async () => {
    const [mRes, sRes, rtRes, convList, logRes] = await Promise.all([
      api.getModels(),
      api.getSettings(),
      api.getRuntimeStatus(),
      api.listConversations(),
      api.getLogs(),
    ]);
    setModels(mRes.models);
    setPolicy(mRes.policy);
    if (!guideChecked.current) {
      guideChecked.current = true;
      if (mRes.models.length === 0 && !hasSeenGuide()) {
        setView("chat");
        setSidebarOpen(true);
        setShowGuide(true);
      }
    }
    setSettings(sRes);
    setRuntime(rtRes);
    setConversations(convList);
    setLogs(logRes.logs);

    const initialModel =
      sRes.default_model_id && mRes.models.some((m) => m.id === sRes.default_model_id)
        ? sRes.default_model_id
        : mRes.models[0]?.id ?? "";

    // Always open on a fresh "new chat" page; past chats stay one click away in the sidebar.
    if (initialModel) {
      setSelectedModelId(initialModel);
    }
  }, []);

  useEffect(() => {
    loadModelsAndSettings().catch((err) => setErrorBanner(String(err)));
  }, [loadModelsAndSettings]);

  // Sync default params when selected model changes
  useEffect(() => {
    const model = models.find((m) => m.id === selectedModelId);
    if (model) {
      setParams({ ...model.defaults });
    }
  }, [selectedModelId, models]);

  // Subscribe to live runtime SSE events
  useEffect(() => {
    const es = new EventSource("/api/runtime/events");
    es.addEventListener("runtime_state", (evt) => {
      try {
        const next = JSON.parse((evt as MessageEvent).data) as RuntimeStatus;
        setRuntime(next);
        const nextMode = next.vm_mode ?? vmModeRef.current;
        const activeSess =
          nextMode === "shared_vm"
            ? next.sessions?.["default"]
            : activeConvIdRef.current
              ? next.sessions?.[activeConvIdRef.current]
              : null;
        if (activeSess?.state === "ERROR" && activeSess.last_error) {
          setErrorBanner(activeSess.last_error);
        } else if (next.last_error && next.state === "ERROR") {
          setErrorBanner(next.last_error);
        }
      } catch {
        // ignore
      }
    });
    es.addEventListener("generations", (evt) => {
      try {
        const list = JSON.parse((evt as MessageEvent).data) as GenerationState[];
        setServerGens(Object.fromEntries(list.map((g) => [g.conversation_id, g])));
      } catch {
        // ignore
      }
    });
    es.addEventListener("generation", (evt) => {
      try {
        const g = JSON.parse((evt as MessageEvent).data) as GenerationState;
        setServerGens((prev) => ({ ...prev, [g.conversation_id]: g }));
      } catch {
        // ignore
      }
    });
    es.addEventListener("generation_done", (evt) => {
      try {
        const done = JSON.parse((evt as MessageEvent).data) as { conversation_id: string };
        const convId = done.conversation_id;
        setServerGens((prev) => {
          const next = { ...prev };
          delete next[convId];
          return next;
        });
        // A tab that did not start this run still needs the saved reply.
        if (activeConvIdRef.current === convId && !abortControllersRef.current[convId]) {
          api
            .getConversation(convId)
            .then((c) => {
              if (activeConvIdRef.current === convId) setMessages(c.messages ?? []);
            })
            .catch(() => {});
        }
        api.listConversations().then(setConversations).catch(() => {});
      } catch {
        // ignore
      }
    });
    es.addEventListener("usage_update", (evt) => {
      try {
        const usage = JSON.parse((evt as MessageEvent).data);
        setRuntime((prev) => ({ ...prev, usage }));
      } catch {
        // ignore
      }
    });
    es.addEventListener("worker_log", (evt) => {
      try {
        const entry = JSON.parse((evt as MessageEvent).data) as LogEntry;
        setLogs((prev) => [...prev.slice(-249), entry]);
      } catch {
        // ignore
      }
    });
    return () => {
      es.close();
    };
  }, []);

  const handleSelectConversation = async (id: string) => {
    setView("chat");
    setActiveConvId(id);
    activeConvIdRef.current = id;
    setAttachedImages([]);
    const detail = await api.getConversation(id);
    if (activeConvIdRef.current === id) {
      setMessages(detail.messages ?? []);
    }
    if (detail.model_id && models.some((m) => m.id === detail.model_id)) {
      setSelectedModelId(detail.model_id);
    }
  };

  // "New chat" opens an unsaved draft; handleSendMessage creates the conversation on the first message.
  const handleCreateConversation = async () => {
    setView("chat");
    setActiveConvId(null);
    activeConvIdRef.current = null;
    setMessages([]);
    setAttachedImages([]);
  };

  const handleSelectModel = async (modelId: string) => {
    setSelectedModelId(modelId);
    if (activeConvId) {
      const updated = await api.updateConversation(activeConvId, { model_id: modelId });
      setConversations((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
    }
    const session =
      vmMode === "shared_vm"
        ? runtime.sessions?.["default"]
        : activeConvId
          ? runtime.sessions?.[activeConvId]
          : undefined;
    if (session && session.state !== "STOPPED" && session.active_model_id !== modelId) {
      await withBanner(
        api.switchRuntime(modelId, activeConvId ?? "default", settings?.prefer_drive_cache ?? true),
      );
    }
  };

  /**
   * Models here take images, not video: keep the uploaded video (it shows in Artifacts) and
   * attach its last frame as the input, so an uploaded clip can be continued like a generated one.
   */
  const uploadVideoAsFrame = async (file: File): Promise<MediaAsset> => {
    const localUrl = URL.createObjectURL(file);
    let frame: Awaited<ReturnType<typeof extractLastFrame>> | null = null;
    let frameError: unknown = null;
    try {
      frame = await extractLastFrame(localUrl);
    } catch (err) {
      frameError = err;
    } finally {
      URL.revokeObjectURL(localUrl);
    }
    const video = await api.uploadMedia(file, frame ? { width: frame.width, height: frame.height } : undefined);
    if (!frame) {
      throw new Error(
        `Saved the video, but this browser could not decode it to grab a frame (${
          frameError instanceof Error ? frameError.message : String(frameError)
        }). H.264 MP4 works everywhere; HEVC .mov often does not.`,
      );
    }
    const frameFile = new File([frame.blob], `${file.name.replace(/\.[^.]+$/, "")}-last-frame.png`, {
      type: "image/png",
    });
    return api.uploadMedia(frameFile, undefined, { sourceVideoId: video.id });
  };

  /** For video-capable models: send the real video (dimensions read in the browser when possible). */
  const uploadVideoAsIs = async (file: File): Promise<MediaAsset> => {
    const localUrl = URL.createObjectURL(file);
    let size: { width: number; height: number } | undefined;
    try {
      const frame = await extractLastFrame(localUrl);
      size = { width: frame.width, height: frame.height };
    } catch {
      // Dimensions are optional; the model decodes the video on the VM with ffmpeg.
    } finally {
      URL.revokeObjectURL(localUrl);
    }
    return api.uploadMedia(file, size);
  };

  /** Upload images/videos (videos become their last frame unless the model watches video). */
  const uploadFilesAsAssets = async (files: FileList | File[], limit?: number): Promise<MediaAsset[]> => {
    const list = Array.from(files).slice(0, limit ?? Infinity);
    const out: MediaAsset[] = [];
    for (const file of list) {
      try {
        if (isVideoFile(file) && activeModel?.capabilities.supports_video_in) {
          out.push(await uploadVideoAsIs(file));
        } else {
          out.push(isVideoFile(file) ? await uploadVideoAsFrame(file) : await api.uploadMedia(file));
        }
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : String(err));
      }
    }
    return out;
  };

  const handleUploadFiles = async (files: FileList | File[]) => {
    const max = activeModel ? attachmentLimit(activeModel) : 4;
    const assets = await uploadFilesAsAssets(files, Math.max(0, max - attachedImages.length));
    if (assets.length) setAttachedImages((prev) => [...prev, ...assets]);
  };

  const handleSendMessage = async (
    text: string,
    opts?: { editMessageId?: string; media?: MediaAsset[] },
  ) => {
    const modelId = selectedModelId || models[0]?.id;
    if (!modelId) return;
    setErrorBanner(null);
    const editMessageId = opts?.editMessageId ?? null;
    const outgoingMedia = opts?.media ?? attachedImages;

    let convId = activeConvId;
    if (!convId) {
      const created = await api.createConversation(modelId);
      convId = created.id;
      activeConvIdRef.current = convId;
      setActiveConvId(convId);
      setConversations((prev) => [created, ...prev]);
    }

    const tempUserMsg: Message = {
      id: `tmp_${Date.now()}`,
      conversation_id: convId,
      role: "user",
      model_id: modelId,
      content: text,
      params,
      metrics: {},
      media: outgoingMedia,
      created_at: new Date().toISOString(),
    };
    const mediaIds = outgoingMedia.map((m) => m.id);
    setMessages((prev) => {
      if (!editMessageId) return [...prev, tempUserMsg];
      // Optimistically drop the edited message and everything after it.
      const idx = prev.findIndex((m) => m.id === editMessageId);
      return [...(idx === -1 ? prev : prev.slice(0, idx)), tempUserMsg];
    });
    if (!opts?.media) setAttachedImages([]);
    setStreamingByConv((prev) => ({
      ...prev,
      [convId]: {
        isStreaming: true,
        text: "",
        status: "Preparing request...",
        progress: null,
      },
    }));

    const ac = new AbortController();
    abortControllersRef.current[convId] = ac;

    try {
      await sendMessageStream(
        convId,
        {
          model_id: modelId,
          content: text,
          input_media_ids: mediaIds,
          params,
          use_drive_cache: settings?.prefer_drive_cache ?? true,
          edit_message_id: editMessageId,
        },
        {
          onStatus: (d) =>
            setStreamingByConv((prev) => ({
              ...prev,
              [convId]: {
                ...(prev[convId] ?? { isStreaming: true, text: "", status: null, progress: null }),
                isStreaming: true,
                status: d.message,
              },
            })),
          onProgress: (d) =>
            setStreamingByConv((prev) => ({
              ...prev,
              [convId]: {
                ...(prev[convId] ?? { isStreaming: true, text: "", status: null, progress: null }),
                isStreaming: true,
                progress: d,
              },
            })),
          onToken: (d) =>
            setStreamingByConv((prev) => {
              const cur = prev[convId] ?? { isStreaming: true, text: "", status: null, progress: null };
              return {
                ...prev,
                [convId]: {
                  ...cur,
                  isStreaming: true,
                  status: null,
                  text: cur.text + d.text,
                },
              };
            }),
          onError: (d) => setErrorBanner(d.message),
        },
        ac.signal,
      );
      const refreshed = await api.getConversation(convId);
      if (activeConvIdRef.current === convId) {
        setMessages(refreshed.messages ?? []);
      }
      const convList = await api.listConversations();
      setConversations(convList);
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setErrorBanner(err instanceof Error ? err.message : String(err));
      }
      // Re-sync with the server so a failed edit never leaves a stale optimistic thread.
      if (editMessageId) {
        api
          .getConversation(convId)
          .then((c) => {
            if (activeConvIdRef.current === convId) setMessages(c.messages ?? []);
          })
          .catch(() => {});
      }
    } finally {
      setStreamingByConv((prev) => {
        const next = { ...prev };
        delete next[convId];
        return next;
      });
      delete abortControllersRef.current[convId];
    }
  };

  const handleEditAndRerun = (messageId: string, text: string, media: MediaAsset[]) => {
    void handleSendMessage(text, { editMessageId: messageId, media });
  };

  const handleRegenerate = (assistantMessageId: string) => {
    const idx = messages.findIndex((m) => m.id === assistantMessageId);
    const userMsg = messages
      .slice(0, Math.max(0, idx))
      .reverse()
      .find((m) => m.role === "user");
    if (!userMsg) {
      setErrorBanner("Could not find the prompt for this reply to regenerate.");
      return;
    }
    handleEditAndRerun(userMsg.id, userMsg.content, userMsg.media);
  };

  const [composerDraft, setComposerDraft] = useState<{ text: string; nonce: number } | null>(null);

  const handleContinueFromLastFrame = async (video: MediaAsset, prompt: string) => {
    try {
      const { blob } = await extractLastFrame(video.url);
      const file = new File([blob], `${video.id}-last-frame.png`, { type: "image/png" });
      const frame = await api.uploadMedia(file, undefined, { sourceVideoId: video.id });
      setAttachedImages([frame]);
      setComposerDraft({ text: prompt, nonce: Date.now() });
    } catch (err) {
      setErrorBanner(
        `Could not grab the last frame: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  };

  const handleUseArtifactAsInput = (artifact: Artifact) => {
    setAttachedImages((prev) => {
      if (prev.some((a) => a.id === artifact.id)) return prev;
      const max = activeModel?.capabilities.max_images_in ?? 4;
      if (prev.length >= max) {
        setErrorBanner(`This model accepts at most ${max} input image(s).`);
        return prev;
      }
      const asset: MediaAsset = {
        id: artifact.id,
        role: "input",
        mime_type: artifact.mime_type,
        url: artifact.url,
        width: artifact.width,
        height: artifact.height,
        size_bytes: artifact.size_bytes,
        created_at: artifact.created_at,
      };
      return [...prev, asset];
    });
    setView("chat");
  };

  const handleCancel = async () => {
    if (!activeConvId) return;
    abortControllersRef.current[activeConvId]?.abort();
    await api.cancelGeneration(activeConvId).catch(() => {});
  };

  const handleStartGpu = async () => {
    const modelId = selectedModelId || models[0]?.id;
    if (!modelId) return;
    let convId = activeConvId;
    if (!convId && vmModeRef.current === "multi_vm") {
      // A dedicated VM must belong to a saved conversation.
      const created = await api.createConversation(modelId);
      convId = created.id;
      activeConvIdRef.current = convId;
      setActiveConvId(convId);
      setConversations((prev) => [created, ...prev]);
    }
    // Shared mode: the single VM is keyed "default", so a draft chat needs no conversation yet.
    await withBanner(
      api.startRuntime(modelId, convId ?? "default", settings?.prefer_drive_cache ?? true),
    );
  };

  const handleStopAllGpus = () => withBanner(api.stopRuntime(null, true));

  const driveAuthSession = Object.values(runtime.sessions ?? {}).find(
    (s) => s.state === "AWAITING_DRIVE_AUTH",
  );
  const driveAuthConvTitle = driveAuthSession
    ? conversations.find((c) => c.id === driveAuthSession.conversation_id)?.title ??
      driveAuthSession.conversation_id
    : null;

  return (
    <div className="flex h-screen bg-white text-zinc-900 dark:bg-chatdark-bg dark:text-zinc-100">
      <Sidebar
        open={sidebarOpen}
        conversations={conversations}
        activeConversationId={activeConvId}
        busyConversationIds={busyConversationIds}
        models={models}
        sessions={runtime.sessions ?? {}}
        activeVmCount={runtime.active_vm_count ?? 0}
        vmMode={vmMode}
        usage={runtime.usage}
        theme={theme}
        showLogs={showLogs}
        artifactsOpen={view === "artifacts"}
        onOpenArtifacts={() => setView("artifacts")}
        onToggleSidebar={() => setSidebarOpen((v) => !v)}
        onToggleTheme={toggleTheme}
        onSelect={handleSelectConversation}
        onCreate={handleCreateConversation}
        onRename={async (id, title) => {
          const updated = await withBanner(api.updateConversation(id, { title }));
          setConversations((prev) => prev.map((c) => (c.id === id ? updated : c)));
        }}
        onDelete={async (id) => {
          abortControllersRef.current[id]?.abort();
          delete abortControllersRef.current[id];
          await withBanner(api.deleteConversation(id));
          setConversations((prev) => prev.filter((c) => c.id !== id));
          setStreamingByConv((prev) => {
            const next = { ...prev };
            delete next[id];
            return next;
          });
          if (activeConvId === id) {
            activeConvIdRef.current = null;
            setActiveConvId(null);
            setMessages([]);
          }
        }}
        onStopSession={(id) => withBanner(api.stopRuntime(id, false))}
        onStopAllGpus={handleStopAllGpus}
        onRefreshUsage={() =>
          withBanner(api.refreshUsage()).then((usage) =>
            setRuntime((prev) => ({ ...prev, usage })),
          )
        }
        onOpenDriveCache={() => {
          setShowDriveCache(true);
          api.getDriveCache().then(setDriveCache).catch(() => {});
        }}
        onToggleLogs={() => setShowLogs((v) => !v)}
        onOpenSettings={() => setShowSettings(true)}
        onOpenGuide={openGuide}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        {view === "artifacts" ? (
          <>
            {errorBanner && (
              <div className="flex items-center justify-between border-b border-rose-500/30 bg-rose-50 px-4 py-2 text-xs text-rose-700 dark:bg-rose-500/15 dark:text-rose-200">
                <div className="flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4 shrink-0 text-rose-500 dark:text-rose-400" />
                  <span>{errorBanner}</span>
                </div>
                <button type="button" onClick={() => setErrorBanner(null)}>
                  <X className="h-4 w-4" />
                </button>
              </div>
            )}
            <ArtifactsPage
              models={models}
              onBack={() => setView("chat")}
              onOpenConversation={(id) => void handleSelectConversation(id)}
              onUseAsInput={handleUseArtifactAsInput}
              onError={reportError}
            />
          </>
        ) : (
        <>
        <RuntimeBar
          session={currentSession}
          activeVmCount={runtime.active_vm_count ?? 0}
          vmMode={vmMode}
          models={models}
          selectedModelId={selectedModelId}
          sidebarOpen={sidebarOpen}
          showParams={showParams}
          theme={theme}
          onToggleSidebar={() => setSidebarOpen((v) => !v)}
          onCreateConversation={handleCreateConversation}
          onSelectModel={handleSelectModel}
          onStartGpu={handleStartGpu}
          onStopGpu={async () => {
            const targetConv = vmMode === "shared_vm" ? "default" : activeConvId;
            if (!targetConv) return;
            await withBanner(api.stopRuntime(targetConv, false));
          }}
          onStopAllGpus={handleStopAllGpus}
          onOpenAddModel={openAddModel}
          onEditModel={(m) => setModelEditor({ mode: "edit", initial: m as unknown as Record<string, unknown> })}
          onDuplicateModel={(m) =>
            setModelEditor({
              mode: "create",
              initial: { ...(m as unknown as Record<string, unknown>), id: `${m.id}-copy`, name: `${m.name} (copy)` },
            })
          }
          onExportModel={(m) =>
            withBanner(
              api.exportModel(m.id).then((text) => {
                const url = URL.createObjectURL(new Blob([text], { type: "application/x-yaml" }));
                const a = document.createElement("a");
                a.href = url;
                a.download = `${m.id}.yaml`;
                a.click();
                URL.revokeObjectURL(url);
              }),
            )
          }
          onDeleteModel={async (m) => {
            if (!window.confirm(`Delete "${m.name}" from your models? Downloaded files in Drive stay until you clear the cache.`)) return;
            await withBanner(api.deleteModel(m.id));
            const remaining = await refreshModels();
            if (selectedModelId === m.id) setSelectedModelId(remaining[0]?.id ?? "");
          }}
          onToggleParams={() => setShowParams((v) => !v)}
          onToggleTheme={toggleTheme}
        />

        {errorBanner && (
          <div className="flex items-center justify-between border-b border-rose-500/30 bg-rose-50 px-4 py-2 text-xs text-rose-700 dark:bg-rose-500/15 dark:text-rose-200">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0 text-rose-500 dark:text-rose-400" />
              <span>{errorBanner}</span>
            </div>
            <button type="button" onClick={() => setErrorBanner(null)}>
              <X className="h-4 w-4" />
            </button>
          </div>
        )}

        <div className="flex min-h-0 flex-1">
          <main className="flex min-w-0 flex-1 flex-col">
            <ChatThread
              onAddModel={openAddModel}
              onOpenGuide={openGuide}
              messages={messages}
              activeModel={activeModel}
              streamingText={streamingText}
              streamingStatus={streamingStatus}
              progressStep={progressStep}
              isStreaming={isStreaming}
              models={models}
              onQuickSelectModel={(id) => void handleSelectModel(id).catch(() => {})}
              onEditAndRerun={handleEditAndRerun}
              onRegenerate={handleRegenerate}
              onContinueFromLastFrame={handleContinueFromLastFrame}
              onUploadFiles={uploadFilesAsAssets}
              onUseImageAsInput={(asset) => {
                setAttachedImages((prev) => {
                  if (prev.some((a) => a.id === asset.id)) return prev;
                  return [...prev, { ...asset, role: "input" }];
                });
              }}
            />

            <Composer
              activeModel={activeModel}
              attachedImages={attachedImages}
              params={params}
              idleTimeoutMinutes={
                settings?.idle_timeout_minutes ?? currentSession.idle_timeout_minutes
              }
              onUploadFiles={handleUploadFiles}
              onRemoveImage={(id) =>
                setAttachedImages((prev) => prev.filter((a) => a.id !== id))
              }
              onSend={(text) => void handleSendMessage(text)}
              onCancel={handleCancel}
              onOpenParams={() => setShowParams((v) => !v)}
              isStreaming={isStreaming}
              draft={composerDraft}
            />

            <LogsDrawer
              open={showLogs}
              logs={logs}
              onClose={() => setShowLogs(false)}
            />
          </main>

          {showParams && (
            <ParamsDrawer
              model={activeModel}
              params={params}
              onChange={setParams}
              onReset={() => activeModel && setParams({ ...activeModel.defaults })}
              onClose={() => setShowParams(false)}
              onSaveDefaults={async () => {
                if (!activeModel) return;
                const updated = await withBanner(api.setModelDefaults(activeModel.id, params));
                setModels((prev) => prev.map((m) => (m.id === updated.id ? updated : m)));
              }}
              onRestoreFactoryDefaults={async () => {
                if (!activeModel) return;
                const updated = await withBanner(api.resetModelDefaults(activeModel.id));
                setModels((prev) => prev.map((m) => (m.id === updated.id ? updated : m)));
                setParams({ ...updated.defaults });
              }}
            />
          )}
        </div>
        </>
        )}
      </div>

      <DriveAuthModal
        open={Boolean(driveAuthSession)}
        authUrl={driveAuthSession?.drive_auth_url ?? null}
        conversationTitle={driveAuthConvTitle}
        onContinue={() =>
          driveAuthSession &&
          withBanner(api.completeDriveAuth(driveAuthSession.conversation_id, false))
        }
        onSkip={() =>
          driveAuthSession &&
          withBanner(api.completeDriveAuth(driveAuthSession.conversation_id, true))
        }
      />

      <ProductTour
        open={showGuide}
        hasModels={models.length > 0}
        onClose={() => setShowGuide(false)}
        onAddModel={openAddModel}
      />

      <ModelEditor
        open={modelEditor !== null}
        mode={modelEditor?.mode ?? "create"}
        initial={modelEditor?.initial ?? null}
        policy={policy}
        onClose={() => setModelEditor(null)}
        onSaved={async (saved) => {
          await refreshModels();
          setSelectedModelId(saved.id);
        }}
      />

      <DriveCacheModal
        open={showDriveCache}
        cache={driveCache}
        activeModelId={currentSession.active_model_id}
        onClose={() => setShowDriveCache(false)}
        onRefresh={() => withBanner(api.getDriveCache()).then(setDriveCache)}
        onDeleteModel={async (modelId) => {
          await withBanner(api.deleteDriveCacheModel(modelId));
          const refreshed = await api.getDriveCache();
          setDriveCache(refreshed);
        }}
      />

      <SettingsModal
        open={showSettings}
        settings={settings}
        models={models}
        onClose={() => setShowSettings(false)}
        onSave={async (patch) => {
          const updated = await api.patchSettings(patch);
          setSettings(updated);
        }}
      />
    </div>
  );
}

export default App;
