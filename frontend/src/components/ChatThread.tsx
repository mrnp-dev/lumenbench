import {
  ArrowDown,
  ArrowRightCircle,
  AudioLines,
  Check,
  Copy,
  Download,
  FastForward,
  Image as ImageIcon,
  ImagePlus,
  Loader2,
  Pencil,
  RotateCcw,
  Sparkles,
  X,
} from "lucide-react";
import { Children, isValidElement, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { prettyTask, taskIdOf, useCategories } from "../lib/categories";
import type { MediaAsset, Message, ModelConfig } from "../types";
import { VideoFrameBadge } from "./VideoFrameBadge";
import { isAudioMime, isVideoMime, mediaExt } from "../types";
import { attachmentLimit, inputNeeds } from "../lib/attachments";

async function copyToClipboard(text: string): Promise<void> {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(text);
    return;
  }
  // Fallback for non-secure origins (e.g. the UI opened via a LAN IP over http).
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  document.execCommand("copy");
  ta.remove();
}

/** Fenced code block with a header showing the language and a Copy button. */
function CodeBlock({ children, ...props }: React.ComponentPropsWithoutRef<"pre">) {
  const preRef = useRef<HTMLPreElement | null>(null);
  const [copied, setCopied] = useState(false);
  const first = Children.toArray(children)[0];
  const className = isValidElement<{ className?: string }>(first) ? first.props.className ?? "" : "";
  const lang = /language-([\w+-]+)/.exec(className)?.[1];

  const copy = async () => {
    const text = (preRef.current?.innerText ?? "").replace(/\n$/, "");
    try {
      await copyToClipboard(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // clipboard blocked; nothing else to do
    }
  };

  return (
    <div className="code-block">
      <div className="code-block-header">
        <span>{lang ?? "text"}</span>
        <button type="button" onClick={() => void copy()} title="Copy to clipboard">
          {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre ref={preRef} {...props}>
        {children}
      </pre>
    </div>
  );
}

// react-markdown passes its AST `node`; keep it off the DOM element.
const markdownComponents: Components = {
  pre: ({ node: _node, ...props }) => <CodeBlock {...props} />,
};

interface ChatThreadProps {
  messages: Message[];
  activeModel: ModelConfig | undefined;
  streamingText: string;
  streamingStatus: string | null;
  progressStep: { step: number; total_steps: number; percent: number } | null;
  isStreaming: boolean;
  onUseImageAsInput: (asset: MediaAsset) => void;
  onQuickSelectModel: (modelId: string) => void;
  onEditAndRerun: (messageId: string, text: string, media: MediaAsset[]) => void;
  onRegenerate: (assistantMessageId: string) => void;
  /** Start a new clip from a generated video's last frame, pre-filled with its prompt. */
  onContinueFromLastFrame?: (video: MediaAsset, prompt: string) => Promise<void>;
  /** Opens the Add model dialog (shown on the first-run screen when there are no models). */
  onAddModel?: () => void;
  /** Opens the Get started guide (linked from the first-run screen). */
  onOpenGuide?: () => void;
  /** Upload images/videos for the inline editor; returns input assets (videos become frames). */
  onUploadFiles?: (files: File[], limit?: number) => Promise<MediaAsset[]>;
  models: ModelConfig[];
}

interface EditBoxProps {
  initialText: string;
  initialMedia: MediaAsset[];
  requiresImage: boolean;
  /** Max attachments for the active model; 0 hides the attach button. */
  maxMedia: number;
  onUploadFiles?: (files: File[], limit?: number) => Promise<MediaAsset[]>;
  onCancel: () => void;
  onSubmit: (text: string, media: MediaAsset[]) => void;
}

function EditBox({
  initialText,
  initialMedia,
  requiresImage,
  maxMedia,
  onUploadFiles,
  onCancel,
  onSubmit,
}: EditBoxProps) {
  const [text, setText] = useState(initialText);
  const [media, setMedia] = useState<MediaAsset[]>(initialMedia);
  const [uploading, setUploading] = useState(0);
  const [dragging, setDragging] = useState(false);
  const ref = useRef<HTMLTextAreaElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const canAttach = Boolean(onUploadFiles) && maxMedia > 0;
  const room = Math.max(0, maxMedia - media.length);

  const attach = async (files: File[]) => {
    if (!onUploadFiles || !files.length || room === 0) return;
    const batch = files.slice(0, room);
    setUploading((n) => n + batch.length);
    try {
      const assets = await onUploadFiles(batch, room);
      setMedia((prev) => [...prev, ...assets].slice(0, maxMedia));
    } finally {
      setUploading((n) => Math.max(0, n - batch.length));
    }
  };

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 420)}px`;
  }, [text]);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
  }, []);

  const missingImage = requiresImage && media.length === 0;
  const canSubmit = (text.trim().length > 0 || media.length > 0) && !missingImage && uploading === 0;

  return (
    <div
      onDragOver={(e) => {
        if (!canAttach) return;
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        setDragging(false);
        if (!canAttach || !e.dataTransfer.files.length) return;
        e.preventDefault();
        void attach(Array.from(e.dataTransfer.files));
      }}
      className={`w-full max-w-[82%] rounded-3xl border bg-zinc-50 px-4 py-3 dark:bg-chatdark-elevated ${
        dragging ? "border-zinc-500 dark:border-zinc-300" : "border-zinc-300 dark:border-zinc-600"
      }`}
    >
      {media.length > 0 && (
        <div className="mb-2.5 flex flex-wrap gap-2">
          {media.map((asset) => (
            <div
              key={asset.id}
              className="group relative h-16 w-16 overflow-hidden rounded-xl border border-zinc-200 dark:border-zinc-700"
            >
              {isAudioMime(asset.mime_type) ? (
                <div className="flex h-full w-full flex-col items-center justify-center gap-0.5 text-zinc-500 dark:text-zinc-400" title="Audio file">
                  <AudioLines className="h-5 w-5" />
                  <span className="text-[10px]">Audio</span>
                </div>
              ) : isVideoMime(asset.mime_type) ? (
                <>
                  <video src={`${asset.url}#t=0.1`} muted playsInline preload="metadata" className="h-full w-full object-cover" />
                  <VideoFrameBadge compact variant="video" />
                </>
              ) : (
                <>
                  <img src={asset.url} alt="attachment" className="h-full w-full object-cover" />
                  {asset.source_video_id && <VideoFrameBadge compact />}
                </>
              )}
              <button
                type="button"
                title="Remove image from this prompt"
                onClick={() => setMedia((prev) => prev.filter((m) => m.id !== asset.id))}
                className="absolute right-1 top-1 rounded-full bg-black/75 p-0.5 text-white opacity-0 transition focus:opacity-100 group-hover:opacity-100"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          ))}
        </div>
      )}
      <textarea
        ref={ref}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onPaste={(e) => {
          if (!canAttach) return;
          const files = Array.from(e.clipboardData.items)
            .filter((it) => it.kind === "file")
            .map((it) => it.getAsFile())
            .filter((f): f is File => f !== null);
          if (files.length) {
            e.preventDefault();
            void attach(files);
          }
        }}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            e.preventDefault();
            onCancel();
          } else if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && canSubmit) {
            e.preventDefault();
            onSubmit(text, media);
          }
        }}
        className="w-full resize-none overflow-y-auto bg-transparent text-[15px] leading-relaxed text-zinc-900 outline-none dark:text-zinc-100"
      />
      <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
        {canAttach && (
          <>
            <input
              ref={fileRef}
              type="file"
              accept="image/png,image/jpeg,image/webp,video/mp4,video/webm,video/quicktime"
              multiple
              className="hidden"
              onChange={(e) => {
                const files = e.target.files ? Array.from(e.target.files) : [];
                e.target.value = "";
                void attach(files);
              }}
            />
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              disabled={room === 0 || uploading > 0}
              title={room === 0 ? `This model takes up to ${maxMedia} input(s)` : "Attach image or video"}
              className="inline-flex items-center gap-1 rounded-full border border-zinc-300 px-2.5 py-1 text-xs text-zinc-700 transition hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-600 dark:text-zinc-200 dark:hover:bg-zinc-700"
            >
              {uploading > 0 ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ImagePlus className="h-3.5 w-3.5" />}
              {uploading > 0 ? "Uploading..." : "Attach"}
            </button>
          </>
        )}
        <span className="text-[11px] text-zinc-500 dark:text-zinc-400">
          {missingImage
            ? "This model needs at least one input image."
            : "Re-runs with current parameters and replaces this reply and everything after it."}
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onCancel}
            className="rounded-full border border-zinc-300 px-3 py-1 text-xs font-medium text-zinc-700 transition hover:bg-zinc-100 dark:border-zinc-600 dark:text-zinc-200 dark:hover:bg-zinc-700"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={!canSubmit}
            onClick={() => onSubmit(text, media)}
            title="Ctrl+Enter"
            className="rounded-full bg-zinc-900 px-3 py-1 text-xs font-semibold text-white transition hover:bg-zinc-700 disabled:opacity-40 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
          >
            Save &amp; rerun
          </button>
        </div>
      </div>
    </div>
  );
}

export function ChatThread({
  messages,
  activeModel,
  streamingText,
  streamingStatus,
  progressStep,
  isStreaming,
  onUseImageAsInput,
  onQuickSelectModel,
  onEditAndRerun,
  onRegenerate,
  onContinueFromLastFrame,
  onUploadFiles,
  onAddModel,
  onOpenGuide,
  models,
}: ChatThreadProps) {
  const categories = useCategories();
  const [continuingId, setContinuingId] = useState<string | null>(null);
  const promptBefore = (messageId: string) => {
    const idx = messages.findIndex((m) => m.id === messageId);
    return (
      messages
        .slice(0, Math.max(0, idx))
        .reverse()
        .find((m) => m.role === "user")?.content ?? ""
    );
  };
  const continueFrom = async (asset: MediaAsset, messageId: string) => {
    if (!onContinueFromLastFrame || continuingId) return;
    setContinuingId(asset.id);
    try {
      await onContinueFromLastFrame(asset, promptBefore(messageId));
    } finally {
      setContinuingId(null);
    }
  };
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [lightboxVideo, setLightboxVideo] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const requiresImage = inputNeeds(activeModel, categories).required.length > 0;
  const isPersisted = (id: string) => !id.startsWith("tmp_");
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [showJump, setShowJump] = useState(false);

  // Show the jump button once the latest message is more than ~a screen away.
  const updateJump = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const fromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setShowJump(fromBottom > Math.max(240, el.clientHeight * 0.5));
  }, []);

  useEffect(() => {
    updateJump();
  }, [messages, streamingText, isStreaming, updateJump]);

  const jumpToBottom = () => {
    const el = scrollRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  };

  const copyText = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
    <div ref={scrollRef} onScroll={updateJump} className="flex-1 overflow-y-auto px-4 py-6">
      <div className="mx-auto max-w-3xl space-y-6">
        {messages.length === 0 && !isStreaming && models.length === 0 ? (
          <div className="flex min-h-[55vh] flex-col items-center justify-center px-2 text-center">
            <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-full bg-zinc-900 text-white shadow-sm dark:bg-white dark:text-zinc-900">
              <Sparkles className="h-5 w-5" />
            </div>
            <h1 className="text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100 sm:text-3xl">
              Add your first model
            </h1>
            <p className="mt-2 max-w-md text-sm text-zinc-500 dark:text-zinc-400">
              Lumen Bench doesn&apos;t ship with any models. Pick one from Hugging Face or a template and it runs on
              your own Google Colab GPU; nothing is billed until you send a message or boot it.
            </p>
            <div className="mt-6 flex flex-wrap items-center justify-center gap-2">
              {onAddModel && (
                <button
                  type="button"
                  onClick={onAddModel}
                  className="rounded-full bg-zinc-900 px-5 py-2 text-sm font-semibold text-white transition hover:bg-zinc-700 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
                >
                  Add a model
                </button>
              )}
              {onOpenGuide && (
                <button
                  type="button"
                  onClick={onOpenGuide}
                  className="rounded-full border border-zinc-300 px-5 py-2 text-sm font-medium text-zinc-700 transition hover:bg-zinc-100 dark:border-zinc-600 dark:text-zinc-200 dark:hover:bg-zinc-800"
                >
                  How it works
                </button>
              )}
            </div>
            <ul className="mt-6 max-w-md space-y-1.5 text-left text-xs text-zinc-500 dark:text-zinc-400">
              <li>
                <span className="font-medium text-zinc-700 dark:text-zinc-300">In the app:</span> use Add a model above.
              </li>
              <li>
                <span className="font-medium text-zinc-700 dark:text-zinc-300">With your AI agent:</span> connect the
                Lumen Bench MCP server (run <code>lumenbench mcp-config</code>) and ask it to add a model.
              </li>
              <li>
                <span className="font-medium text-zinc-700 dark:text-zinc-300">By hand:</span> edit{" "}
                <code>data/registry.yaml</code> (see <code>docs/ADDING_MODELS.md</code>).
              </li>
            </ul>
          </div>
        ) : messages.length === 0 && !isStreaming ? (
          <div className="flex min-h-[55vh] flex-col items-center justify-center px-2 text-center">
            <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-full bg-zinc-900 text-white shadow-sm dark:bg-white dark:text-zinc-900">
              <Sparkles className="h-5 w-5" />
            </div>

            <h1 className="text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100 sm:text-3xl">
              What can I help you create?
            </h1>
            <p className="mt-2 max-w-md text-sm text-zinc-500 dark:text-zinc-400">
              Powered privately by your Google Colab GPU. Zero compute units are used until you send a message or boot a model.
            </p>

            <div className="mt-7 grid w-full max-w-xl gap-3 text-left sm:grid-cols-2">
              {models.map((m) => {
                const active = activeModel?.id === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => onQuickSelectModel(m.id)}
                    className={`rounded-2xl border p-4 transition ${
                      active
                        ? "border-zinc-900 bg-zinc-50 shadow-sm dark:border-zinc-400 dark:bg-chatdark-elevated"
                        : "border-zinc-200 bg-white hover:border-zinc-300 hover:bg-zinc-50/70 dark:border-zinc-800 dark:bg-chatdark-sidebar/70 dark:hover:border-zinc-700"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                        {m.name}
                      </span>
                      <span className="rounded-md bg-zinc-100 px-1.5 py-0.5 font-mono text-[11px] text-zinc-600 dark:bg-zinc-800 dark:text-zinc-300">
                        {m.gpu}
                      </span>
                    </div>
                    <p className="mt-1.5 line-clamp-2 text-xs text-zinc-500 dark:text-zinc-400">
                      {m.description || m.source.repo_id}
                    </p>
                    <div className="mt-2 flex flex-wrap gap-1 text-[10px] text-zinc-500 dark:text-zinc-400 [&>span]:whitespace-nowrap">
                      <span className="rounded bg-zinc-100 px-1.5 py-0.5 dark:bg-zinc-800">
                        {prettyTask(taskIdOf(m), categories)}
                      </span>
                      {(m.tags ?? []).slice(0, 3).map((t) => (
                        <span key={t} className="rounded-full border border-zinc-200 px-1.5 py-0.5 dark:border-zinc-700">
                          {t}
                        </span>
                      ))}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        ) : (
          messages.map((msg) => {
            const isUser = msg.role === "user";

            if (isUser && editingId === msg.id) {
              return (
                <div key={msg.id} className="flex flex-col items-end">
                  <EditBox
                    initialText={msg.content}
                    initialMedia={msg.media}
                    requiresImage={requiresImage}
                    maxMedia={attachmentLimit(activeModel)}
                    onUploadFiles={onUploadFiles}
                    onCancel={() => setEditingId(null)}
                    onSubmit={(text, media) => {
                      setEditingId(null);
                      onEditAndRerun(msg.id, text, media);
                    }}
                  />
                </div>
              );
            }

            if (isUser) {
              const canEdit = !isStreaming && isPersisted(msg.id);
              return (
                <div key={msg.id} className="group flex flex-col items-end">
                  <div className="max-w-[82%] rounded-3xl bg-zinc-100 px-4 py-3 text-zinc-900 dark:bg-chatdark-elevated dark:text-zinc-100">
                    {msg.media.length > 0 && (
                      <div className="mb-2.5 flex flex-wrap gap-2">
                        {msg.media.map((asset) =>
                          isAudioMime(asset.mime_type) ? (
                            <audio key={asset.id} src={asset.url} controls preload="metadata" className="h-10 max-w-full" />
                          ) : (
                          <button
                            key={asset.id}
                            type="button"
                            title={
                              isVideoMime(asset.mime_type)
                                ? "Play video"
                                : asset.source_video_id
                                  ? "Play the original video"
                                  : "View image"
                            }
                            onClick={() => {
                              const isVid = isVideoMime(asset.mime_type);
                              setLightboxVideo(isVid || Boolean(asset.source_video_id));
                              setLightboxUrl(
                                !isVid && asset.source_video_id ? `/api/media/${asset.source_video_id}` : asset.url,
                              );
                            }}
                            className="relative overflow-hidden rounded-2xl border border-zinc-200 transition hover:opacity-95 dark:border-zinc-700"
                          >
                            {isVideoMime(asset.mime_type) ? (
                              <>
                                <video
                                  src={`${asset.url}#t=0.1`}
                                  muted
                                  playsInline
                                  preload="metadata"
                                  className="block max-h-56 bg-black object-contain"
                                />
                                <VideoFrameBadge variant="video" />
                              </>
                            ) : (
                              <>
                                <img src={asset.url} alt="User attachment" className="block max-h-56 object-contain" />
                                {asset.source_video_id && <VideoFrameBadge />}
                              </>
                            )}
                          </button>
                          ),
                        )}
                      </div>
                    )}
                    {msg.content && (
                      <div className="whitespace-pre-wrap text-[15px] leading-relaxed">
                        {msg.content}
                      </div>
                    )}
                  </div>
                  <div className="mt-1 flex items-center gap-0.5 text-[11px] text-zinc-400 opacity-0 transition focus-within:opacity-100 group-hover:opacity-100 dark:text-zinc-500">
                    {msg.content && (
                      <button
                        type="button"
                        onClick={() => copyText(msg.id, msg.content)}
                        title="Copy prompt"
                        className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 transition hover:bg-zinc-100 hover:text-zinc-700 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-200"
                      >
                        {copiedId === msg.id ? (
                          <Check className="h-3 w-3 text-emerald-500" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={!canEdit}
                      onClick={() => setEditingId(msg.id)}
                      title={canEdit ? "Edit prompt & rerun" : "Wait for the current generation to finish"}
                      className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 transition hover:bg-zinc-100 hover:text-zinc-700 disabled:cursor-not-allowed disabled:opacity-40 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-200"
                    >
                      <Pencil className="h-3 w-3" /> Edit
                    </button>
                  </div>
                </div>
              );
            }

            return (
              <div key={msg.id} className="flex items-start gap-3.5">
                <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-zinc-200 bg-white text-zinc-800 dark:border-zinc-700 dark:bg-chatdark-elevated dark:text-zinc-100">
                  <Sparkles className="h-3.5 w-3.5" />
                </div>

                <div className="min-w-0 flex-1 space-y-2.5 pt-0.5">
                  {msg.media.length > 0 && (
                    <div className="flex flex-wrap gap-3">
                      {msg.media.map((asset) => (
                        <div
                          key={asset.id}
                          className="overflow-hidden rounded-2xl border border-zinc-200 bg-zinc-50 dark:border-zinc-700/80 dark:bg-chatdark-sidebar"
                        >
                          {isAudioMime(asset.mime_type) ? (
                            <audio src={asset.url} controls preload="metadata" className="m-3 block w-72 max-w-full" />
                          ) : isVideoMime(asset.mime_type) ? (
                            <video
                              src={asset.url}
                              controls
                              loop
                              playsInline
                              preload="metadata"
                              className="max-h-80 max-w-full bg-black object-contain"
                            />
                          ) : (
                            <img
                              src={asset.url}
                              alt="Generated output"
                              onClick={() => {
                                setLightboxVideo(false);
                                setLightboxUrl(asset.url);
                              }}
                              className="max-h-80 cursor-pointer object-contain transition hover:opacity-95"
                            />
                          )}
                          <div className="flex items-center justify-between gap-2 border-t border-zinc-200 px-3 py-2 text-xs dark:border-zinc-800">
                            <span className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
                              {isAudioMime(asset.mime_type)
                                ? "audio"
                                : asset.width && asset.height
                                  ? `${asset.width}×${asset.height}`
                                  : "image"}
                              {isVideoMime(asset.mime_type) ? " • video" : ""}
                            </span>
                            <div className="flex items-center gap-1.5">
                              {asset.role === "output" && isVideoMime(asset.mime_type) && onContinueFromLastFrame && (
                                <button
                                  type="button"
                                  onClick={() => void continueFrom(asset, msg.id)}
                                  disabled={continuingId !== null || isStreaming}
                                  title="Use this video's last frame as the start image for the next clip"
                                  className="inline-flex items-center gap-1 rounded-full bg-zinc-900 px-2.5 py-1 text-[11px] font-medium text-white transition hover:bg-zinc-700 disabled:opacity-60 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
                                >
                                  {continuingId === asset.id ? (
                                    <Loader2 className="h-3 w-3 animate-spin" />
                                  ) : (
                                    <FastForward className="h-3 w-3" />
                                  )}
                                  {continuingId === asset.id ? "Grabbing last frame..." : "Continue from last frame"}
                                </button>
                              )}
                              {asset.role === "output" && !isVideoMime(asset.mime_type) && !isAudioMime(asset.mime_type) && (
                                <button
                                  type="button"
                                  onClick={() => onUseImageAsInput(asset)}
                                  className="inline-flex items-center gap-1 rounded-full bg-zinc-900 px-2.5 py-1 text-[11px] font-medium text-white transition hover:bg-zinc-700 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
                                >
                                  <ArrowRightCircle className="h-3 w-3" />
                                  Use as next input
                                </button>
                              )}
                              <a
                                href={asset.url}
                                download={`${asset.id}.${mediaExt(asset.mime_type)}`}
                                title={
                                  isAudioMime(asset.mime_type)
                                    ? "Download audio"
                                    : isVideoMime(asset.mime_type)
                                      ? "Download video"
                                      : "Download image"
                                }
                                className="rounded-full p-1 text-zinc-500 hover:bg-zinc-200 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-chatdark-elevated dark:hover:text-white"
                              >
                                <Download className="h-3.5 w-3.5" />
                              </a>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {msg.content && (
                    <div className="markdown-body text-zinc-800 dark:text-zinc-100">
                      <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>{msg.content}</ReactMarkdown>
                    </div>
                  )}

                  <div className="flex items-center gap-3 pt-0.5 text-[11px] text-zinc-400 dark:text-zinc-500">
                    <span>
                      {msg.model_id}
                      {typeof msg.metrics?.elapsed_ms === "number" &&
                        ` • ${(msg.metrics.elapsed_ms / 1000).toFixed(1)}s`}
                    </span>
                    {msg.role === "assistant" && isPersisted(msg.id) && (
                      <button
                        type="button"
                        disabled={isStreaming}
                        onClick={() => onRegenerate(msg.id)}
                        title={
                          isStreaming
                            ? "Wait for the current generation to finish"
                            : "Regenerate with current parameters (replaces this reply and everything after it)"
                        }
                        className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 transition hover:bg-zinc-100 hover:text-zinc-700 disabled:cursor-not-allowed disabled:opacity-40 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-200"
                      >
                        <RotateCcw className="h-3 w-3" /> Regenerate
                      </button>
                    )}
                    {msg.content && (
                      <button
                        type="button"
                        onClick={() => copyText(msg.id, msg.content)}
                        className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 transition hover:bg-zinc-100 hover:text-zinc-700 dark:hover:bg-chatdark-elevated dark:hover:text-zinc-200"
                      >
                        {copiedId === msg.id ? (
                          <>
                            <Check className="h-3 w-3 text-emerald-500" /> Copied
                          </>
                        ) : (
                          <>
                            <Copy className="h-3 w-3" /> Copy
                          </>
                        )}
                      </button>
                    )}
                  </div>
                </div>
              </div>
            );
          })
        )}

        {/* Active Streaming / Lifecycle Row */}
        {isStreaming && (
          <div className="flex items-start gap-3.5">
            <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-zinc-200 bg-white text-zinc-800 dark:border-zinc-700 dark:bg-chatdark-elevated dark:text-zinc-100">
              <Sparkles className="h-3.5 w-3.5 animate-pulse" />
            </div>

            <div className="min-w-0 flex-1 space-y-2.5 pt-1">
              {streamingStatus && (
                <div className="inline-flex items-center gap-2 rounded-full bg-zinc-100 px-3 py-1 text-xs font-medium text-zinc-700 dark:bg-chatdark-elevated dark:text-zinc-300">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  <span>{streamingStatus}</span>
                </div>
              )}

              {progressStep && (
                <div className="max-w-md rounded-2xl border border-zinc-200 bg-zinc-50 p-3 dark:border-zinc-800 dark:bg-chatdark-sidebar">
                  <div className="mb-1.5 flex justify-between text-xs text-zinc-700 dark:text-zinc-300">
                    <span className="inline-flex items-center gap-1.5 font-medium">
                      <ImageIcon className="h-3.5 w-3.5" />
                      Denoising step {progressStep.step} / {progressStep.total_steps}
                    </span>
                    <span className="font-mono">{progressStep.percent}%</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-800">
                    <div
                      className="h-full rounded-full bg-zinc-900 transition-all duration-150 dark:bg-white"
                      style={{ width: `${progressStep.percent}%` }}
                    />
                  </div>
                </div>
              )}

              {streamingText ? (
                <div className="markdown-body text-zinc-800 dark:text-zinc-100">
                  <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>{streamingText}</ReactMarkdown>
                  <span className="inline-block h-4 w-1.5 animate-pulse bg-zinc-900 align-middle dark:bg-white" />
                </div>
              ) : (
                !streamingStatus &&
                !progressStep && (
                  <div className="flex items-center gap-2 text-xs text-zinc-500 dark:text-zinc-400">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Thinking...
                  </div>
                )
              )}
            </div>
          </div>
        )}
      </div>

      {/* Lightbox */}
      {lightboxUrl && (
        <div
          onClick={() => setLightboxUrl(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-6 backdrop-blur-sm"
        >
          <button
            type="button"
            onClick={() => setLightboxUrl(null)}
            className="absolute right-5 top-5 rounded-full bg-zinc-900/90 p-2 text-zinc-200 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
          {lightboxVideo ? (
            <video
              src={lightboxUrl}
              controls
              autoPlay
              loop
              playsInline
              onClick={(e) => e.stopPropagation()}
              className="max-h-[90vh] max-w-[90vw] rounded-xl bg-black shadow-2xl"
            />
          ) : (
            <img
              src={lightboxUrl}
              alt="Full preview"
              onClick={(e) => e.stopPropagation()}
              className="max-h-[90vh] max-w-[90vw] rounded-xl object-contain shadow-2xl"
            />
          )}
        </div>
      )}
    </div>

      {showJump && (
        <button
          type="button"
          onClick={jumpToBottom}
          title="Jump to latest message"
          aria-label="Jump to latest message"
          className="absolute bottom-3 left-1/2 z-10 flex h-9 w-9 -translate-x-1/2 items-center justify-center rounded-full border border-zinc-200 bg-white/95 text-zinc-700 shadow-md backdrop-blur transition hover:bg-zinc-100 hover:text-zinc-900 dark:border-zinc-700 dark:bg-chatdark-elevated/95 dark:text-zinc-200 dark:hover:bg-chatdark-sidebar dark:hover:text-white"
        >
          <ArrowDown className="h-4 w-4" />
        </button>
      )}
    </div>
  );
}
