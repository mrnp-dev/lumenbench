import {
  ArrowUp,
  AudioLines,
  Loader2,
  Maximize2,
  Minimize2,
  Plus,
  SlidersHorizontal,
  Square,
  X,
} from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { acceptAttribute, acceptsImages, attachmentLimit, inputNeeds, missingAttachment } from "../lib/attachments";
import { prettyTask, taskIdOf, useCategories } from "../lib/categories";
import type { MediaAsset, ModelConfig } from "../types";
import { isAudioMime, isVideoMime } from "../types";
import { VideoFrameBadge } from "./VideoFrameBadge";

interface ComposerProps {
  activeModel: ModelConfig | undefined;
  attachedImages: MediaAsset[];
  params: Record<string, unknown>;
  idleTimeoutMinutes: number;
  onUploadFiles: (files: FileList | File[]) => Promise<void>;
  onRemoveImage: (mediaId: string) => void;
  onSend: (text: string) => void;
  onCancel: () => Promise<void> | void;
  onOpenParams: () => void;
  isStreaming: boolean;
  /** Pre-fills the text box whenever `nonce` changes (e.g. "Continue from last frame"). */
  draft?: { text: string; nonce: number } | null;
}

const COLLAPSED_MAX_PX = 200;

export function Composer({
  activeModel,
  attachedImages,
  params,
  idleTimeoutMinutes,
  onUploadFiles,
  onRemoveImage,
  onSend,
  onCancel,
  onOpenParams,
  isStreaming,
  draft,
}: ComposerProps) {
  const [text, setText] = useState("");
  const [dragging, setDragging] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [uploadingCount, setUploadingCount] = useState(0);
  const [cancelling, setCancelling] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    if (!draft) return;
    setText(draft.text);
    requestAnimationFrame(() => {
      const el = textareaRef.current;
      if (!el) return;
      el.focus();
      el.setSelectionRange(el.value.length, el.value.length);
    });
  }, [draft?.nonce]); // eslint-disable-line react-hooks/exhaustive-deps

  const categories = useCategories();
  const maxImages = attachmentLimit(activeModel);
  const supportsAttachments = maxImages > 0;
  const supportsImages = acceptsImages(activeModel); // pasting images only makes sense for image models
  const needs = inputNeeds(activeModel, categories);
  const uploading = uploadingCount > 0;
  const missing = missingAttachment(needs, attachedImages);
  const promptMissing = needs.needsPrompt && !text.trim();
  const blockedReason = missing
    ? `Attach ${missing === "image" ? "an image" : "an audio file"} first`
    : promptMissing
      ? "Type something for this model to work on"
      : null;

  // Auto-grow the textarea in collapsed mode; expanded mode uses a fixed tall height.
  useLayoutEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    if (expanded) {
      el.style.height = "";
      return;
    }
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, COLLAPSED_MAX_PX)}px`;
  }, [text, expanded]);

  const upload = async (files: FileList | File[]) => {
    const list = Array.from(files);
    setUploadingCount((n) => n + list.length);
    try {
      await onUploadFiles(list);
    } finally {
      setUploadingCount((n) => Math.max(0, n - list.length));
    }
  };

  const submit = () => {
    if (isStreaming || uploading || !activeModel) return;
    if (!text.trim() && attachedImages.length === 0) return;
    if (blockedReason) return;
    onSend(text);
    setText("");
    setExpanded(false);
  };

  const cancel = async () => {
    setCancelling(true);
    try {
      await onCancel();
    } finally {
      setCancelling(false);
    }
  };

  const activeToggles = (activeModel?.source.loras ?? [])
    .filter((l) => l.toggle_param && Boolean(params[l.toggle_param]))
    .map((l) => (l.label || l.id).split(" (")[0]);
  const paramSummary =
    activeModel?.modality === "image_to_video"
      ? `${activeToggles.length ? `${activeToggles.join(", ")} • ` : ""}${Number(params.num_inference_steps ?? 4)} steps • ${Number(params.num_frames ?? 81)} frames @ ${Number(params.fps ?? 16)} fps`
      : activeModel?.modality === "image_edit"
      ? `${activeToggles.length ? `${activeToggles.join(", ")} • ` : ""}${Number(params.num_inference_steps ?? 40)} steps • CFG ${Number(params.true_cfg_scale ?? 4.0)}`
      : activeModel?.modality === "task_pipeline"
      ? `${prettyTask(taskIdOf(activeModel), categories)} • options`
      : `Temp ${Number(params.temperature ?? 0.7).toFixed(1)} • Max ${Number(params.max_tokens ?? 2048)}`;

  return (
    <div className="px-4 pb-4 pt-2">
      <div
        onDragOver={(e) => {
          if (!supportsAttachments) return;
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={async (e) => {
          e.preventDefault();
          setDragging(false);
          if (supportsAttachments && e.dataTransfer.files.length > 0) {
            await upload(e.dataTransfer.files);
          }
        }}
        data-tour="composer"
        className={`relative mx-auto max-w-3xl rounded-3xl border bg-white px-4 py-3 transition dark:bg-chatdark-elevated ${
          dragging
            ? "border-blue-500 ring-2 ring-blue-500/20"
            : "border-zinc-200/90 shadow-[0_2px_16px_rgba(0,0,0,0.06)] dark:border-zinc-700/80 dark:shadow-none"
        }`}
      >
        <button
          type="button"
          onClick={() => {
            setExpanded((v) => !v);
            requestAnimationFrame(() => textareaRef.current?.focus());
          }}
          title={expanded ? "Collapse editor (Esc)" : "Expand editor"}
          aria-label={expanded ? "Collapse editor" : "Expand editor"}
          aria-pressed={expanded}
          className="absolute right-3 top-3 z-10 rounded-full p-1.5 text-zinc-400 transition hover:bg-zinc-100 hover:text-zinc-800 dark:text-zinc-500 dark:hover:bg-zinc-700/70 dark:hover:text-zinc-200"
        >
          {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
        </button>

        {(attachedImages.length > 0 || uploading) && (
          <div className="mb-2.5 flex flex-wrap gap-2 pr-8">
            {attachedImages.map((img) => (
              <div
                key={img.id}
                className="group relative h-16 w-16 overflow-hidden rounded-xl border border-zinc-200 bg-zinc-50 dark:border-zinc-700 dark:bg-chatdark-sidebar"
              >
                {isAudioMime(img.mime_type) ? (
                  <div className="flex h-full w-full flex-col items-center justify-center gap-0.5 text-zinc-500 dark:text-zinc-400" title="Audio file">
                    <AudioLines className="h-5 w-5" />
                    <span className="text-[10px]">Audio</span>
                  </div>
                ) : isVideoMime(img.mime_type) ? (
                  <>
                    <video src={`${img.url}#t=0.1`} muted playsInline preload="metadata" className="h-full w-full object-cover" />
                    <VideoFrameBadge compact variant="video" />
                  </>
                ) : (
                  <>
                    <img src={img.url} alt="attachment" className="h-full w-full object-cover" />
                    {img.source_video_id && <VideoFrameBadge compact />}
                  </>
                )}
                <button
                  type="button"
                  onClick={() => onRemoveImage(img.id)}
                  title="Remove attachment"
                  className="absolute right-1 top-1 rounded-full bg-black/75 p-0.5 text-white opacity-0 transition focus:opacity-100 group-hover:opacity-100"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            ))}
            {Array.from({ length: uploadingCount }).map((_, i) => (
              <div
                key={`uploading-${i}`}
                title="Uploading..."
                className="flex h-16 w-16 items-center justify-center rounded-xl border border-dashed border-zinc-300 bg-zinc-50 text-zinc-400 dark:border-zinc-600 dark:bg-chatdark-sidebar"
              >
                <Loader2 className="h-4 w-4 animate-spin" />
              </div>
            ))}
          </div>
        )}

        <textarea
          ref={textareaRef}
          rows={2}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onPaste={async (e) => {
            if (!supportsImages) return;
            const items = Array.from(e.clipboardData.items);
            const imageFiles = items
              .filter((it) => it.type.startsWith("image/"))
              .map((it) => it.getAsFile())
              .filter((f): f is File => f !== null);
            if (imageFiles.length > 0) {
              e.preventDefault();
              await upload(imageFiles);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape" && expanded) {
              e.preventDefault();
              setExpanded(false);
              return;
            }
            // Expanded: Enter = newline, Ctrl/Cmd+Enter = send. Collapsed: Enter = send.
            const sendCombo = expanded
              ? e.key === "Enter" && (e.ctrlKey || e.metaKey)
              : e.key === "Enter" && !e.shiftKey;
            if (sendCombo) {
              e.preventDefault();
              submit();
            }
          }}
          placeholder={
            !activeModel
              ? "Add a model to start chatting..."
              : activeModel?.modality === "task_pipeline"
              ? needs.hint ?? "Type here..."
              : activeModel?.modality === "image_edit"
              ? "Drop or paste image(s) and describe your edit..."
              : activeModel?.modality === "image_to_video"
                ? "Drop a start image and describe the motion..."
                : `Ask ${activeModel?.name ?? "anything"}...`
          }
          className={`w-full resize-none overflow-y-auto bg-transparent pr-8 text-[15px] text-zinc-900 placeholder-zinc-400 outline-none dark:text-zinc-100 dark:placeholder-zinc-400 ${
            expanded ? "h-[55vh]" : ""
          }`}
          style={expanded ? undefined : { maxHeight: COLLAPSED_MAX_PX }}
        />

        <div className="mt-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            {supportsAttachments && (
              <>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept={acceptAttribute(activeModel)}
                  multiple
                  className="hidden"
                  onChange={async (e) => {
                    if (e.target.files && e.target.files.length > 0) {
                      const files = Array.from(e.target.files);
                      e.target.value = "";
                      await upload(files);
                    }
                  }}
                />
                <button
                  type="button"
                  disabled={attachedImages.length >= maxImages || uploading}
                  onClick={() => fileInputRef.current?.click()}
                  title={
                    uploading
                      ? "Uploading..."
                      : `Attach ${activeModel?.capabilities.supports_images_in ? "image" : "audio file"} (${attachedImages.length}/${maxImages})`
                  }
                  className="inline-flex h-8 w-8 items-center justify-center rounded-full border border-zinc-200 text-zinc-600 transition hover:bg-zinc-100 hover:text-zinc-900 disabled:opacity-40 dark:border-zinc-600 dark:text-zinc-300 dark:hover:bg-zinc-700 dark:hover:text-white"
                >
                  {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Plus className="h-4 w-4" />}
                </button>
              </>
            )}

            {activeModel && (
              <button
                type="button"
                onClick={onOpenParams}
                className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium text-zinc-500 transition hover:bg-zinc-100 hover:text-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-700/70 dark:hover:text-zinc-200"
              >
                <SlidersHorizontal className="h-3 w-3" />
                <span>{paramSummary}</span>
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            {expanded && (
              <span className="hidden text-[11px] text-zinc-400 dark:text-zinc-500 sm:inline">
                Ctrl+Enter to send • Esc to collapse
              </span>
            )}
            {isStreaming ? (
              <button
                type="button"
                onClick={cancel}
                disabled={cancelling}
                title={cancelling ? "Stopping..." : "Stop generation"}
                className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-zinc-900 text-white transition hover:bg-zinc-700 disabled:opacity-60 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
              >
                {cancelling ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Square className="h-3.5 w-3.5 fill-current" />
                )}
              </button>
            ) : (
              <button
                type="button"
                onClick={submit}
                disabled={!activeModel || (!text.trim() && attachedImages.length === 0) || uploading || blockedReason !== null}
                title={uploading ? "Waiting for upload to finish..." : blockedReason ?? "Send message"}
                className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-zinc-900 text-white transition hover:bg-zinc-700 disabled:bg-zinc-200 disabled:text-zinc-400 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200 dark:disabled:bg-zinc-700 dark:disabled:text-zinc-500"
              >
                <ArrowUp className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
      </div>
      <div className="mt-1.5 text-center text-[11px] text-zinc-400 dark:text-zinc-500">
        Colab GPU runs one model at a time and auto-stops after {idleTimeoutMinutes} min idle (configurable in Settings).
      </div>
    </div>
  );
}
