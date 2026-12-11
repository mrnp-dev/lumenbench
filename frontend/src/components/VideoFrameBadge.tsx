import { Play } from "lucide-react";

/**
 * Overlay for video attachments.
 * - "frame": an image grabbed from a video's last frame; the model receives the frame only.
 * - "video": the actual video; the model watches it (models with `supports_video_in`).
 */
export function VideoFrameBadge({
  compact = false,
  variant = "frame",
}: {
  compact?: boolean;
  variant?: "frame" | "video";
}) {
  const isVideo = variant === "video";
  const label = isVideo ? "video" : compact ? "frame" : "video · last frame";
  return (
    <span
      className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center bg-black/25"
      title={
        isVideo
          ? "Full video. This model watches the whole clip."
          : "Last frame of a video. Models receive this frame, not the video."
      }
    >
      <span
        className={`flex items-center justify-center rounded-full text-white shadow ${
          isVideo ? "bg-violet-600/90" : "bg-black/65"
        } ${compact ? "h-6 w-6" : "h-10 w-10"}`}
      >
        <Play className={compact ? "ml-0.5 h-3 w-3 fill-white" : "ml-0.5 h-5 w-5 fill-white"} />
      </span>
      <span
        className={`absolute bottom-1 left-1 rounded px-1 font-semibold uppercase tracking-wide text-white ${
          isVideo ? "bg-violet-600/90" : "bg-black/70"
        } ${compact ? "text-[8px]" : "text-[10px]"}`}
      >
        {label}
      </span>
    </span>
  );
}
