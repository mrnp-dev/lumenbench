import { X } from "lucide-react";
import type { LogEntry } from "../types";

interface LogsDrawerProps {
  open: boolean;
  logs: LogEntry[];
  onClose: () => void;
}

export function LogsDrawer({ open, logs, onClose }: LogsDrawerProps) {
  if (!open) return null;

  return (
    <div className="h-44 shrink-0 border-t border-zinc-200 bg-[#f9f9f9] px-4 py-2 dark:border-chatdark-border dark:bg-chatdark-sidebar">
      <div className="flex items-center justify-between pb-1.5">
        <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
          Gateway &amp; Colab Worker Logs ({logs.length})
        </span>
        <button
          type="button"
          onClick={onClose}
          className="text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-white"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
      <div className="h-32 overflow-y-auto rounded-xl border border-zinc-200 bg-white p-2.5 font-mono text-[11px] leading-relaxed text-zinc-700 dark:border-zinc-800 dark:bg-chatdark-bg dark:text-zinc-300">
        {logs.length === 0 ? (
          <div className="text-zinc-400 dark:text-zinc-600">No runtime log entries yet.</div>
        ) : (
          logs.map((entry, idx) => (
            <div
              key={idx}
              className={
                entry.level === "warn"
                  ? "text-amber-600 dark:text-amber-300"
                  : entry.level === "error"
                    ? "text-rose-600 dark:text-rose-400"
                    : ""
              }
            >
              <span className="text-zinc-400 dark:text-zinc-600">{entry.timestamp.slice(11, 19)}</span>{" "}
              {entry.message}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
