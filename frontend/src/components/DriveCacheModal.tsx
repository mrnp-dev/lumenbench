import { HardDrive, Loader2, RefreshCw, Trash2, X } from "lucide-react";
import { usePending } from "../hooks/useAsyncAction";
import type { DriveCacheStatus } from "../types";

interface DriveCacheModalProps {
  open: boolean;
  cache: DriveCacheStatus | null;
  activeModelId: string | null;
  onClose: () => void;
  onRefresh: () => Promise<unknown> | void;
  onDeleteModel: (modelId: string) => Promise<unknown> | void;
}

function fmtGb(bytes: number): string {
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

export function DriveCacheModal({
  open,
  cache,
  activeModelId,
  onClose,
  onRefresh,
  onDeleteModel,
}: DriveCacheModalProps) {
  const { run, isPending } = usePending();
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-2xl border border-zinc-200 bg-white p-6 shadow-2xl dark:border-zinc-700/80 dark:bg-chatdark-elevated">
        <div className="flex items-center justify-between border-b border-zinc-200 pb-3 dark:border-zinc-700">
          <div className="flex items-center gap-2">
            <HardDrive className="h-5 w-5 text-zinc-700 dark:text-zinc-200" />
            <h3 className="text-base font-semibold text-zinc-900 dark:text-white">
              Google Drive Cache Inspector
            </h3>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => run("refresh", onRefresh)}
              disabled={isPending("refresh")}
              className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900 disabled:opacity-70 dark:text-zinc-400 dark:hover:bg-zinc-700 dark:hover:text-white"
              title={isPending("refresh") ? "Refreshing..." : "Refresh cache status"}
            >
              <RefreshCw className={`h-4 w-4 ${isPending("refresh") ? "animate-spin" : ""}`} />
            </button>
            <button
              type="button"
              onClick={onClose}
              className="text-zinc-400 hover:text-zinc-800 dark:hover:text-white"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        <div className="mt-4 space-y-4 text-sm">
          {!cache || !cache.available ? (
            <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-4 text-xs text-zinc-600 dark:border-zinc-700 dark:bg-chatdark-bg dark:text-zinc-400">
              {cache?.note ?? "Boot any Colab VM session to inspect live Drive cache contents."}
            </div>
          ) : (
            <>
              <div className="grid grid-cols-3 gap-2 text-xs">
                <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3 dark:border-zinc-700 dark:bg-chatdark-bg">
                  <div className="text-zinc-500 dark:text-zinc-400">Drive Status</div>
                  <div className="mt-1 font-semibold text-zinc-900 dark:text-zinc-100">
                    {cache.drive_mounted ? "Mounted" : "Not Mounted"}
                  </div>
                </div>
                <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3 dark:border-zinc-700 dark:bg-chatdark-bg">
                  <div className="text-zinc-500 dark:text-zinc-400">Drive Free</div>
                  <div className="mt-1 font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                    {cache.drive_free_gb !== null ? `${cache.drive_free_gb} GB` : "--"}
                  </div>
                </div>
                <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3 dark:border-zinc-700 dark:bg-chatdark-bg">
                  <div className="text-zinc-500 dark:text-zinc-400">VM NVMe Free</div>
                  <div className="mt-1 font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                    {cache.nvme_free_gb !== null ? `${cache.nvme_free_gb} GB` : "--"}
                  </div>
                </div>
              </div>

              <div>
                <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
                  Cached Models
                </h4>
                {cache.models.length === 0 ? (
                  <p className="text-xs text-zinc-500">No models cached yet.</p>
                ) : (
                  <div className="space-y-2">
                    {cache.models.map((m) => (
                      <div
                        key={m.model_id}
                        className="flex items-center justify-between rounded-xl border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs dark:border-zinc-700 dark:bg-chatdark-bg"
                      >
                        <div>
                          <div className="font-mono font-medium text-zinc-900 dark:text-zinc-100">
                            {m.model_id}
                          </div>
                          <div className="mt-0.5 text-zinc-500 dark:text-zinc-400">
                            Drive: {m.drive_cached ? fmtGb(m.drive_bytes) : "None"} • NVMe:{" "}
                            {m.nvme_staged ? fmtGb(m.nvme_bytes) : "None"}
                          </div>
                        </div>
                        {m.drive_cached && (
                          <button
                            type="button"
                            disabled={activeModelId === m.model_id || isPending(`delete:${m.model_id}`)}
                            onClick={() => run(`delete:${m.model_id}`, () => onDeleteModel(m.model_id))}
                            title={
                              activeModelId === m.model_id
                                ? "Cannot delete active model"
                                : "Delete from Google Drive"
                            }
                            className="rounded-lg p-1.5 text-zinc-400 hover:bg-rose-500/15 hover:text-rose-600 disabled:opacity-40 dark:hover:text-rose-300"
                          >
                            {isPending(`delete:${m.model_id}`) ? (
                              <Loader2 className="h-4 w-4 animate-spin" />
                            ) : (
                              <Trash2 className="h-4 w-4" />
                            )}
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="text-xs text-zinc-500 dark:text-zinc-400">
                Wheelhouses: <span className="font-mono">{cache.wheelhouses.join(", ") || "none"}</span>
                {" • "}
                Binaries: <span className="font-mono">{cache.binaries.join(", ") || "none"}</span>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
