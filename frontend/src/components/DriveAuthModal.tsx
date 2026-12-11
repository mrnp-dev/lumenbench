import { CheckCircle2, ExternalLink, HardDrive, Loader2 } from "lucide-react";
import { useLatchedAction } from "../hooks/useAsyncAction";

interface DriveAuthModalProps {
  open: boolean;
  authUrl: string | null;
  conversationTitle?: string | null;
  onContinue: () => Promise<unknown> | void;
  onSkip: () => Promise<unknown> | void;
}

export function DriveAuthModal({
  open,
  authUrl,
  conversationTitle,
  onContinue,
  onSkip,
}: DriveAuthModalProps) {
  // Stays "pending" until the runtime leaves AWAITING_DRIVE_AUTH (modal closes) or
  // a new auth URL is issued, so a click is never silently swallowed.
  const { active, trigger } = useLatchedAction(`${open}|${authUrl ?? ""}`, 30000);

  if (!open) return null;

  const busy = active !== null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-2xl border border-zinc-200 bg-white p-6 shadow-2xl dark:border-zinc-700/80 dark:bg-chatdark-elevated">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-500/15 text-sky-600 dark:text-sky-400">
            <HardDrive className="h-5 w-5" />
          </div>
          <div>
            <h3 className="text-base font-semibold text-zinc-900 dark:text-white">
              Authorize Google Drive
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              {conversationTitle
                ? `For chat "${conversationTitle}" • Needed once per new Colab VM`
                : "Needed once per new Colab VM to reuse cached weights & wheels"}
            </p>
          </div>
        </div>

        <p className="mt-4 text-sm text-zinc-600 dark:text-zinc-300">
          Approve Google Drive access using the same Google account as your{" "}
          <span className="font-mono text-xs">colab whoami</span> account, then click{" "}
          <span className="font-semibold text-zinc-900 dark:text-white">
            I&apos;ve Approved — Continue
          </span>
          .
        </p>

        {authUrl && (
          <a
            href={authUrl}
            target="_blank"
            rel="noreferrer"
            className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl border border-sky-500/40 bg-sky-500/10 px-4 py-2.5 text-sm font-medium text-sky-700 transition hover:bg-sky-500/20 dark:text-sky-300"
          >
            <ExternalLink className="h-4 w-4" />
            Open Google Drive Authorization Page
          </a>
        )}

        <div className="mt-5 flex flex-col gap-2">
          <button
            type="button"
            disabled={busy}
            aria-busy={active === "continue"}
            onClick={() => trigger("continue", onContinue)}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-zinc-900 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-zinc-700 disabled:cursor-wait disabled:opacity-70 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
          >
            {active === "continue" ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Verifying Drive mount...
              </>
            ) : (
              <>
                <CheckCircle2 className="h-4 w-4" />
                I&apos;ve Approved — Continue
              </>
            )}
          </button>

          <button
            type="button"
            disabled={busy}
            aria-busy={active === "skip"}
            onClick={() => trigger("skip", onSkip)}
            className="flex w-full items-center justify-center gap-2 rounded-xl border border-zinc-200 bg-zinc-50 px-4 py-2 text-xs font-medium text-zinc-600 transition hover:text-zinc-900 disabled:cursor-wait disabled:opacity-60 dark:border-zinc-700 dark:bg-chatdark-sidebar dark:text-zinc-400 dark:hover:text-zinc-200"
          >
            {active === "skip" && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            {active === "skip" ? "Skipping Drive..." : "Skip Drive (Ephemeral VM NVMe Only)"}
          </button>
        </div>

        {busy && (
          <p className="mt-3 text-center text-[11px] text-zinc-500 dark:text-zinc-400">
            Request sent — waiting for the Colab VM to respond. This can take up to 2 minutes.
          </p>
        )}
      </div>
    </div>
  );
}
