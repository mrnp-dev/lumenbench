import { Bot, Boxes, Check, ChevronLeft, ChevronRight, Copy, Play, Plus, ShieldCheck, Sparkles, X } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";

interface GetStartedModalProps {
  open: boolean;
  hasModels: boolean;
  onClose: () => void;
  /** Opens the Add model dialog; the guide closes itself afterwards. */
  onAddModel: () => void;
}

const GUIDE_SEEN_KEY = "lumenbench.getStartedSeen";

/** Whether this browser has already closed the guide once (storage can be unavailable; then show it). */
export function hasSeenGuide(): boolean {
  try {
    return window.localStorage.getItem(GUIDE_SEEN_KEY) === "1";
  } catch {
    return false;
  }
}

function markGuideSeen() {
  try {
    window.localStorage.setItem(GUIDE_SEEN_KEY, "1");
  } catch {
    /* private window or blocked storage: the guide will simply show again next time */
  }
}

function Code({ children }: { children: ReactNode }) {
  return (
    <code className="rounded bg-zinc-100 px-1 py-0.5 font-mono text-[12px] text-zinc-800 dark:bg-zinc-800 dark:text-zinc-100">
      {children}
    </code>
  );
}

function Card({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <div className="flex gap-3 rounded-xl border border-zinc-200 p-3 dark:border-zinc-700/80">
      <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-zinc-100 text-zinc-700 dark:bg-zinc-800 dark:text-zinc-200">
        {icon}
      </div>
      <div className="min-w-0 text-sm text-zinc-600 dark:text-zinc-300">
        <div className="font-medium text-zinc-900 dark:text-zinc-100">{title}</div>
        <div className="mt-0.5 space-y-1.5">{children}</div>
      </div>
    </div>
  );
}

export function GetStartedModal({ open, hasModels, onClose, onAddModel }: GetStartedModalProps) {
  const [step, setStep] = useState(0);
  const [copied, setCopied] = useState(false);
  const nextRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    setStep(0);
    setCopied(false);
  }, [open]);

  const close = () => {
    markGuideSeen();
    onClose();
  };

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        markGuideSeen();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  useEffect(() => {
    if (open) nextRef.current?.focus();
  }, [open, step]);

  if (!open) return null;

  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard blocked: the command is still visible to select by hand */
    }
  };

  const steps: { title: string; blurb: string; body: ReactNode }[] = [
    {
      title: "How Lumen Bench works",
      blurb: "Your own models on your own Google Colab GPU, driven from this page.",
      body: (
        <div className="space-y-3">
          <Card icon={<Sparkles className="h-4 w-4" />} title="It runs on your Colab account">
            <p>
              This app runs on your computer. When you boot a GPU it starts a Colab VM, loads your model there, and
              tunnels back to this page. Your chats and files stay on your machine.
            </p>
          </Card>
          <Card icon={<ShieldCheck className="h-4 w-4" />} title="Nothing is billed until you boot">
            <p>
              Adding models, editing settings and browsing are free. Compute units are only used while a GPU is
              running, and it stops by itself after the idle timeout (15 minutes by default, changeable in Settings).
            </p>
          </Card>
          <Card icon={<Boxes className="h-4 w-4" />} title="Bring any model Lumen Bench can run">
            <p>
              Models come from Hugging Face. Each one has a category (for example Text Generation or Image-to-Video)
              and your own tags, so a long list stays easy to search.
            </p>
          </Card>
        </div>
      ),
    },
    {
      title: "Before the first boot",
      blurb: "Two things to check once. Both live outside this page.",
      body: (
        <div className="space-y-3">
          <Card icon={<Check className="h-4 w-4" />} title="Colab CLI is signed in">
            <p>
              In a terminal, <Code>colab sessions</Code> should run without asking you to log in. If it does ask, sign in
              with the Google account that has your compute units.
            </p>
          </Card>
          <Card icon={<Check className="h-4 w-4" />} title="Hugging Face token (only for gated models)">
            <p>
              Public models need nothing. For gated ones, accept the model&apos;s terms on Hugging Face and put{" "}
              <Code>HF_TOKEN=…</Code> in the <Code>.env</Code> file, then restart <Code>lumenbench</Code>.
            </p>
          </Card>
          <Card icon={<Check className="h-4 w-4" />} title="Google Drive prompt on the first boot">
            <p>
              Lumen Bench asks once to mount your Drive so downloaded models are cached there and load faster next time.
              You can skip it; the cache then lives only as long as the VM.
            </p>
          </Card>
        </div>
      ),
    },
    {
      title: "Add your first model (optional)",
      blurb: hasModels
        ? "You already have models, so this is just a reminder of the three ways to add more."
        : "You can skip this and come back any time from the model menu at the top left.",
      body: (
        <div className="space-y-3">
          <Card icon={<Plus className="h-4 w-4" />} title="In the app">
            <p>
              Paste a Hugging Face repo and Lumen Bench reads its file list, shows its category and suggests the
              settings. Or start from a template; the Gemma 3 4B starter fits a T4, the cheapest way to try things.
            </p>
            <button
              type="button"
              onClick={() => {
                close();
                onAddModel();
              }}
              className="mt-1 inline-flex items-center gap-1.5 rounded-full bg-zinc-900 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-zinc-700 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
            >
              <Plus className="h-3.5 w-3.5" />
              Add a model now
            </button>
          </Card>
          <Card icon={<Bot className="h-4 w-4" />} title="With your AI agent">
            <p>
              Claude Code, Codex, Antigravity or any MCP client can add models for you. Run this in a terminal and
              paste the output into your agent&apos;s settings:
            </p>
            <div className="flex items-center gap-2 rounded-lg bg-zinc-100 px-2.5 py-1.5 font-mono text-[12px] text-zinc-800 dark:bg-zinc-800 dark:text-zinc-100">
              <span className="flex-1">lumenbench mcp-config</span>
              <button
                type="button"
                onClick={() => void copy("lumenbench mcp-config")}
                aria-label="Copy command"
                className="rounded p-1 text-zinc-500 hover:bg-zinc-200 hover:text-zinc-900 dark:hover:bg-zinc-700 dark:hover:text-white"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
              </button>
            </div>
            <p>Agents can start and stop GPUs only if you turn that on in Settings.</p>
          </Card>
          <Card icon={<Boxes className="h-4 w-4" />} title="By hand">
            <p>
              Edit <Code>data/registry.yaml</Code>; <Code>docs/ADDING_MODELS.md</Code> lists every field.
            </p>
          </Card>
        </div>
      ),
    },
    {
      title: "Boot a GPU and start creating",
      blurb: "The first load of a model is the slow one.",
      body: (
        <ol className="space-y-3 text-sm text-zinc-600 dark:text-zinc-300">
          {[
            ["Pick a model", "Use the model name at the top left. With several models, search or filter by category."],
            [
              "Press Boot GPU",
              "The status pill walks through requesting a VM, setting it up, downloading the model and loading it. A first download can take several minutes; later loads come from the cache.",
            ],
            [
              "Send a message",
              "Chat models take text (and images, if the model supports it). Image-edit and image-to-video models need an input image attached in the message box.",
            ],
            ["Tune it", "The sliders button opens the model's parameters. Defaults you save are remembered per model."],
          ].map(([title, text], i) => (
            <li key={title} className="flex gap-3">
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-zinc-900 text-xs font-semibold text-white dark:bg-white dark:text-zinc-900">
                {i + 1}
              </span>
              <span>
                <span className="font-medium text-zinc-900 dark:text-zinc-100">{title}.</span> {text}
              </span>
            </li>
          ))}
        </ol>
      ),
    },
    {
      title: "Stay in control of cost",
      blurb: "A few habits that keep compute units from draining.",
      body: (
        <div className="space-y-3">
          <Card icon={<Play className="h-4 w-4" />} title="Press Stop GPU when you're done">
            <p>
              Stopping ends the VM and the billing. Reloading this page does not stop anything, and work in progress
              survives a reload.
            </p>
          </Card>
          <Card icon={<ShieldCheck className="h-4 w-4" />} title="Cheap GPUs only, by default">
            <p>
              L4, G4 and T4 are allowed. A100 and H100 are blocked because they burn compute units fastest; the list
              is the <Code>policy</Code> section of <Code>data/registry.yaml</Code>.
            </p>
          </Card>
          <Card icon={<Sparkles className="h-4 w-4" />} title="Where things are">
            <p>
              Your generated and uploaded files are under Artifacts in the sidebar. The terminal icon shows worker and
              gateway logs if a boot fails. You can reopen this guide from the help button in the sidebar.
            </p>
          </Card>
        </div>
      ),
    },
  ];

  const last = step === steps.length - 1;
  const current = steps[step];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-sm">
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="get-started-title"
        className="flex max-h-[92vh] w-full max-w-xl flex-col overflow-hidden rounded-2xl border border-zinc-200 bg-white shadow-2xl dark:border-zinc-700 dark:bg-chatdark-elevated"
      >
        <div className="flex items-start justify-between gap-3 border-b border-zinc-200 px-5 py-3 dark:border-zinc-800">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-400">
              Get started · {step + 1} of {steps.length}
            </p>
            <h3 id="get-started-title" className="text-base font-semibold text-zinc-900 dark:text-zinc-100">
              {current.title}
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">{current.blurb}</p>
          </div>
          <button
            type="button"
            onClick={close}
            aria-label="Close guide"
            className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-5 py-4">{current.body}</div>

        <div className="flex items-center justify-between gap-3 border-t border-zinc-200 px-5 py-3 dark:border-zinc-800">
          <button type="button" onClick={close} className="text-xs text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200">
            Skip guide
          </button>
          <div className="flex items-center gap-1.5" aria-hidden="true">
            {steps.map((s, i) => (
              <span
                key={s.title}
                className={`h-1.5 rounded-full transition-all ${
                  i === step ? "w-4 bg-zinc-900 dark:bg-white" : "w-1.5 bg-zinc-300 dark:bg-zinc-600"
                }`}
              />
            ))}
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setStep((s) => Math.max(0, s - 1))}
              disabled={step === 0}
              className="inline-flex items-center gap-1 rounded-full px-3 py-1.5 text-xs font-medium text-zinc-600 transition hover:bg-zinc-100 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-zinc-800"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Back
            </button>
            <button
              ref={nextRef}
              type="button"
              onClick={() => (last ? close() : setStep((s) => s + 1))}
              className="inline-flex items-center gap-1 rounded-full bg-zinc-900 px-4 py-1.5 text-xs font-semibold text-white transition hover:bg-zinc-700 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
            >
              {last ? "Done" : "Next"}
              {!last && <ChevronRight className="h-3.5 w-3.5" />}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
