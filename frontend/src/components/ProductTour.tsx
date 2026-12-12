import { Check, ChevronLeft, ChevronRight, Copy, Plus, X } from "lucide-react";
import { type ReactNode, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { emitTour, type TourAction } from "../lib/tourBus";

/**
 * A guided tour of the real interface: the page behind is dimmed and blurred except the control being
 * explained, which gets a ring and a callout. Steps point at elements tagged `data-tour="..."`.
 */

type Placement = "auto" | "bottom" | "top" | "left" | "right";

interface Step {
  id: string;
  title: string;
  body: ReactNode;
  /** Value of the element's `data-tour` attribute. No target means a centred card over the blurred page. */
  target?: string;
  placement?: Placement;
  /** Opens UI the step needs (cleaned up when leaving the step). */
  before?: TourAction;
  after?: TourAction;
  cta?: { label: string; onClick: () => void };
}

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface ProductTourProps {
  open: boolean;
  hasModels: boolean;
  onClose: () => void;
  /** Opens the Add model dialog; the tour closes itself first. */
  onAddModel: () => void;
}

const GUIDE_SEEN_KEY = "lumenbench.getStartedSeen";
const PAD = 8;
const RADIUS = 14;
const CARD_MAX_W = 360;
const GAP = 16;
const MARGIN = 12;

/** Whether this browser has already finished or skipped the tour (storage can be unavailable; then show it). */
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
    /* private window or blocked storage: the tour simply shows again next time */
  }
}

function Code({ children }: { children: ReactNode }) {
  return (
    <code className="rounded bg-zinc-100 px-1 py-0.5 font-mono text-[12px] text-zinc-800 dark:bg-zinc-800 dark:text-zinc-100">
      {children}
    </code>
  );
}

/** Path for a full-screen rectangle with a rounded hole, for `clip-path: path(evenodd, ...)`. */
function holePath(vw: number, vh: number, box: Box): string {
  const x = Math.max(0, box.x - PAD);
  const y = Math.max(0, box.y - PAD);
  const w = Math.min(vw - x, box.w + PAD * 2);
  const h = Math.min(vh - y, box.h + PAD * 2);
  const r = Math.min(RADIUS, w / 2, h / 2);
  return (
    `M0 0H${vw}V${vh}H0Z ` +
    `M${x + r} ${y}H${x + w - r}A${r} ${r} 0 0 1 ${x + w} ${y + r}V${y + h - r}A${r} ${r} 0 0 1 ${x + w - r} ${y + h}` +
    `H${x + r}A${r} ${r} 0 0 1 ${x} ${y + h - r}V${y + r}A${r} ${r} 0 0 1 ${x + r} ${y}Z`
  );
}

interface Placed {
  left: number;
  top: number;
  side: Exclude<Placement, "auto">;
  arrow: number;
}

/** Put the callout beside the highlighted box on the first side where it fits, then keep it on screen. */
function placeCard(box: Box, card: { w: number; h: number }, vw: number, vh: number, pref: Placement): Placed {
  const hole = { x: box.x - PAD, y: box.y - PAD, w: box.w + PAD * 2, h: box.h + PAD * 2 };
  const all: Exclude<Placement, "auto">[] = ["bottom", "top", "right", "left"];
  const order = pref === "auto" ? all : [pref, ...all.filter((s) => s !== pref)];
  const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
  const at = (side: Exclude<Placement, "auto">) => {
    const cx = hole.x + hole.w / 2 - card.w / 2;
    const cy = hole.y + hole.h / 2 - card.h / 2;
    switch (side) {
      case "bottom":
        return { left: cx, top: hole.y + hole.h + GAP };
      case "top":
        return { left: cx, top: hole.y - GAP - card.h };
      case "right":
        return { left: hole.x + hole.w + GAP, top: cy };
      default:
        return { left: hole.x - GAP - card.w, top: cy };
    }
  };
  const fits = (p: { left: number; top: number }, side: string) =>
    side === "bottom" || side === "top"
      ? p.top >= MARGIN && p.top + card.h <= vh - MARGIN
      : p.left >= MARGIN && p.left + card.w <= vw - MARGIN;
  const side = order.find((s) => fits(at(s), s)) ?? order[0];
  const raw = at(side);
  const left = clamp(raw.left, MARGIN, Math.max(MARGIN, vw - card.w - MARGIN));
  const top = clamp(raw.top, MARGIN, Math.max(MARGIN, vh - card.h - MARGIN));
  const arrow =
    side === "bottom" || side === "top"
      ? clamp(hole.x + hole.w / 2 - left, 22, card.w - 22)
      : clamp(hole.y + hole.h / 2 - top, 22, card.h - 22);
  return { left, top, side, arrow };
}

export function ProductTour({ open, hasModels, onClose, onAddModel }: ProductTourProps) {
  const [index, setIndex] = useState(0);
  const [box, setBox] = useState<Box | null>(null);
  const [targetMissing, setTargetMissing] = useState(false);
  const [viewport, setViewport] = useState({ w: window.innerWidth, h: window.innerHeight });
  const [cardSize, setCardSize] = useState({ w: CARD_MAX_W, h: 200 });
  const [copied, setCopied] = useState(false);
  const cardRef = useRef<HTMLDivElement | null>(null);
  const nextRef = useRef<HTMLButtonElement | null>(null);

  const close = useCallback(() => {
    markGuideSeen();
    emitTour("close-model-menu");
    onClose();
  }, [onClose]);

  const copyCommand = async () => {
    try {
      await navigator.clipboard.writeText("lumenbench mcp-config");
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard blocked: the command is still on screen to select by hand */
    }
  };

  const steps: Step[] = useMemo(
    () => [
      {
        id: "welcome",
        title: "Welcome to Lumen Bench",
        body: (
          <p>
            It runs models on your own Google Colab GPU, from this page. This short tour points at the controls you will
            use. Nothing here costs compute units until you boot a GPU.
          </p>
        ),
      },
      {
        id: "model-menu",
        target: "model-menu",
        placement: "bottom",
        title: "Your models",
        body: (
          <p>
            The active model is chosen here. With many models you can search and filter by category or tag, and hover one
            to edit, duplicate, export or delete it.
          </p>
        ),
      },
      {
        id: "add-model",
        target: "add-model",
        placement: "right",
        before: "open-model-menu",
        after: "close-model-menu",
        title: hasModels ? "Add more models" : "Add your first model (optional)",
        body: (
          <div className="space-y-2">
            <p>
              Paste a Hugging Face repo and Lumen Bench reads its files and suggests the settings, or start from a
              template. The Gemma 3 4B starter fits a T4, the cheapest way to try things.
            </p>
            <p>
              Or let your AI agent do it: run <Code>lumenbench mcp-config</Code> and paste the result into Claude Code,
              Codex or Antigravity.
            </p>
            <button
              type="button"
              onClick={() => void copyCommand()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-100 px-2 py-1 font-mono text-[11px] text-zinc-700 hover:bg-zinc-200 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
            >
              {copied ? <Check className="h-3 w-3 text-emerald-500" /> : <Copy className="h-3 w-3" />}
              lumenbench mcp-config
            </button>
            <p className="text-zinc-500 dark:text-zinc-400">You can skip this and come back any time.</p>
          </div>
        ),
        cta: {
          label: "Add a model now",
          onClick: () => {
            close();
            onAddModel();
          },
        },
      },
      {
        id: "gpu",
        target: "gpu-button",
        placement: "bottom",
        title: "Boot the GPU",
        body: (
          <div className="space-y-2">
            <p>
              This starts a Colab VM, sets it up, downloads the model (first time only, it can take minutes) and loads it.
              Compute units count from here.
            </p>
            <p>
              While it runs, the same button becomes <strong>Stop GPU</strong>. Press it when you are done. The VM also
              stops itself after the idle timeout (15 minutes by default).
            </p>
          </div>
        ),
      },
      {
        id: "status",
        target: "runtime-status",
        placement: "bottom",
        title: "What it is doing",
        body: <p>Each stage shows here (requesting a VM, downloading, loading, ready) with the time left before idle shutdown.</p>,
      },
      {
        id: "units",
        target: "compute-units",
        placement: "right",
        title: "Compute units",
        body: <p>Your Colab balance and current burn rate. Click to refresh. Running VMs are listed above it with a Stop button.</p>,
      },
      {
        id: "composer",
        target: "composer",
        placement: "top",
        title: "Create something",
        body: (
          <p>
            Type a message and send it. The <strong>+</strong> button attaches files when the model takes them: images, or
            an audio file for speech models. The box tells you what the active model needs.
          </p>
        ),
      },
      {
        id: "params",
        target: "params",
        placement: "bottom",
        title: "Tune it",
        body: <p>Options for the active model: sampling, steps, LoRA toggles, or the options for its category. Save the ones you like as defaults.</p>,
      },
      {
        id: "artifacts",
        target: "artifacts",
        placement: "right",
        title: "Everything you make",
        body: <p>Artifacts is a gallery of every image, video and audio file you uploaded or generated, with the prompt that made it.</p>,
      },
      {
        id: "tools",
        target: "sidebar-tools",
        placement: "right",
        title: "Tools",
        body: (
          <p>
            Your Google Drive model cache, the worker and gateway logs (look here if a boot fails), the help button that
            reopens this tour, and Settings (idle timeout, letting an AI agent start GPUs).
          </p>
        ),
      },
      {
        id: "done",
        title: "You are set",
        body: (
          <p>
            {hasModels
              ? "Pick a model, press Boot GPU, and send a message."
              : "Add a model to get going, then press Boot GPU and send a message."}{" "}
            Reopen this tour from the help button in the sidebar.
          </p>
        ),
        cta: hasModels
          ? undefined
          : {
              label: "Add a model",
              onClick: () => {
                close();
                onAddModel();
              },
            },
      },
    ],
    // `copied` only changes the icon inside the closure above, not the step structure
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [hasModels, close, onAddModel, copied],
  );

  const step = steps[Math.min(index, steps.length - 1)];
  const last = index >= steps.length - 1;

  useEffect(() => {
    if (open) {
      setIndex(0);
      setCopied(false);
    }
  }, [open]);

  // Run a step's setup (e.g. open the model menu) and undo it when leaving.
  useEffect(() => {
    if (!open) return;
    if (step.before) emitTour(step.before);
    return () => {
      if (step.after) emitTour(step.after);
    };
  }, [open, step.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // Follow the target every frame: menus open, panels animate and windows resize.
  useEffect(() => {
    if (!open) return;
    let raf = 0;
    let missingSince: number | null = null;
    let scrolledFor: string | null = null;
    const tick = () => {
      setViewport((v) => (v.w === window.innerWidth && v.h === window.innerHeight ? v : { w: window.innerWidth, h: window.innerHeight }));
      if (step.target) {
        const el = document.querySelector<HTMLElement>(`[data-tour="${step.target}"]`);
        const r = el?.getBoundingClientRect();
        if (el && r && r.width > 0 && r.height > 0) {
          missingSince = null;
          if (scrolledFor !== step.id) {
            scrolledFor = step.id;
            el.scrollIntoView({ block: "nearest", inline: "nearest" });
          }
          setTargetMissing(false);
          setBox((prev) =>
            prev && prev.x === r.x && prev.y === r.y && prev.w === r.width && prev.h === r.height
              ? prev
              : { x: r.x, y: r.y, w: r.width, h: r.height },
          );
        } else {
          missingSince ??= performance.now();
          if (performance.now() - missingSince > 700) {
            setTargetMissing(true);
            setBox(null);
          }
        }
      } else {
        setTargetMissing(false);
        setBox(null);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [open, step.id, step.target]);

  // Callout size, so it can be placed without overflowing.
  useLayoutEffect(() => {
    const el = cardRef.current;
    if (!open || !el) return;
    const measure = () => setCardSize({ w: el.offsetWidth, h: el.offsetHeight });
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [open, step.id]);

  useEffect(() => {
    if (open) nextRef.current?.focus();
  }, [open, step.id]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        close();
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setIndex((i) => Math.min(steps.length - 1, i + 1));
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        setIndex((i) => Math.max(0, i - 1));
      } else if (e.key === "Tab") {
        // Keep focus inside the callout while the page behind is blurred.
        const focusable = cardRef.current?.querySelectorAll<HTMLElement>("button:not([disabled])");
        if (!focusable || focusable.length === 0) return;
        const first = focusable[0];
        const lastEl = focusable[focusable.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          lastEl.focus();
        } else if (!e.shiftKey && document.activeElement === lastEl) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, close, steps.length]);

  if (!open) return null;

  const spotlight = step.target && !targetMissing ? box : null;
  const cardW = Math.min(CARD_MAX_W, viewport.w - MARGIN * 2);
  const placed = spotlight ? placeCard(spotlight, { w: Math.min(cardSize.w, cardW), h: cardSize.h }, viewport.w, viewport.h, step.placement ?? "auto") : null;
  const centred = !placed;

  return (
    <div data-tour-ui className="fixed inset-0 z-[60]" role="presentation">
      {/* Dim and blur everything except the highlighted control. */}
      <div
        aria-hidden="true"
        data-testid="tour-backdrop"
        className="absolute inset-0 bg-black/45 backdrop-blur-[3px] motion-safe:transition-[clip-path] motion-safe:duration-300"
        style={spotlight ? { clipPath: `path(evenodd, "${holePath(viewport.w, viewport.h, spotlight)}")` } : undefined}
      />
      {spotlight && (
        <>
          {/* Stops clicks reaching the highlighted control while the tour is running. */}
          <div
            aria-hidden="true"
            className="absolute"
            style={{ left: spotlight.x - PAD, top: spotlight.y - PAD, width: spotlight.w + PAD * 2, height: spotlight.h + PAD * 2 }}
          />
          <div
            aria-hidden="true"
            data-testid="tour-ring"
            className="pointer-events-none absolute rounded-[14px] border-2 border-white shadow-[0_0_0_4px_rgba(255,255,255,0.22),0_0_28px_rgba(255,255,255,0.35)] motion-safe:transition-all motion-safe:duration-300"
            style={{ left: spotlight.x - PAD, top: spotlight.y - PAD, width: spotlight.w + PAD * 2, height: spotlight.h + PAD * 2 }}
          />
        </>
      )}

      <div
        ref={cardRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="tour-title"
        data-testid="tour-card"
        className={`absolute rounded-2xl border border-zinc-200 bg-white text-sm text-zinc-700 shadow-2xl dark:border-zinc-700 dark:bg-chatdark-elevated dark:text-zinc-300 ${
          centred ? "left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2" : ""
        }`}
        style={centred ? { width: cardW } : { width: cardW, left: placed.left, top: placed.top }}
      >
        {placed && (
          <span
            aria-hidden="true"
            className="absolute h-3 w-3 rotate-45 border-zinc-200 bg-white dark:border-zinc-700 dark:bg-chatdark-elevated"
            style={
              placed.side === "bottom"
                ? { top: -7, left: placed.arrow - 6, borderTopWidth: 1, borderLeftWidth: 1 }
                : placed.side === "top"
                  ? { bottom: -7, left: placed.arrow - 6, borderBottomWidth: 1, borderRightWidth: 1 }
                  : placed.side === "right"
                    ? { left: -7, top: placed.arrow - 6, borderBottomWidth: 1, borderLeftWidth: 1 }
                    : { right: -7, top: placed.arrow - 6, borderTopWidth: 1, borderRightWidth: 1 }
            }
          />
        )}
        <div className="flex items-start justify-between gap-3 px-4 pt-3.5">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-400">
              Tour · {index + 1} of {steps.length}
            </p>
            <h3 id="tour-title" className="mt-0.5 text-base font-semibold text-zinc-900 dark:text-zinc-100">
              {step.title}
            </h3>
          </div>
          <button
            type="button"
            onClick={close}
            aria-label="Close tour"
            className="-mr-1 rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="px-4 pb-3 pt-2 leading-relaxed">
          {step.body}
          {step.target && targetMissing && (
            <p className="mt-2 rounded-lg bg-amber-50 px-2.5 py-1.5 text-xs text-amber-800 dark:bg-amber-500/10 dark:text-amber-200">
              This control isn&apos;t visible at this window size, so there is nothing to highlight.
            </p>
          )}
          {step.cta && (
            <button
              type="button"
              onClick={step.cta.onClick}
              className="mt-3 inline-flex items-center gap-1.5 rounded-full bg-zinc-900 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-zinc-700 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
            >
              <Plus className="h-3.5 w-3.5" />
              {step.cta.label}
            </button>
          )}
        </div>

        <div className="flex items-center justify-between gap-3 border-t border-zinc-200 px-4 py-2.5 dark:border-zinc-800">
          <button type="button" onClick={close} className="shrink-0 whitespace-nowrap text-xs text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200">
            Skip tour
          </button>
          <div className="flex items-center gap-1" aria-hidden="true">
            {steps.map((s, i) => (
              <span
                key={s.id}
                className={`h-1.5 rounded-full transition-all ${
                  i === index ? "w-4 bg-zinc-900 dark:bg-white" : "w-1.5 bg-zinc-300 dark:bg-zinc-600"
                }`}
              />
            ))}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setIndex((i) => Math.max(0, i - 1))}
              disabled={index === 0}
              className="inline-flex items-center gap-0.5 rounded-full px-2.5 py-1.5 text-xs font-medium text-zinc-600 transition hover:bg-zinc-100 disabled:opacity-30 dark:text-zinc-300 dark:hover:bg-zinc-800"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Back
            </button>
            <button
              ref={nextRef}
              type="button"
              onClick={() => (last ? close() : setIndex((i) => i + 1))}
              className="inline-flex items-center gap-0.5 rounded-full bg-zinc-900 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-zinc-700 dark:bg-white dark:text-zinc-900 dark:hover:bg-zinc-200"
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
