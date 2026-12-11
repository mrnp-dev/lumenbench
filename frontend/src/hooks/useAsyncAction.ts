import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Tracks in-flight async actions by key so buttons can show a spinner and
 * disable themselves until the returned promise settles.
 */
export function usePending() {
  const [pending, setPending] = useState<Record<string, true>>({});
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const run = useCallback(async (key: string, fn: () => unknown): Promise<void> => {
    setPending((p) => ({ ...p, [key]: true }));
    try {
      await fn();
    } catch {
      // Callers surface errors (e.g. via the app error banner); we only reset state.
    } finally {
      if (mounted.current) {
        setPending((p) => {
          const next = { ...p };
          delete next[key];
          return next;
        });
      }
    }
  }, []);

  const isPending = useCallback((key: string) => Boolean(pending[key]), [pending]);
  const anyPending = Object.keys(pending).length > 0;

  return { run, isPending, anyPending };
}

/**
 * Like `usePending`, but stays active after the request returns until `watch`
 * changes (e.g. the runtime state moves on via SSE), the action fails, or a
 * safety timeout elapses. Use for fire-and-forget endpoints (202 Accepted) where
 * the real effect arrives later.
 */
export function useLatchedAction(watch: unknown, timeoutMs = 20000) {
  const [active, setActive] = useState<string | null>(null);
  const watchAtStart = useRef<unknown>(watch);

  useEffect(() => {
    if (active !== null && watch !== watchAtStart.current) {
      setActive(null);
    }
  }, [watch, active]);

  useEffect(() => {
    if (active === null) return;
    const t = window.setTimeout(() => setActive(null), timeoutMs);
    return () => window.clearTimeout(t);
  }, [active, timeoutMs]);

  const trigger = useCallback(
    (key: string, fn: () => unknown) => {
      watchAtStart.current = watch;
      setActive(key);
      Promise.resolve()
        .then(fn)
        .catch(() => setActive(null));
    },
    [watch],
  );

  return { active, trigger, isActive: (key: string) => active === key };
}
