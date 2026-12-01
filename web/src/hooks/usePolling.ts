"use client";

/**
 * Fetch now and every `intervalMs` (skipped while the tab is hidden); state
 * is only set in the request's callbacks. `reload()` refetches immediately,
 * e.g. when a WebSocket message says the data changed.
 */
import { useCallback, useEffect, useEffectEvent, useState } from "react";

export type Polled<T> =
  | { state: "loading" }
  | { state: "error"; message: string; last: T | null }
  | { state: "ok"; data: T };

export function usePolling<T>(
  load: (signal: AbortSignal) => Promise<T>,
  intervalMs: number,
  deps: readonly unknown[] = [],
): { result: Polled<T>; reload: () => void } {
  const [result, setResult] = useState<Polled<T>>({ state: "loading" });
  const [nonce, setNonce] = useState(0);
  const run = useEffectEvent((signal: AbortSignal) =>
    load(signal).then(
      (data) => setResult({ state: "ok", data }),
      (err: Error) => {
        if (err.name === "AbortError") return;
        setResult((prev) => ({
          state: "error",
          message: err.message.replace(/^0: /, ""),
          last: prev.state === "ok" ? prev.data : prev.state === "error" ? prev.last : null,
        }));
      },
    ),
  );

  useEffect(() => {
    const controller = new AbortController();
    void run(controller.signal);
    const timer = setInterval(() => {
      if (!document.hidden) void run(controller.signal);
    }, intervalMs);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- deps are the caller's inputs
  }, [intervalMs, nonce, ...deps]);

  const reload = useCallback(() => setNonce((n) => n + 1), []);
  return { result, reload };
}

/** The data to show: fresh, or the last good data while an error is shown. */
export function dataOf<T>(p: Polled<T>): T | null {
  return p.state === "ok" ? p.data : p.state === "error" ? p.last : null;
}
