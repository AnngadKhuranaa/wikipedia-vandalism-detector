export type LiveState = "live" | "connecting" | "reconnecting" | "offline" | "paused";

const STYLE: Record<LiveState, { color: string; label: string; pulse: boolean }> = {
  live: { color: "var(--color-sev-low)", label: "Live", pulse: true },
  connecting: { color: "var(--color-sev-info)", label: "Connecting…", pulse: false },
  reconnecting: { color: "var(--color-sev-medium)", label: "Reconnecting", pulse: false },
  offline: { color: "var(--color-sev-high)", label: "Offline", pulse: false },
  paused: { color: "var(--color-ink-faint)", label: "Paused", pulse: false },
};

/**
 * Streaming indicator: blinking dot + text. The text always says the state
 * (never colour/motion alone); the blink stops under prefers-reduced-motion.
 */
export function LiveDot({ state, detail, paper = false }: { state: LiveState; detail?: string; paper?: boolean }) {
  const s = STYLE[state];
  return (
    <span role="status" aria-live="polite" className={`inline-flex items-center gap-2 text-xs ${paper ? "text-paper-muted" : "text-ink-muted"}`}>
      <span className="relative inline-flex size-2.5">
        {s.pulse && (
          <span
            className="absolute inset-0 rounded-full animate-live"
            style={{ background: s.color, boxShadow: `0 0 0 3px color-mix(in oklab, ${s.color} 25%, transparent)` }}
          />
        )}
        <span className="relative inline-flex size-2.5 rounded-full" style={{ background: s.color }} />
      </span>
      <span className={`font-medium ${paper ? "text-paper-ink" : "text-ink"}`}>{s.label}</span>
      {detail && <span>{detail}</span>}
    </span>
  );
}
