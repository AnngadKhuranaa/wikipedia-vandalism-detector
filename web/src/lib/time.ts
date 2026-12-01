/** Relative times and durations for live timers ("4m ago", "1h 12m"). */

export function formatDuration(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, "0")}s`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h ${String(m % 60).padStart(2, "0")}m`;
  return `${Math.floor(h / 24)}d ${h % 24}h`;
}

export function timeAgo(iso: string, now: number): string {
  const ms = now - Date.parse(iso);
  if (ms < 5_000) return "just now";
  return `${formatDuration(ms).split(" ")[0]} ago`;
}

export function formatUptime(seconds: number | null): string {
  return seconds === null ? "n/a" : formatDuration(seconds * 1000);
}

/** Seconds, or a duration once it is over a minute (latency can be hours in a backlog). */
export function formatSeconds(seconds: number): string {
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  return formatDuration(seconds * 1000);
}

/**
 * Axis ticks for an hourly time range, on round local hours. The step
 * follows the span (3 h ... 1 day), so a short range still gets several
 * labels and a long one does not crowd; midnights always land on a tick.
 */
export function timeTicks(min: number, max: number): number[] {
  const spanH = (max - min) / 3_600_000;
  const step = spanH <= 36 ? 3 : spanH <= 72 ? 6 : spanH <= 7 * 24 ? 12 : 24;
  const t = new Date(min);
  t.setHours(Math.ceil((t.getHours() + (t.getMinutes() || t.getSeconds() ? 1 : 0)) / step) * step, 0, 0, 0);
  const out: number[] = [];
  while (t.getTime() <= max) {
    out.push(t.getTime());
    t.setHours(t.getHours() + step);
  }
  return out;
}

const dayFmt = new Intl.DateTimeFormat(undefined, { weekday: "short", day: "numeric" });
const hourFmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });

/** Midnight ticks name the day, the others the time. */
export function timeTickLabel(t: number): string {
  const d = new Date(t);
  return d.getHours() === 0 && d.getMinutes() === 0 ? dayFmt.format(d) : hourFmt.format(d);
}
