"use client";

/**
 * System health (SPEC §11.7): events/sec, consumer lag, p95 latency, errors,
 * last event time, and every service's status + uptime. REST on load (and as
 * a fallback poll), then the "health" WebSocket channel pushes a snapshot
 * every few seconds; the events/sec trace is built from those snapshots.
 */
import { useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { TooltipBox } from "@/components/charts/ChartTooltip";
import { AXIS, GRID, SERIES_DARK, axisTick } from "@/components/charts/theme";
import { LiveDot } from "@/components/LiveDot";
import { SeverityIcon } from "@/components/SeverityBadge";
import { StatTile } from "@/components/StatTile";
import { Card, ErrorNote, LoadingBlock, PageHeader } from "@/components/States";
import { useLiveSocket } from "@/hooks/useLiveSocket";
import { useNow } from "@/hooks/useNow";
import { dataOf, usePolling } from "@/hooks/usePolling";
import { api } from "@/lib/api/client";
import type { ServiceHealth, SystemHealth } from "@/lib/api/health";
import { formatDateTime } from "@/lib/format";
import { formatSeconds, formatUptime, timeAgo } from "@/lib/time";

const HISTORY = 120; // snapshots kept for the trace (~10 min at 5 s)
const STALE_EVENT_MS = 2 * 60_000;
const SERVICE_ORDER = ["ingestor", "worker", "labeler", "database", "api"];
const SERVICE_LABEL: Record<string, string> = {
  ingestor: "Ingestor",
  worker: "Worker",
  labeler: "Labeler",
  database: "TimescaleDB",
  api: "API",
};

export function HealthView() {
  const { result } = usePolling((signal) => api.health(signal), 15_000);
  const [pushed, setPushed] = useState<SystemHealth | null>(null);
  const [history, setHistory] = useState<{ t: number; eps: number | null; lag: number | null }[]>([]);
  const socket = useLiveSocket(["health"], (msg) => {
    if (msg.channel !== "health") return;
    const h = msg.data as unknown as SystemHealth;
    setPushed(h);
    setHistory((prev) =>
      [...prev, { t: Date.parse(h.checked_at), eps: h.events_per_sec, lag: h.consumer_lag }].slice(-HISTORY),
    );
  });
  const polled = dataOf(result);
  // Newest of the pushed and polled snapshots.
  const health =
    pushed && polled ? (Date.parse(pushed.checked_at) >= Date.parse(polled.checked_at) ? pushed : polled) : (pushed ?? polled);
  const now = useNow();

  return (
    <section>
      <PageHeader
        title="System health"
        aside={<LiveDot state={socket.status === "open" ? "live" : socket.status === "closed" ? "offline" : "reconnecting"} detail={socket.status === "open" ? "updates every 5 s" : undefined} />}
      >
        Aggregated from each service&apos;s Prometheus metrics by the API.
      </PageHeader>

      {result.state === "error" && !health && <ErrorNote message={result.message} />}
      {!health ? (
        result.state === "loading" ? <LoadingBlock label="Loading system health" rows={3} /> : null
      ) : (
        <div className="space-y-6">
          <StatusBanner health={health} />
          <Tiles health={health} now={now} />
          <Card title="Events per second" subtitle="Worker throughput since you opened this page (sliding 60 s window).">
            <Trace history={history} />
          </Card>
          <div>
            <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-ink-muted">Services</h2>
            <ul className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
              {Object.entries(health.services)
                .sort(([a], [b]) => order(a) - order(b))
                .map(([name, s]) => (
                  <li key={name}>
                    <ServiceCard name={name} service={s} />
                  </li>
                ))}
            </ul>
          </div>
        </div>
      )}
    </section>
  );
}

function order(name: string) {
  const i = SERVICE_ORDER.indexOf(name);
  return i < 0 ? SERVICE_ORDER.length : i;
}

function StatusBanner({ health }: { health: SystemHealth }) {
  const level = health.status === "ok" ? "low" : health.status === "degraded" ? "medium" : "high";
  const text =
    health.status === "ok"
      ? "All systems operational"
      : health.status === "degraded"
        ? `Degraded: ${health.services_down.map((s) => SERVICE_LABEL[s] ?? s).join(", ")} not responding`
        : "Down: the database is unreachable";
  const tone = { low: "var(--color-sev-low)", medium: "var(--color-sev-medium)", high: "var(--color-sev-high)" }[level];
  return (
    <div
      role="status"
      className="flex flex-wrap items-center gap-3 rounded-lg border px-4 py-3"
      style={{ borderColor: `color-mix(in oklab, ${tone} 45%, transparent)`, background: `color-mix(in oklab, ${tone} 9%, transparent)` }}
    >
      <SeverityIcon severity={level} size={12} />
      <span className="font-medium">{text}</span>
      <span className="ml-auto text-xs text-ink-muted">checked {formatDateTime(health.checked_at)}</span>
    </div>
  );
}

function Tiles({ health, now }: { health: SystemHealth; now: number | null }) {
  const lastMs = health.last_event_time ? Date.parse(health.last_event_time) : null;
  const stale = lastMs !== null && now !== null && now - lastMs > STALE_EVENT_MS;
  const num = (v: number | null, f: (x: number) => string) => (v === null ? "n/a" : f(v));
  return (
    <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
      <StatTile label="Events / sec" value={num(health.events_per_sec, (v) => v.toFixed(1))} detail="consumed by the worker" />
      <StatTile label="Consumer lag" value={num(health.consumer_lag, (v) => Math.round(v).toLocaleString())} detail="records behind" />
      <StatTile label="p95 latency" value={num(health.p95_latency_seconds, formatSeconds)} detail={health.consumer_lag ? "produced → stored (includes backlog)" : "produced → stored"} />
      <StatTile label="Errors" value={health.errors_total.toLocaleString()} detail="since services started" />
      <StatTile
        label="Last event"
        value={health.last_event_time === null ? "n/a" : now === null ? "…" : timeAgo(health.last_event_time, now)}
        detail={stale ? "No new edits for over 2 minutes" : "newest edit from the stream"}
        status={stale ? <SeverityIcon severity="medium" /> : undefined}
      />
    </div>
  );
}

function Trace({ history }: { history: { t: number; eps: number | null }[] }) {
  if (history.length < 2) {
    return <p className="py-6 text-center text-sm text-ink-muted">Collecting samples… the trace starts with the next updates.</p>;
  }
  const fmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  return (
    <div className="h-48">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={history} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis type="number" dataKey="t" scale="time" domain={["dataMin", "dataMax"]} tickFormatter={(v: number) => fmt.format(v)} tick={axisTick} stroke={AXIS} minTickGap={40} />
          <YAxis tick={axisTick} stroke={AXIS} width={36} domain={[0, (max: number) => Math.max(1, Math.ceil(max))]} />
          <Tooltip
            cursor={{ stroke: AXIS }}
            content={({ active, payload }) => {
              const p = active ? (payload?.[0]?.payload as { t: number; eps: number | null } | undefined) : undefined;
              return p ? <TooltipBox title={fmt.format(p.t)} rows={[{ name: "Events/sec", value: p.eps === null ? "n/a" : p.eps.toFixed(2), color: SERIES_DARK[0] }]} /> : null;
            }}
          />
          <Line type="monotone" dataKey="eps" stroke={SERIES_DARK[0]} strokeWidth={2} dot={false} isAnimationActive={false} connectNulls={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

const METRIC_LABEL: Record<string, string> = {
  ingestor_stream_connected: "Stream connected",
  ingestor_events_out_total: "Edits produced",
  ingestor_reconnects_total: "Reconnects",
  worker_edits_scored_total: "Edits scored",
  worker_flags_published_total: "Flags published",
  worker_edit_wars_active: "Active edit wars",
  model_version: "Model",
  labeler_backlog: "Backlog",
  labeler_labels_written_total: "Labels written",
  labeler_last_success_timestamp_seconds: "Last run",
  latency_ms: "Query latency",
  errors_total: "Errors",
};

function formatMetric(key: string, v: number | string | null): string {
  if (v === null) return "n/a";
  if (typeof v === "string") return v;
  if (key === "ingestor_stream_connected") return v ? "yes" : "no";
  if (key === "latency_ms") return `${v.toFixed(1)} ms`;
  if (key.endsWith("timestamp_seconds")) return v ? formatDateTime(new Date(v * 1000).toISOString()) : "never";
  return Math.round(v).toLocaleString();
}

function ServiceCard({ name, service }: { name: string; service: ServiceHealth }) {
  const shown = Object.entries(service.metrics).filter(([k]) => k in METRIC_LABEL);
  return (
    <div className="h-full rounded-lg border border-line bg-console-surface p-4" style={!service.up ? { boxShadow: "inset 3px 0 0 var(--color-sev-high)" } : undefined}>
      <div className="flex items-center justify-between gap-2">
        <h3 className="font-medium">{SERVICE_LABEL[name] ?? name}</h3>
        <span className="inline-flex items-center gap-1.5 text-xs font-medium">
          <SeverityIcon severity={service.up ? "low" : "high"} />
          {service.up ? "Up" : "Down"}
        </span>
      </div>
      <p className="mt-1 text-xs text-ink-muted">
        {service.up ? `Uptime ${formatUptime(service.uptime_seconds)}` : (service.error ?? "Not responding")}
      </p>
      {shown.length > 0 && (
        <dl className="mt-3 grid grid-cols-2 gap-x-3 gap-y-1.5 text-xs">
          {shown.map(([k, v]) => (
            <div key={k} className="min-w-0">
              <dt className="text-ink-muted">{METRIC_LABEL[k]}</dt>
              <dd className="truncate font-mono text-ink" title={String(v)}>
                {formatMetric(k, v)}
              </dd>
            </div>
          ))}
        </dl>
      )}
    </div>
  );
}
