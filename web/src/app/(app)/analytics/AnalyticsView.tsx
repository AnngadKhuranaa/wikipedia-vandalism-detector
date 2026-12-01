"use client";

/**
 * Analytics (SPEC §11.5): edits per hour by editor class, flag rate over time,
 * the anon / registered / bot split, flag rate by hour of day. Newsroom
 * header (SPEC §12), console charts. All from the hourly continuous
 * aggregates via GET /api/analytics/hourly.
 */
import { useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { Page } from "@/components/AppShell";
import { TooltipBox } from "@/components/charts/ChartTooltip";
import { DataTable } from "@/components/charts/DataTable";
import { Legend } from "@/components/charts/Legend";
import { AXIS, GRID, SERIES_DARK, axisTick, compact, pct } from "@/components/charts/theme";
import { StatTile } from "@/components/StatTile";
import { Card, EmptyState, ErrorNote, LoadingBlock } from "@/components/States";
import { dataOf, usePolling } from "@/hooks/usePolling";
import { api, type HourlyBucket, type HourlyOut } from "@/lib/api/client";
import { timeTickLabel, timeTicks } from "@/lib/time";

const DAYS = [1, 7, 14, 30] as const;
// Fixed slot order: colour follows the class, whatever the data.
const CLASSES = [
  { key: "edits_registered", name: "Registered", color: SERIES_DARK[0] },
  { key: "edits_anon", name: "Anonymous", color: SERIES_DARK[1] },
  { key: "edits_bot", name: "Bot", color: SERIES_DARK[2] },
] as const;

export function AnalyticsView() {
  const [days, setDays] = useState<number>(7);
  const { result } = usePolling((signal) => api.hourly(days, signal), 5 * 60_000, [days]);
  const data = dataOf(result);

  return (
    <>
      <header className="theme-newsroom border-b border-paper-line">
        <div className="mx-auto flex max-w-7xl flex-wrap items-end justify-between gap-4 px-4 py-8 sm:px-6">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-paper-muted">Analytics</p>
            <h1 className="mt-2 text-4xl font-semibold">How English Wikipedia is being edited</h1>
            <p className="mt-2 max-w-2xl text-paper-muted">
              Every article edit Revert has seen, by hour. Flag rate = share of scored edits the active model flagged.
            </p>
          </div>
          <div role="radiogroup" aria-label="Time range" className="inline-flex rounded-lg bg-paper-card p-1 ring-1 ring-paper-line">
            {DAYS.map((d) => (
              <button
                key={d}
                type="button"
                role="radio"
                aria-checked={days === d}
                onClick={() => setDays(d)}
                className={`rounded-md px-3 py-1.5 text-sm ${days === d ? "bg-paper-ink font-medium text-paper" : "text-paper-muted hover:text-paper-ink"}`}
              >
                {d === 1 ? "24 h" : `${d} days`}
              </button>
            ))}
          </div>
        </div>
      </header>
      <Page>
        {result.state === "error" && <div className="mb-4"><ErrorNote message={result.message} stale={!!data} /></div>}
        {result.state === "loading" ? (
          <div className="space-y-6">
            <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
              {Array.from({ length: 4 }, (_, i) => <LoadingBlock key={i} label={i ? "" : "Loading analytics"} rows={1} />)}
            </div>
            <LoadingBlock label="" rows={2} />
          </div>
        ) : !data || data.buckets.length === 0 ? (
          <EmptyState title="No hourly data yet">
            The hourly aggregates fill in as the worker stores edits (they refresh every 30 minutes).
          </EmptyState>
        ) : (
          <Charts data={data} days={days} />
        )}
      </Page>
    </>
  );
}

function sum(buckets: HourlyBucket[], key: keyof HourlyBucket): number {
  return buckets.reduce((s, b) => s + (b[key] as number), 0);
}

function Charts({ data, days }: { data: HourlyOut; days: number }) {
  const b = data.buckets;
  const total = sum(b, "edits_total");
  const scored = sum(b, "scored");
  const flagged = sum(b, "flagged");
  const full = new Intl.DateTimeFormat(undefined, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });
  const rows = b.map((x) => ({ ...x, t: Date.parse(x.bucket) }));
  const ticks = timeTicks(rows[0].t, rows[rows.length - 1].t);
  const timeAxis = (
    <XAxis
      type="number"
      dataKey="t"
      scale="time"
      domain={["dataMin", "dataMax"]}
      ticks={ticks}
      tickFormatter={timeTickLabel}
      tick={axisTick}
      stroke={AXIS}
      minTickGap={28}
    />
  );

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatTile label="Edits" value={total.toLocaleString()} detail={`in the last ${days === 1 ? "24 hours" : `${days} days`}`} />
        <StatTile label="Flagged" value={flagged.toLocaleString()} detail={`of ${scored.toLocaleString()} scored`} />
        <StatTile label="Flag rate" value={scored ? pct(flagged / scored, 2) : "n/a"} />
        <StatTile label="Reverts" value={sum(b, "reverts").toLocaleString()} detail={total ? `${pct(sum(b, "reverts") / total)} of edits` : undefined} />
      </div>

      <Card title="Edits per hour" subtitle="By editor class, stacked.">
        <Legend items={CLASSES.map((c) => ({ name: c.name, color: c.color }))} />
        <div className="mt-3 h-72">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
              <CartesianGrid stroke={GRID} vertical={false} />
              {timeAxis}
              <YAxis tick={axisTick} stroke={AXIS} tickFormatter={(v: number) => compact.format(v)} width={44} />
              <Tooltip
                cursor={{ stroke: AXIS }}
                content={({ active, payload }) => {
                  const x = active ? (payload?.[0]?.payload as (typeof rows)[number] | undefined) : undefined;
                  return x ? (
                    <TooltipBox
                      title={full.format(x.t)}
                      rows={[
                        ...CLASSES.map((c) => ({ name: c.name, value: x[c.key].toLocaleString(), color: c.color })).reverse(),
                        { name: "Total", value: x.edits_total.toLocaleString() },
                      ]}
                    />
                  ) : null;
                }}
              />
              {CLASSES.map((c) => (
                <Area
                  key={c.key}
                  type="monotone"
                  dataKey={c.key}
                  name={c.name}
                  stackId="classes"
                  stroke={c.color}
                  strokeWidth={2}
                  fill={c.color}
                  fillOpacity={0.18}
                  isAnimationActive={false}
                />
              ))}
            </AreaChart>
          </ResponsiveContainer>
        </div>
        <DataTable
          caption="Edits per hour by class"
          columns={["Hour", "Registered", "Anonymous", "Bot", "Total"]}
          rows={rows.map((x) => [full.format(x.t), x.edits_registered, x.edits_anon, x.edits_bot, x.edits_total])}
        />
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Flag rate over time" subtitle="Flagged ÷ scored, per hour.">
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={GRID} vertical={false} />
                {timeAxis}
                <YAxis tick={axisTick} stroke={AXIS} tickFormatter={(v: number) => pct(v, 1)} width={44} />
                <Tooltip
                  cursor={{ stroke: AXIS }}
                  content={({ active, payload }) => {
                    const x = active ? (payload?.[0]?.payload as (typeof rows)[number] | undefined) : undefined;
                    return x ? (
                      <TooltipBox
                        title={full.format(x.t)}
                        rows={[
                          { name: "Flag rate", value: x.flag_rate === null ? "n/a" : pct(x.flag_rate, 2), color: SERIES_DARK[0] },
                          { name: "Flagged / scored", value: `${x.flagged} / ${x.scored}` },
                        ]}
                      />
                    ) : null;
                  }}
                />
                <Line type="monotone" dataKey="flag_rate" stroke={SERIES_DARK[0]} strokeWidth={2} dot={false} isAnimationActive={false} connectNulls={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <DataTable
            caption="Flag rate per hour"
            columns={["Hour", "Flagged", "Scored", "Rate"]}
            rows={rows.map((x) => [full.format(x.t), x.flagged, x.scored, x.flag_rate === null ? "n/a" : pct(x.flag_rate, 2)])}
          />
        </Card>

        <Card title="Flag rate by hour of day" subtitle="UTC, over the whole range.">
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.by_hour_of_day} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={GRID} vertical={false} />
                <XAxis dataKey="hour" tick={axisTick} stroke={AXIS} tickFormatter={(h: number) => String(h).padStart(2, "0")} interval={2} />
                <YAxis tick={axisTick} stroke={AXIS} tickFormatter={(v: number) => pct(v, 1)} width={44} />
                <Tooltip
                  cursor={{ fill: "rgba(255,255,255,0.04)" }}
                  content={({ active, payload }) => {
                    const h = active ? (payload?.[0]?.payload as HourlyOut["by_hour_of_day"][number] | undefined) : undefined;
                    return h ? (
                      <TooltipBox
                        title={`${String(h.hour).padStart(2, "0")}:00–${String(h.hour).padStart(2, "0")}:59 UTC`}
                        rows={[
                          { name: "Flag rate", value: h.flag_rate === null ? "n/a" : pct(h.flag_rate, 2), color: SERIES_DARK[0] },
                          { name: "Flagged / scored", value: `${h.flagged} / ${h.scored}` },
                        ]}
                      />
                    ) : null;
                  }}
                />
                <Bar dataKey="flag_rate" fill={SERIES_DARK[0]} radius={[4, 4, 0, 0]} maxBarSize={24} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <DataTable
            caption="Flag rate by hour of day"
            columns={["Hour (UTC)", "Flagged", "Scored", "Rate"]}
            rows={data.by_hour_of_day.map((h) => [String(h.hour).padStart(2, "0"), h.flagged, h.scored, h.flag_rate === null ? "n/a" : pct(h.flag_rate, 2)])}
          />
        </Card>
      </div>

      <Card title="Who edits" subtitle="Share of edits by editor class.">
        <ShareBar parts={CLASSES.map((c) => ({ name: c.name, color: c.color, value: sum(b, c.key) }))} />
      </Card>
    </div>
  );
}

/** Tall segmented bar: one whole, <= 6 parts, share printed inside each block. */
function ShareBar({ parts }: { parts: { name: string; color: string; value: number }[] }) {
  const total = parts.reduce((s, p) => s + p.value, 0);
  if (!total) return <p className="text-sm text-ink-muted">No edits in this range.</p>;
  return (
    <div>
      <div
        className="flex h-7 w-full gap-0.5"
        role="img"
        aria-label={parts.map((p) => `${p.name} ${pct(p.value / total)} (${p.value.toLocaleString()})`).join(", ")}
      >
        {parts.filter((p) => p.value > 0).map((p) => {
          const share = p.value / total;
          return (
            <div
              key={p.name}
              title={`${p.name}: ${pct(share)} (${p.value.toLocaleString()})`}
              className="flex items-center overflow-hidden rounded px-2 text-xs font-semibold text-white"
              style={{ width: `${share * 100}%`, background: p.color }}
            >
              {share >= 0.08 && <span>{pct(share, 0)}</span>}
            </div>
          );
        })}
      </div>
      <div className="mt-3">
        <Legend items={parts.map((p) => ({ name: `${p.name} · ${p.value.toLocaleString()}`, color: p.color }))} />
      </div>
    </div>
  );
}
