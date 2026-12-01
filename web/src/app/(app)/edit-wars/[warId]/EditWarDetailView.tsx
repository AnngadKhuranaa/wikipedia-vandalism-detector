"use client";

import Link from "next/link";
import { use } from "react";
import { ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, CartesianGrid } from "recharts";

import { DataTable } from "@/components/charts/DataTable";
import { Legend } from "@/components/charts/Legend";
import { TooltipBox } from "@/components/charts/ChartTooltip";
import { AXIS, GRID, SERIES_DARK, axisTick } from "@/components/charts/theme";
import { SeverityIcon } from "@/components/SeverityBadge";
import { Card, EmptyState, ErrorNote, LoadingBlock } from "@/components/States";
import { useNow } from "@/hooks/useNow";
import { dataOf, usePolling } from "@/hooks/usePolling";
import { ApiError, api, type EditWarDetail, type TimelineEdit } from "@/lib/api/client";
import { formatDelta, formatTime, wikipediaPageUrl } from "@/lib/format";
import { formatDuration, timeAgo } from "@/lib/time";
import { assignLanes, type Lane, laneOf, OTHERS, wikipediaHistoryUrl } from "@/lib/wars";

const OTHERS_COLOR = "#6b7485";

export function EditWarDetailView({ params }: { params: Promise<{ warId: string }> }) {
  const id = Number(use(params).warId);
  const valid = Number.isSafeInteger(id) && id > 0;
  const { result } = usePolling(
    (signal) => (valid ? api.editWar(id, signal) : Promise.reject(new ApiError(404, "not an edit war id"))),
    30_000,
    [id],
  );
  const war = dataOf(result);
  const now = useNow();

  if (result.state === "loading") return <LoadingBlock label="Loading edit war" />;
  if (!war) {
    return (
      <EmptyState title="Edit war not found">
        <Link href="/edit-wars" className="text-sev-info hover:underline">
          Back to edit wars
        </Link>
      </EmptyState>
    );
  }

  const active = war.status === "ACTIVE";
  const lanes = assignLanes(war.users, SERIES_DARK, OTHERS_COLOR);
  const started = Date.parse(war.started_at);
  const last = Date.parse(war.last_activity_at);

  return (
    <article className="space-y-6">
      <header className="space-y-3">
        <Link href="/edit-wars" className="text-sm text-ink-muted hover:text-ink">
          ← Edit wars
        </Link>
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-2xl font-semibold tracking-tight">{war.page_title}</h1>
          <span className="inline-flex items-center gap-1.5 rounded-md bg-console-raised px-2 py-0.5 text-xs font-medium ring-1 ring-line">
            <SeverityIcon severity={active ? "high" : "low"} />
            {active ? "Active" : "Cooled"}
          </span>
        </div>
        <div className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
          <a href={wikipediaHistoryUrl(war.page_title)} target="_blank" rel="noreferrer" className="font-medium text-sev-info hover:underline">
            Page history on Wikipedia ↗
          </a>
          <a href={wikipediaPageUrl(war.page_title)} target="_blank" rel="noreferrer" className="text-ink-muted hover:text-ink hover:underline">
            Article ↗
          </a>
        </div>
        {result.state === "error" && <ErrorNote message={result.message} stale />}
        <dl className="grid grid-cols-2 gap-4 rounded-lg border border-line bg-console-surface p-4 text-sm sm:grid-cols-4">
          <Fact label="Reverts">
            <span className="text-2xl font-semibold">{war.revert_count}</span>
          </Fact>
          <Fact label={active ? "Running for" : "Lasted"}>
            <span className="font-mono tabular">
              {active ? (now === null ? "…" : formatDuration(now - started)) : formatDuration(last - started)}
            </span>
          </Fact>
          <Fact label="Last revert">{now === null ? "…" : timeAgo(war.last_activity_at, now)}</Fact>
          <Fact label="Between">
            {war.users.length} users
          </Fact>
        </dl>
      </header>

      <Card title="Who reverted whom" subtitle="Each lane is one user; ◆ marks a revert, ● any other edit.">
        <SwimLanes war={war} lanes={lanes} />
      </Card>

      <Card title="Timeline" subtitle="Every edit on the page from an hour before the war to its last revert.">
        <Timeline edits={war.timeline} lanes={lanes} />
      </Card>
    </article>
  );
}

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <dt className="text-xs text-ink-muted">{label}</dt>
      <dd className="mt-0.5 text-ink">{children}</dd>
    </div>
  );
}

interface Point {
  t: number;
  lane: number;
  edit: TimelineEdit;
}

function Mark({ cx, cy, fill, payload }: { cx?: number; cy?: number; fill?: string; payload?: Point }) {
  if (cx === undefined || cy === undefined) return <g />;
  const ring = { stroke: "#11151c", strokeWidth: 2 };
  return payload?.edit.is_revert ? (
    <path d={`M${cx} ${cy - 7} L${cx + 7} ${cy} L${cx} ${cy + 7} L${cx - 7} ${cy} Z`} fill={fill} {...ring} />
  ) : (
    <circle cx={cx} cy={cy} r={4.5} fill={fill} {...ring} />
  );
}

function SwimLanes({ war, lanes }: { war: EditWarDetail; lanes: Lane[] }) {
  if (war.timeline.length === 0) return <p className="text-sm text-ink-muted">No edits stored for this window.</p>;
  // Only lanes with edits get a row; colour still comes from the full lane list.
  const laneIdx = war.timeline.map((e) => laneOf(e.user_name, lanes));
  const usedIdx = lanes.map((_, i) => i).filter((i) => laneIdx.includes(i));
  const used = usedIdx.map((i) => lanes[i]);
  const points: Point[] = war.timeline.map((e, k) => ({ t: Date.parse(e.ts), lane: usedIdx.indexOf(laneIdx[k]), edit: e }));
  const fmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });
  return (
    <div>
      <Legend items={used.map((l) => ({ name: l.name, color: l.color }))} />
      <div className="mt-3" style={{ height: 56 + used.length * 44 }}>
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 8, right: 16, bottom: 4, left: 4 }}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis
              type="number"
              dataKey="t"
              domain={["dataMin", "dataMax"]}
              tickFormatter={(v: number) => fmt.format(v)}
              tick={axisTick}
              stroke={AXIS}
              scale="time"
            />
            <YAxis
              type="number"
              dataKey="lane"
              domain={[-0.5, used.length - 0.5]}
              ticks={used.map((_, i) => i)}
              tick={({ x, y, payload }) => {
                const name = used[Number(payload.value)]?.name ?? "";
                return (
                  <text x={x} y={y} dy={4} textAnchor="end" fill={axisTick.fill} fontSize={axisTick.fontSize}>
                    <title>{name}</title>
                    {truncate(name, 18)}
                  </text>
                );
              }}
              stroke={AXIS}
              width={120}
              reversed
              interval={0}
            />
            <Tooltip
              cursor={false}
              content={({ active, payload }) => {
                const p = active ? (payload?.[0]?.payload as Point | undefined) : undefined;
                if (!p) return null;
                return (
                  <TooltipBox
                    title={`${formatTime(p.edit.ts)} · ${p.edit.user_name ?? "hidden"}`}
                    rows={[
                      { name: p.edit.is_revert ? "Revert" : "Edit", value: `${formatDelta(p.edit.byte_delta)} B`, color: used[p.lane].color },
                      ...(p.edit.comment ? [{ name: "Summary", value: truncate(p.edit.comment, 40) }] : []),
                    ]}
                  />
                );
              }}
            />
            {used.map((lane, i) => (
              <Scatter
                key={lane.name}
                name={lane.name}
                data={points.filter((p) => p.lane === i)}
                fill={lane.color}
                shape={(props: unknown) => <Mark {...(props as object)} />}
                isAnimationActive={false}
              />
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <DataTable
        caption="Edits in the war window"
        columns={["Time", "User", "Kind", "Bytes"]}
        rows={points.map((p) => [formatTime(p.edit.ts), p.edit.user_name ?? "hidden", p.edit.is_revert ? "revert" : "edit", formatDelta(p.edit.byte_delta)])}
      />
    </div>
  );
}

function Timeline({ edits, lanes }: { edits: TimelineEdit[]; lanes: Lane[] }) {
  if (edits.length === 0) return <p className="text-sm text-ink-muted">No edits stored for this window.</p>;
  return (
    <ol className="relative space-y-1 border-l border-line pl-5">
      {edits.map((e) => {
        const lane = lanes[laneOf(e.user_name, lanes)];
        return (
          <li key={e.rev_id} className="relative py-1.5">
            <span
              aria-hidden="true"
              className={`absolute -left-[26px] top-3 size-2.5 ${e.is_revert ? "rotate-45 rounded-[2px]" : "rounded-full"}`}
              style={{ background: lane.color, boxShadow: "0 0 0 2px var(--color-console-surface)" }}
            />
            <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5 text-sm">
              <time dateTime={e.ts} className="font-mono text-xs text-ink-muted tabular">
                {formatTime(e.ts)}
              </time>
              <span className="font-mono text-ink">{e.user_name ?? "hidden"}</span>
              {lane.name === OTHERS && <span className="text-xs text-ink-faint">(not in the war)</span>}
              {e.is_revert && (
                <span className="rounded bg-sev-high/15 px-1.5 py-px text-[11px] font-medium uppercase tracking-wide text-ink ring-1 ring-sev-high/40">
                  revert{e.revert_method ? ` · ${e.revert_method}` : ""}
                </span>
              )}
              <span className="font-mono text-xs text-ink-muted tabular">{formatDelta(e.byte_delta)} B</span>
              <Link href={`/edits/${e.rev_id}`} className="ml-auto text-xs text-sev-info hover:underline">
                details
              </Link>
            </div>
            {e.comment && <p className="mt-0.5 truncate font-mono text-xs text-ink-muted" title={e.comment}>{e.comment}</p>}
          </li>
        );
      })}
    </ol>
  );
}

function truncate(s: string, n: number) {
  return s.length > n ? `${s.slice(0, n - 1)}…` : s;
}
