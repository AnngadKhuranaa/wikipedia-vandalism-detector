"use client";

/**
 * Edit wars (SPEC §11.3): active wars as cards with a live timer. REST for the
 * list (polled), the "edit_wars" WebSocket channel triggers an immediate
 * refetch when the detector publishes a change.
 */
import Link from "next/link";
import { useState } from "react";

import { LiveDot } from "@/components/LiveDot";
import { SeverityIcon } from "@/components/SeverityBadge";
import { EmptyState, ErrorNote, LoadingBlock, PageHeader } from "@/components/States";
import { useLiveSocket } from "@/hooks/useLiveSocket";
import { useNow } from "@/hooks/useNow";
import { dataOf, usePolling } from "@/hooks/usePolling";
import { api, type EditWarOut, type WarStatus } from "@/lib/api/client";
import { formatDuration, timeAgo } from "@/lib/time";

export function EditWarsView() {
  const [status, setStatus] = useState<WarStatus>("ACTIVE");
  const { result, reload } = usePolling((signal) => api.editWars(status, signal), 30_000, [status]);
  const socket = useLiveSocket(["edit_wars"], () => reload());
  const wars = dataOf(result);

  return (
    <section>
      <PageHeader
        title="Edit wars"
        aside={<LiveDot state={socket.status === "open" ? "live" : socket.status === "closed" ? "offline" : "reconnecting"} />}
      >
        Users reverting each other: at least 3 reverts on one page within an hour, between at least two users who
        each revert and get reverted. A war cools after 2 hours without one.
      </PageHeader>

      <div role="tablist" aria-label="War status" className="mb-5 inline-flex rounded-lg bg-console-surface p-1 ring-1 ring-line">
        {(["ACTIVE", "COOLED"] as const).map((s) => (
          <button
            key={s}
            role="tab"
            type="button"
            aria-selected={status === s}
            onClick={() => setStatus(s)}
            className={`rounded-md px-4 py-1.5 text-sm ${status === s ? "bg-console-raised font-medium text-ink" : "text-ink-muted hover:text-ink"}`}
          >
            {s === "ACTIVE" ? "Active" : "Cooled"}
            {status === s && wars && <span className="ml-2 font-mono text-xs text-ink-muted">{wars.length}</span>}
          </button>
        ))}
      </div>

      {result.state === "error" && <div className="mb-4"><ErrorNote message={result.message} stale={!!wars} /></div>}
      {result.state === "loading" ? (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          <LoadingBlock label="Loading edit wars" rows={1} />
          <LoadingBlock label="" rows={1} className="hidden md:block" />
          <LoadingBlock label="" rows={1} className="hidden xl:block" />
        </div>
      ) : !wars || wars.length === 0 ? (
        <EmptyState title={status === "ACTIVE" ? "No active edit wars right now" : "No cooled edit wars yet"}>
          {status === "ACTIVE"
            ? "Good news for Wikipedia. Wars appear here the moment the detector finds one."
            : "Wars move here after two quiet hours."}
        </EmptyState>
      ) : (
        <ul className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {wars.map((w) => (
            <li key={w.id}>
              <WarCard war={w} />
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function WarCard({ war }: { war: EditWarOut }) {
  const now = useNow();
  const active = war.status === "ACTIVE";
  const started = Date.parse(war.started_at);
  const last = Date.parse(war.last_activity_at);
  return (
    <Link
      href={`/edit-wars/${war.id}`}
      className="block h-full rounded-lg border border-line bg-console-surface p-5 transition-colors hover:border-line-strong hover:bg-console-raised/40"
      style={active ? { boxShadow: "inset 3px 0 0 var(--color-sev-high)" } : undefined}
    >
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="inline-flex items-center gap-1.5 font-medium text-ink">
          <SeverityIcon severity={active ? "high" : "low"} />
          {active ? "Active" : "Cooled"}
        </span>
        <span className="font-mono text-ink-muted tabular">
          {active
            ? now !== null && <>running {formatDuration(now - started)}</>
            : <>lasted {formatDuration(last - started)}</>}
        </span>
      </div>
      <h2 className="mt-3 line-clamp-2 text-lg font-semibold leading-snug text-ink">{war.page_title}</h2>
      <p className="mt-2 flex flex-wrap items-center gap-1.5 text-sm">
        {war.users.map((u, i) => (
          <span key={u} className="inline-flex items-center gap-1.5">
            {i > 0 && <span className="text-xs text-ink-faint">vs</span>}
            <span className="max-w-[12rem] truncate rounded bg-console-raised px-1.5 py-0.5 font-mono text-xs text-ink ring-1 ring-line">
              {u}
            </span>
          </span>
        ))}
      </p>
      <div className="mt-4 flex items-end justify-between gap-3">
        <p>
          <span className="text-3xl font-semibold tracking-tight text-ink">{war.revert_count}</span>
          <span className="ml-1.5 text-sm text-ink-muted">reverts</span>
        </p>
        <p className="text-right text-xs text-ink-muted">
          last revert
          <br />
          <span className="text-ink">{now === null ? "…" : timeAgo(war.last_activity_at, now)}</span>
        </p>
      </div>
    </Link>
  );
}
