"use client";

/**
 * Live feed (SPEC §11.1): the stream of scored edits, flagged ones highlighted.
 *
 * Two sources, merged by rev_id (lib/feed.ts):
 * - REST /api/edits/live, polled every FEED_POLL_MS: the whole stream. The
 *   WebSocket only carries flags, and ~2 edits/s is cheap to poll.
 * - WebSocket channel "flagged": a flag shows up the moment it is published.
 * Pause keeps both running but holds new rows back ("N new") until Resume,
 * so the list stops moving under the reader's cursor.
 */
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useEffectEvent, useState } from "react";

import { LiveDot, type LiveState } from "@/components/LiveDot";
import { SeverityBadge } from "@/components/SeverityBadge";
import { useLiveSocket } from "@/hooks/useLiveSocket";
import { api, type LiveFilters } from "@/lib/api/client";
import { FEED_MAX_ROWS, FEED_POLL_MS } from "@/lib/config";
import { type FeedEdit, fromFlag, fromScored, matchesFilters, mergeEdits } from "@/lib/feed";
import { formatDelta, formatTime } from "@/lib/format";
import { severityOf } from "@/lib/severity";

const MIN_SCORES = [0, 0.3, 0.5, 0.7, 0.9];
const NO_FILTERS: LiveFilters = { flaggedOnly: false, anonOnly: false, minScore: 0 };

export function LiveFeed() {
  const [filters, setFilters] = useState<LiveFilters>(NO_FILTERS);
  const [rows, setRows] = useState<FeedEdit[]>([]);
  const [held, setHeld] = useState<FeedEdit[]>([]);
  const [paused, setPaused] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [pollFailed, setPollFailed] = useState(false);

  // Plain function: both callers (the socket's handler and the poll effect
  // event) run it from the latest render, so it sees current filters/pause.
  function ingest(incoming: FeedEdit[]) {
    const matching = incoming.filter((e) => matchesFilters(e, filters));
    if (paused) setHeld((h) => mergeEdits(h, matching, FEED_MAX_ROWS));
    else setRows((r) => mergeEdits(r, matching, FEED_MAX_ROWS));
  }

  const socket = useLiveSocket(["flagged"], (msg) => {
    if (msg.channel === "flagged") ingest([fromFlag(msg.data)]);
  });

  // State is only set in the request's callbacks (never synchronously in the effect).
  const poll = useEffectEvent((signal: AbortSignal) =>
    api.liveEdits(filters, 100, signal).then(
      (out) => {
        ingest(out.edits.map(fromScored));
        setPollFailed(false);
        setLoaded(true);
      },
      (err: Error) => {
        if (err.name === "AbortError") return;
        setPollFailed(true);
        setLoaded(true);
      },
    ),
  );

  // (Re)start polling whenever the filters change; the server filters too,
  // so a strict filter still fills the page.
  useEffect(() => {
    const controller = new AbortController();
    void poll(controller.signal);
    const timer = setInterval(() => {
      if (!document.hidden) void poll(controller.signal);
    }, FEED_POLL_MS);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [filters]);

  function changeFilters(next: Partial<LiveFilters>) {
    setFilters((f) => ({ ...f, ...next }));
    setRows([]);
    setHeld([]);
    setLoaded(false);
  }

  function togglePause() {
    if (paused) {
      setRows((r) => mergeEdits(r, held, FEED_MAX_ROWS));
      setHeld([]);
    }
    setPaused(!paused);
  }

  const shown = new Set(rows.map((r) => r.rev_id));
  const newCount = held.filter((h) => !shown.has(h.rev_id)).length;
  const liveState: LiveState = paused
    ? "paused"
    : pollFailed
      ? "offline"
      : socket.status === "open"
        ? "live"
        : socket.status === "connecting"
          ? "connecting"
          : "reconnecting";
  const liveDetail =
    liveState === "offline"
      ? "API unreachable, retrying"
      : liveState === "reconnecting" && socket.retryInMs !== null
        ? `flags stream, retry in ${Math.ceil(socket.retryInMs / 1000)}s`
        : undefined;

  return (
    <section aria-labelledby="feed-title">
      <div className="mb-4 flex flex-wrap items-center gap-x-6 gap-y-3">
        <div className="flex items-center gap-4">
          <h1 id="feed-title" className="text-xl font-semibold">
            Live feed
          </h1>
          <LiveDot state={liveState} detail={liveDetail} />
        </div>

        <div className="flex flex-wrap items-center gap-2 text-sm" role="group" aria-label="Filters">
          <Toggle pressed={filters.flaggedOnly} onClick={() => changeFilters({ flaggedOnly: !filters.flaggedOnly })}>
            Flagged only
          </Toggle>
          <Toggle pressed={filters.anonOnly} onClick={() => changeFilters({ anonOnly: !filters.anonOnly })}>
            Anonymous only
          </Toggle>
          <label className="flex items-center gap-2 text-ink-muted">
            Min score
            <select
              value={filters.minScore}
              onChange={(e) => changeFilters({ minScore: Number(e.target.value) })}
              className="rounded-md bg-console-raised px-2 py-1.5 font-mono text-ink ring-1 ring-line"
            >
              {MIN_SCORES.map((s) => (
                <option key={s} value={s}>
                  {s === 0 ? "any" : `≥ ${s.toFixed(1)}`}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="ml-auto flex items-center gap-3">
          {paused && newCount > 0 && (
            <span className="text-sm text-ink-muted" aria-live="polite">
              {newCount} new
            </span>
          )}
          <button
            type="button"
            onClick={togglePause}
            aria-pressed={paused}
            className="rounded-md bg-console-raised px-3 py-1.5 text-sm font-medium text-ink ring-1 ring-line-strong hover:bg-line"
          >
            {paused ? "Resume" : "Pause"}
          </button>
        </div>
      </div>

      <FeedTable
        rows={rows}
        loaded={loaded}
        filtered={filters.flaggedOnly || filters.anonOnly || filters.minScore > 0}
      />
    </section>
  );
}

function Toggle({ pressed, onClick, children }: { pressed: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      onClick={onClick}
      className={`rounded-md px-3 py-1.5 ring-1 ring-inset ${pressed ? "bg-sev-info/15 text-ink ring-sev-info/60" : "text-ink-muted ring-line hover:text-ink"}`}
    >
      {pressed && <span aria-hidden="true">✓ </span>}
      {children}
    </button>
  );
}

const ROW_TONE: Record<string, string> = {
  high: "var(--color-sev-high)",
  medium: "var(--color-sev-medium)",
};

function FeedTable({ rows, loaded, filtered }: { rows: FeedEdit[]; loaded: boolean; filtered: boolean }) {
  const router = useRouter();
  if (rows.length === 0) {
    return (
      <div className="rounded-lg border border-line bg-console-surface px-4 py-10 text-center text-sm text-ink-muted">
        {!loaded ? "Waiting for edits…" : filtered ? "No recent edits match these filters." : "No scored edits yet. Is the worker running?"}
      </div>
    );
  }
  return (
    <div className="overflow-hidden rounded-lg border border-line bg-console-surface">
      <table className="w-full table-fixed text-left text-sm">
        <caption className="sr-only">Recent edits, newest first</caption>
        <thead className="border-b border-line text-xs text-ink-muted">
          <tr>
            <th scope="col" className="w-20 px-2 py-2 font-medium sm:w-24 sm:px-3">Time (local)</th>
            <th scope="col" className="w-32 px-2 py-2 font-medium sm:w-36 sm:px-3">Severity</th>
            <th scope="col" className="px-3 py-2 font-medium">Page</th>
            <th scope="col" className="hidden w-44 px-3 py-2 font-medium md:table-cell">Editor</th>
            <th scope="col" className="w-16 px-2 py-2 text-right font-medium sm:w-20 sm:px-3">Bytes</th>
            <th scope="col" className="hidden px-3 py-2 font-medium lg:table-cell">Summary</th>
          </tr>
        </thead>
        <tbody className="font-mono text-[13px]">
          {rows.map((e) => {
            const tone = ROW_TONE[severityOf(e.final_score, e.flagged)] ?? null;
            return (
              <tr
                key={e.rev_id}
                onClick={() => router.push(`/edits/${e.rev_id}`)}
                className="cursor-pointer border-b border-line/70 last:border-0 hover:bg-console-raised"
                style={
                  tone
                    ? {
                        background: `color-mix(in oklab, ${tone} 7%, transparent)`,
                        boxShadow: `inset 3px 0 0 ${tone}`,
                      }
                    : undefined
                }
              >
                <td className="px-3 py-2 text-ink-muted tabular">
                  <time dateTime={e.ts}>{formatTime(e.ts)}</time>
                </td>
                <td className="px-3 py-2">
                  <SeverityBadge score={e.final_score} flagged={e.flagged} />
                </td>
                <td className="truncate px-3 py-2 font-sans">
                  <Link
                    href={`/edits/${e.rev_id}`}
                    onClick={(ev) => ev.stopPropagation()}
                    className="text-ink hover:underline"
                  >
                    {e.page_title}
                  </Link>
                  {e.is_revert && <Tag>revert</Tag>}
                </td>
                <td className="hidden px-3 py-2 text-ink-muted md:table-cell">
                  <span className="flex min-w-0 items-center">
                    <span className="truncate">{e.user_name ?? <span className="italic">hidden</span>}</span>
                    {e.user_is_anon && <Tag>anon</Tag>}
                    {e.user_is_bot && <Tag>bot</Tag>}
                  </span>
                </td>
                <td
                  className={`px-3 py-2 text-right tabular ${e.byte_delta < -500 ? "font-semibold text-ink" : "text-ink-muted"}`}
                >
                  {formatDelta(e.byte_delta)}
                </td>
                <td className="hidden truncate px-3 py-2 text-ink-muted lg:table-cell" title={e.comment}>
                  {e.comment || <span className="text-ink-faint italic">no summary</span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Tag({ children }: { children: React.ReactNode }) {
  return (
    <span className="ml-2 shrink-0 rounded bg-console-raised px-1 py-px font-sans text-[10px] font-medium uppercase tracking-wide text-ink-muted ring-1 ring-line">
      {children}
    </span>
  );
}
