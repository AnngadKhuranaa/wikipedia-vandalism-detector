/**
 * Live feed rows: one shape for edits from REST (/edits/live) and flags from
 * the WebSocket, merged by rev_id.
 */
import type { LiveFilters, ScoredEdit } from "@/lib/api/client";
import type { FlaggedEditMessage } from "@/lib/api/live";

export interface FeedEdit {
  rev_id: number;
  ts: string;
  page_title: string;
  user_name: string | null;
  user_is_anon: boolean;
  user_is_bot: boolean;
  is_minor: boolean;
  is_revert: boolean;
  byte_delta: number;
  comment: string;
  final_score: number | null;
  flagged: boolean;
  model_version: string | null;
}

export function fromScored(e: ScoredEdit): FeedEdit {
  return {
    rev_id: e.rev_id,
    ts: normaliseTs(e.ts),
    page_title: e.page_title,
    user_name: e.user_name,
    user_is_anon: e.user_is_anon,
    user_is_bot: e.user_is_bot,
    is_minor: e.is_minor,
    is_revert: e.is_revert,
    byte_delta: e.byte_delta,
    comment: e.comment,
    final_score: e.final_score,
    flagged: e.flagged,
    model_version: e.model_version,
  };
}

/** A flag only carries some fields; the rest are filled in when REST sees the edit. */
export function fromFlag(f: FlaggedEditMessage): FeedEdit {
  return {
    rev_id: f.rev_id,
    ts: normaliseTs(f.ts),
    page_title: f.page_title,
    user_name: f.user_name,
    user_is_anon: f.user_is_anon,
    user_is_bot: false,
    is_minor: false,
    is_revert: false,
    byte_delta: f.byte_delta,
    comment: f.comment,
    final_score: f.final_score,
    flagged: true,
    model_version: f.model_version,
  };
}

export function matchesFilters(e: FeedEdit, f: LiveFilters): boolean {
  if (f.flaggedOnly && !e.flagged) return false;
  if (f.anonOnly && !e.user_is_anon) return false;
  if (f.minScore > 0 && (e.final_score ?? 0) < f.minScore) return false;
  return true;
}

function newerFirst(a: FeedEdit, b: FeedEdit): number {
  return b.ts.localeCompare(a.ts) || b.rev_id - a.rev_id;
}

/**
 * Merge incoming rows into the feed: one row per rev_id, newest first, at
 * most `cap` rows. The incoming row wins: REST rows always carry the edit's
 * latest score, and they fill in the fields a WebSocket flag lacks.
 */
export function mergeEdits(existing: FeedEdit[], incoming: FeedEdit[], cap: number): FeedEdit[] {
  if (incoming.length === 0) return existing;
  const byRev = new Map(existing.map((e) => [e.rev_id, e]));
  for (const row of incoming) byRev.set(row.rev_id, row);
  return [...byRev.values()].sort(newerFirst).slice(0, cap);
}

/** One timestamp format for both sources, so string order is time order. */
export function normaliseTs(iso: string): string {
  return new Date(iso).toISOString();
}
