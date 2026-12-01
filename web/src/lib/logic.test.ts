import { describe, expect, it } from "vitest";

import { safeNext } from "@/app/(app)/login/LoginForm";
import { parseLiveMessage } from "@/lib/api/live";
import { backoffDelay } from "@/lib/backoff";
import { featureLabel, featureValue } from "@/lib/features";
import { type FeedEdit, fromFlag, matchesFilters, mergeEdits } from "@/lib/feed";
import { formatDelta, formatSigned } from "@/lib/format";
import { severityOf } from "@/lib/severity";

const edit = (rev_id: number, ts: string, over: Partial<FeedEdit> = {}): FeedEdit => ({
  rev_id,
  ts: new Date(ts).toISOString(),
  page_title: "P",
  user_name: "U",
  user_is_anon: false,
  user_is_bot: false,
  is_minor: false,
  is_revert: false,
  byte_delta: 1,
  comment: "",
  final_score: 0.1,
  flagged: false,
  model_version: "m",
  ...over,
});

describe("backoffDelay", () => {
  it("grows exponentially up to the cap", () => {
    const max = () => 1; // the top of the jitter range
    expect([0, 1, 2, 3].map((a) => backoffDelay(a, { initialMs: 500, maxMs: 3000, random: max }))).toEqual([
      500, 1000, 2000, 3000,
    ]);
    expect(backoffDelay(50, { initialMs: 500, maxMs: 3000, random: max })).toBe(3000);
  });
  it("uses full jitter", () => {
    expect(backoffDelay(3, { initialMs: 500, maxMs: 30_000, random: () => 0 })).toBe(0);
    expect(backoffDelay(3, { initialMs: 500, maxMs: 30_000, random: () => 0.5 })).toBe(2000);
  });
});

describe("mergeEdits", () => {
  it("dedupes by rev_id, newest first, capped", () => {
    const a = edit(1, "2026-11-30T10:00:00Z");
    const b = edit(2, "2026-11-30T10:00:05Z");
    const c = edit(3, "2026-11-30T10:00:05Z");
    expect(mergeEdits([a], [b, c, a], 10).map((e) => e.rev_id)).toEqual([3, 2, 1]);
    expect(mergeEdits([a, b], [c], 2).map((e) => e.rev_id)).toEqual([3, 2]);
  });
  it("lets the REST row fill in a flag's missing fields", () => {
    const flag = fromFlag({
      schema_version: 1,
      rev_id: 7,
      page_id: 1,
      page_title: "P",
      ts: "2026-11-30T10:00:00Z",
      user_name: "U",
      user_is_anon: true,
      byte_delta: -900,
      comment: "",
      model_version: "m",
      stage1_score: 0.9,
      stage2_score: null,
      final_score: 0.9,
      top_features: [],
    });
    const rest = edit(7, "2026-11-30T10:00:00.000Z", { flagged: true, final_score: 0.9, user_is_bot: true });
    const [merged] = mergeEdits([flag], [rest], 10);
    expect(merged.user_is_bot).toBe(true);
    expect(merged.flagged).toBe(true);
  });
  it("returns the same array when nothing arrives (no re-render)", () => {
    const rows = [edit(1, "2026-11-30T10:00:00Z")];
    expect(mergeEdits(rows, [], 10)).toBe(rows);
  });
});

describe("matchesFilters", () => {
  const f = { flaggedOnly: false, anonOnly: false, minScore: 0 };
  it("applies each filter", () => {
    const e = edit(1, "2026-11-30T10:00:00Z", { flagged: true, final_score: 0.6, user_is_anon: true });
    expect(matchesFilters(e, f)).toBe(true);
    expect(matchesFilters(e, { ...f, minScore: 0.7 })).toBe(false);
    expect(matchesFilters({ ...e, flagged: false }, { ...f, flaggedOnly: true })).toBe(false);
    expect(matchesFilters({ ...e, user_is_anon: false }, { ...f, anonOnly: true })).toBe(false);
  });
});

describe("parseLiveMessage", () => {
  it("accepts channel messages and skips the rest", () => {
    expect(parseLiveMessage('{"channel":"spikes","data":{"id":1}}')?.channel).toBe("spikes");
    expect(parseLiveMessage('{"channel":"hello","data":{"channels":[]}}')).toBeNull();
    expect(parseLiveMessage('{"channel":"flagged","data":null}')).toBeNull();
    expect(parseLiveMessage("not json")).toBeNull();
    expect(parseLiveMessage("[1,2]")).toBeNull();
  });
});

describe("safeNext", () => {
  it("only allows same-site paths", () => {
    expect(safeNext("/edits/12")).toBe("/edits/12");
    expect(safeNext(null)).toBe("/");
    expect(safeNext("//evil.example")).toBe("/");
    expect(safeNext("/\\evil.example")).toBe("/");
    expect(safeNext("https://evil.example")).toBe("/");
  });
});

describe("severity and formatting", () => {
  it("follows the model's flag decision", () => {
    expect(severityOf(0.95, true)).toBe("high");
    expect(severityOf(0.55, true)).toBe("medium");
    expect(severityOf(0.95, false)).toBe("low");
    expect(severityOf(null, false)).toBe("info");
  });
  it("formats signs with a true minus", () => {
    expect(formatDelta(-1204)).toBe("−1,204");
    expect(formatDelta(12)).toBe("+12");
    expect(formatSigned(-0.1)).toBe("−0.10");
    expect(formatSigned(0.4219)).toBe("+0.42");
  });
  it("labels features for people", () => {
    expect(featureLabel("user_is_anon")).toBe("Anonymous editor");
    expect(featureValue("user_is_anon", 1)).toBe("yes");
    expect(featureValue("relative_change", -0.95)).toBe("-95%");
    expect(featureValue("byte_delta", 30)).toBe("+30 B");
    expect(featureLabel("brand_new_feature")).toBe("brand new feature");
  });
});

describe("withColgroup", async () => {
  const { withColgroup } = await import("@/components/DiffView");
  it("adds MediaWiki's four columns once", () => {
    const out = withColgroup('<table class="diff"><tbody><tr><td>x</td></tr></tbody></table>');
    expect(out.match(/<col /g)).toHaveLength(4);
    expect(withColgroup(out)).toBe(out);
  });
});
