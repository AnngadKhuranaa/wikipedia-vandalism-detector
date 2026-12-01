import { describe, expect, it } from "vitest";

import { precisionAtK } from "@/lib/api/metrics";
import { formatDuration, formatUptime, timeAgo } from "@/lib/time";
import { assignLanes, laneOf, OTHERS } from "@/lib/wars";

describe("time", () => {
  it("formats durations at each scale", () => {
    expect(formatDuration(42_000)).toBe("42s");
    expect(formatDuration(5 * 60_000 + 7_000)).toBe("5m 07s");
    expect(formatDuration((2 * 60 + 3) * 60_000)).toBe("2h 03m");
    expect(formatDuration(50 * 3_600_000)).toBe("2d 2h");
    expect(formatDuration(-5)).toBe("0s");
  });
  it("says how long ago", () => {
    const now = Date.parse("2026-12-01T10:00:00Z");
    expect(timeAgo("2026-12-01T09:59:58Z", now)).toBe("just now");
    expect(timeAgo("2026-12-01T09:55:00Z", now)).toBe("5m ago");
    expect(formatUptime(null)).toBe("n/a");
  });
});

describe("war lanes", () => {
  const palette = ["#a", "#b", "#c"];
  it("gives participants fixed slots and everyone else one gray lane", () => {
    const lanes = assignLanes(["A", "B"], palette, "#gray");
    expect(lanes.map((l) => [l.name, l.color])).toEqual([["A", "#a"], ["B", "#b"], [OTHERS, "#gray"]]);
    expect(laneOf("B", lanes)).toBe(1);
    expect(laneOf("Bystander", lanes)).toBe(2);
    expect(laneOf(null, lanes)).toBe(2);
  });
  it("folds participants past the validated slots into Others", () => {
    const lanes = assignLanes(["A", "B", "C", "D"], palette, "#gray");
    expect(lanes).toHaveLength(4);
    expect(laneOf("D", lanes)).toBe(3);
  });
  it("never matches a user literally named Others to a colour slot", () => {
    expect(laneOf(OTHERS, assignLanes(["A"], palette, "#gray"))).toBe(1);
  });
});

describe("precisionAtK", () => {
  it("reads the k-specific key", () => {
    expect(precisionAtK({ k: 100, precision_at_100_daily_mean: 0.64 })).toEqual({ k: 100, value: 0.64 });
    expect(precisionAtK({ k: 50 })).toBeNull();
    expect(precisionAtK(undefined)).toBeNull();
  });
});

describe("axis helpers", async () => {
  const { niceTicks } = await import("@/components/charts/theme");
  const { formatSeconds, timeTicks } = await import("@/lib/time");
  it("picks round ticks", () => {
    expect(niceTicks(0.28)).toEqual([0, 0.1, 0.2, 0.3]);
    expect(niceTicks(1.75)).toEqual([0, 0.5, 1, 1.5, 2]);
    expect(niceTicks(0)).toEqual([0, 1]);
  });
  it("steps ticks by span, on round hours, labelling midnights with the day", async () => {
    const { timeTickLabel } = await import("@/lib/time");
    const h = (d: number, hr: number, m = 0) => new Date(2026, 10, d, hr, m).getTime();
    expect(timeTicks(h(28, 1, 30), h(28, 10)).map((t) => new Date(t).getHours())).toEqual([3, 6, 9]);
    const twoDays = timeTicks(h(28, 14), h(30, 8)); // 42 h -> 6 h steps
    expect(twoDays.map((t) => new Date(t).getHours())).toEqual([18, 0, 6, 12, 18, 0, 6]);
    const week = timeTicks(h(23, 5), h(30, 5)); // 168 h -> 12 h steps
    expect(week.every((t) => [0, 12].includes(new Date(t).getHours()))).toBe(true);
    expect(timeTickLabel(h(29, 0))).not.toMatch(/:/);
    expect(timeTickLabel(h(29, 6))).toMatch(/06:00/);
  });
  it("shows long latencies as durations", () => {
    expect(formatSeconds(0.25)).toBe("250 ms");
    expect(formatSeconds(4.21)).toBe("4.2 s");
    expect(formatSeconds(99429)).toBe("27h 37m");
  });
});
