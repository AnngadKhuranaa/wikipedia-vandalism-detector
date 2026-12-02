import { describe, expect, it } from "vitest";

import type { Benchmark } from "@/lib/api/metrics";
import { benchmarkRows, gateComparison, modelKind, prAucGap, scheduleText } from "@/lib/models";

describe("model kind and gate", () => {
  it("tells two-stage versions apart", () => {
    expect(modelKind({ stage2: { trigger: 0.1 } })).toBe("Two-stage");
    expect(modelKind({})).toBe("Stage 1");
    expect(modelKind(null)).toBe("Stage 1");
  });

  it("shows the gate's numbers only when both exist", () => {
    expect(gateComparison({ candidate_pr_auc: 0.3361, incumbent_pr_auc: 0.2896, incumbent: "lgbm-s1-x" })).toBe(
      "PR-AUC 0.336 vs 0.290 (lgbm-s1-x)",
    );
    expect(gateComparison({ candidate_pr_auc: 0.3, incumbent_pr_auc: null })).toBeNull();
    expect(gateComparison(null)).toBeNull();
  });
});

describe("benchmark", () => {
  const bench: Benchmark = {
    k: 50,
    ours: { pr_auc: 0.34, roc_auc: 0.83, brier: 0.04, flags: 12, precision_at_threshold: 0.75, precision_at_50: 0.4 },
    liftwing: { pr_auc: 0.3, roc_auc: 0.85, brier: 0.06, precision_at_our_flags: 0.5, precision_at_50: 0.4 },
    pr_auc_difference: { difference: 0.04, ci_low: -0.02, ci_high: 0.11, resamples: 1000 },
  };

  it("builds rows and marks the better side (lower Brier wins)", () => {
    const rows = benchmarkRows(bench);
    const by = Object.fromEntries(rows.map((r) => [r.label, r]));
    expect(by["PR-AUC"]).toMatchObject({ ours: "0.340", liftwing: "0.300", better: "ours" });
    expect(by["ROC-AUC"].better).toBe("liftwing");
    expect(by["Precision@50"].better).toBeNull();
    expect(by["Precision at our 12 flags"]).toMatchObject({ ours: "75.0%", liftwing: "50.0%", better: "ours" });
    expect(by["Brier score (lower is better)"].better).toBe("ours");
  });

  it("formats the PR-AUC gap with its interval", () => {
    expect(prAucGap(bench)).toBe("+0.040 (95% CI −0.020 to +0.110)");
    expect(prAucGap({ pr_auc_difference: { difference: -0.01, ci_low: null, ci_high: null, resamples: 0 } })).toBe("−0.010");
    expect(prAucGap({})).toBeNull();
  });
});

describe("scheduleText", () => {
  const fmt = (iso: string) => iso.slice(0, 10);
  const now = Date.parse("2026-12-01T12:00:00Z");

  it("describes the next run", () => {
    expect(scheduleText({ enabled: true, interval_days: 7, next_run_at: "2026-12-08T12:00:00Z" }, now, fmt)).toBe(
      "Retrains weekly; next run 2026-12-08.",
    );
    expect(scheduleText({ enabled: true, interval_days: 3, next_run_at: "2026-11-30T00:00:00Z" }, now, fmt)).toBe(
      "Retrains every 3 days; the next run is due now.",
    );
    expect(scheduleText({ enabled: false, interval_days: 7, next_run_at: null }, now, fmt)).toBe("Scheduled retraining is off.");
    expect(scheduleText(null, now, fmt)).toBeNull();
  });
});
