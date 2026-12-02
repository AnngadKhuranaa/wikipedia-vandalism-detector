/**
 * Pure helpers for the Model page: model kind, the promotion gate's numbers,
 * the Lift Wing benchmark table and the retraining schedule line.
 */
import type { Benchmark, ModelMetrics, Promotion } from "@/lib/api/metrics";

export type ModelKind = "Two-stage" | "Stage 1";

export function modelKind(metrics: ModelMetrics | null | undefined): ModelKind {
  return metrics?.stage2 ? "Two-stage" : "Stage 1";
}

/** "0.336 vs 0.290 (lgbm-s1-…)": the gate's comparison, when both numbers exist. */
export function gateComparison(p: Promotion | null | undefined): string | null {
  if (p?.candidate_pr_auc == null || p.incumbent_pr_auc == null) return null;
  return `PR-AUC ${p.candidate_pr_auc.toFixed(3)} vs ${p.incumbent_pr_auc.toFixed(3)}${p.incumbent ? ` (${p.incumbent})` : ""}`;
}

export interface BenchmarkRow {
  label: string;
  ours: string;
  liftwing: string;
  /** Which side is better on this row; null when not comparable. */
  better: "ours" | "liftwing" | null;
}

const fmt3 = (v: number | null | undefined) => (v == null ? "n/a" : v.toFixed(3));
const fmtPct = (v: number | null | undefined) => (v == null ? "n/a" : `${(v * 100).toFixed(1)}%`);

function better(a: number | null | undefined, b: number | null | undefined, higherIsBetter = true): BenchmarkRow["better"] {
  if (a == null || b == null || a === b) return null;
  return (a > b) === higherIsBetter ? "ours" : "liftwing";
}

export function benchmarkRows(b: Benchmark): BenchmarkRow[] {
  const o = b.ours ?? {};
  const w = b.liftwing ?? {};
  const k = b.k ?? 50;
  const pk = (side: Record<string, unknown>) => {
    const v = side[`precision_at_${k}`];
    return typeof v === "number" ? v : null;
  };
  return [
    { label: "PR-AUC", ours: fmt3(o.pr_auc), liftwing: fmt3(w.pr_auc), better: better(o.pr_auc, w.pr_auc) },
    { label: "ROC-AUC", ours: fmt3(o.roc_auc), liftwing: fmt3(w.roc_auc), better: better(o.roc_auc, w.roc_auc) },
    { label: `Precision@${k}`, ours: fmtPct(pk(o)), liftwing: fmtPct(pk(w)), better: better(pk(o), pk(w)) },
    {
      label: `Precision at our ${o.flags ?? 0} flags`,
      ours: fmtPct(o.precision_at_threshold),
      liftwing: fmtPct(w.precision_at_our_flags),
      better: better(o.precision_at_threshold, w.precision_at_our_flags),
    },
    { label: "Brier score (lower is better)", ours: fmt3(o.brier), liftwing: fmt3(w.brier), better: better(o.brier, w.brier, false) },
  ];
}

/** "+0.046 (95% CI −0.020 to +0.110)" for the PR-AUC gap, ours minus Lift Wing. */
export function prAucGap(b: Benchmark): string | null {
  const d = b.pr_auc_difference;
  if (!d) return null;
  const s = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(3)}`;
  return d.ci_low != null && d.ci_high != null
    ? `${s(d.difference)} (95% CI ${s(d.ci_low)} to ${s(d.ci_high)})`
    : s(d.difference);
}

export interface ScheduleLike {
  enabled: boolean;
  interval_days: number;
  next_run_at: string | null;
}

/** One line for the Train panel: when the weekly retrain runs next. */
export function scheduleText(s: ScheduleLike | null | undefined, now: number, format: (iso: string) => string): string | null {
  if (!s) return null;
  if (!s.enabled) return "Scheduled retraining is off.";
  const every = s.interval_days === 7 ? "weekly" : `every ${s.interval_days} days`;
  if (!s.next_run_at) return `Retrains ${every}.`;
  const due = new Date(s.next_run_at).getTime();
  return due <= now
    ? `Retrains ${every}; the next run is due now.`
    : `Retrains ${every}; next run ${format(s.next_run_at)}.`;
}
