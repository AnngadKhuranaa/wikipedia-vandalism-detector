/**
 * model_versions.metrics, written by ml/train.py (the API passes it through
 * as JSON). Fields are optional: older versions lack newer keys (pr_curve).
 */
export interface CurvePoint {
  recall: number;
  precision: number;
  threshold: number;
}

export interface CalibrationBin {
  n: number;
  mean_predicted: number;
  observed_rate: number;
}

export interface Evaluation {
  rows?: number;
  positives?: number;
  base_rate?: number | null;
  pr_auc?: number | null;
  roc_auc?: number | null;
  precision_at_100_daily_mean?: number;
  k?: number;
  threshold?: number;
  flags?: number;
  flag_rate?: number | null;
  precision_at_threshold?: number | null;
  recall_at_threshold?: number | null;
  calibration?: { brier: number; ece: number; bins: CalibrationBin[] };
  pr_curve?: CurvePoint[];
  [key: string]: unknown;
}

export interface ModelMetrics {
  holdout?: Evaluation;
  baselines?: { rules_v0?: Evaluation; incumbent?: Evaluation | null; stage1?: Evaluation };
  feature_importance?: Record<string, number>;
  split?: Record<string, { rows: number; positives: number; from: string; to: string }>;
  promotion?: Promotion;
  /** Present on two-stage versions (ml/train_stage2.py). */
  stage2?: { trigger?: number; base_version?: string; stage1_version?: string };
}

/** model_versions.promotion: the gate's decision (ml/train.py decide_promotion). */
export interface Promotion {
  promoted?: boolean;
  reason?: string;
  incumbent?: string | null;
  incumbent_pr_auc?: number | null;
  candidate_pr_auc?: number | null;
  min_delta?: number;
}

/** One side of model_versions.benchmark (ml/benchmark.py). */
export interface BenchmarkSide {
  pr_auc?: number | null;
  roc_auc?: number | null;
  brier?: number;
  threshold?: number;
  flags?: number;
  precision_at_threshold?: number | null;
  recall_at_threshold?: number | null;
  precision_at_our_flags?: number | null;
  [key: string]: unknown;
}

/** model_versions.benchmark: our model vs Lift Wing on the same unseen sample. */
export interface Benchmark {
  benchmarked_at?: string;
  model_version?: string;
  liftwing_model?: string;
  liftwing_model_version?: string | null;
  sample?: {
    rows: number;
    positives: number;
    base_rate: number | null;
    from: string;
    to: string;
    not_scored_by_liftwing: number;
  };
  k?: number;
  ours?: BenchmarkSide;
  liftwing?: BenchmarkSide;
  pr_auc_difference?: {
    difference: number;
    ci_low: number | null;
    ci_high: number | null;
    share_ours_better?: number;
    resamples: number;
  };
}

/** precision@k uses the configured k in its key name. */
export function precisionAtK(e: Evaluation | undefined): { k: number; value: number } | null {
  if (!e?.k) return null;
  const v = e[`precision_at_${e.k}_daily_mean`];
  return typeof v === "number" ? { k: e.k, value: v } : null;
}
