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
  baselines?: { rules_v0?: Evaluation; incumbent?: Evaluation | null };
  feature_importance?: Record<string, number>;
  split?: Record<string, { rows: number; positives: number; from: string; to: string }>;
  promotion?: { promoted: boolean; reason: string; incumbent: string | null };
}

/** precision@k uses the configured k in its key name. */
export function precisionAtK(e: Evaluation | undefined): { k: number; value: number } | null {
  if (!e?.k) return null;
  const v = e[`precision_at_${e.k}_daily_mean`];
  return typeof v === "number" ? { k: e.k, value: v } : null;
}
