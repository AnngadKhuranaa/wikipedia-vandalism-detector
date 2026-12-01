/**
 * Score -> severity. Flagged-ness comes from the model's own threshold (the
 * API's `flagged`), so the bands follow the model instead of a second
 * threshold in the UI: flagged = medium, flagged and >= HIGH_SCORE = high,
 * not flagged = low, no score = info.
 */
export type Severity = "high" | "medium" | "low" | "info";

export const HIGH_SCORE = 0.8;

export function severityOf(score: number | null | undefined, flagged: boolean): Severity {
  if (score === null || score === undefined) return "info";
  if (!flagged) return "low";
  return score >= HIGH_SCORE ? "high" : "medium";
}

export const SEVERITY_LABEL: Record<Severity, string> = {
  high: "High",
  medium: "Medium",
  low: "Low",
  info: "Unscored",
};
