import { SeverityBadge } from "@/components/SeverityBadge";
import { formatScore } from "@/lib/format";
import { severityOf } from "@/lib/severity";

const TONE = {
  high: "var(--color-sev-high)",
  medium: "var(--color-sev-medium)",
  low: "var(--color-sev-low)",
  info: "var(--color-sev-info)",
};

/**
 * The edit's score as a meter: one ratio (0-1) on a track. A dial gauge
 * would spend space on chrome; the number leads, the bar gives the scale.
 */
export function ScoreMeter({ score, flagged, modelVersion }: { score: number; flagged: boolean; modelVersion: string }) {
  const severity = severityOf(score, flagged);
  const pct = Math.max(0, Math.min(1, score)) * 100;
  return (
    <div>
      <div className="flex items-baseline gap-3">
        <span className="text-5xl font-semibold tracking-tight text-ink">{formatScore(score)}</span>
        <SeverityBadge severity={severity} showScore={false} />
      </div>
      <div
        role="meter"
        aria-valuemin={0}
        aria-valuemax={1}
        aria-valuenow={Number(score.toFixed(3))}
        aria-label="Vandalism score"
        className="mt-4 h-2 w-full rounded-full bg-console-raised"
      >
        <div className="h-2 rounded-full" style={{ width: `${pct}%`, background: TONE[severity] }} />
      </div>
      <div className="mt-1.5 flex justify-between font-mono text-[11px] text-ink-muted tabular">
        <span>0</span>
        <span>0.5</span>
        <span>1</span>
      </div>
      <p className="mt-3 text-sm text-ink-muted">
        {flagged ? "Flagged" : "Not flagged"} by <span className="font-mono text-ink">{modelVersion}</span>
      </p>
    </div>
  );
}
