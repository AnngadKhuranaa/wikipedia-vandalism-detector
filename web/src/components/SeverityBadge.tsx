import { SEVERITY_LABEL, type Severity, severityOf } from "@/lib/severity";
import { formatScore } from "@/lib/format";

const TONE: Record<Severity, string> = {
  high: "var(--color-sev-high)",
  medium: "var(--color-sev-medium)",
  low: "var(--color-sev-low)",
  info: "var(--color-sev-info)",
};

/** A different shape per level, so severity never depends on colour alone. */
export function SeverityIcon({ severity, size = 10 }: { severity: Severity; size?: number }) {
  const fill = TONE[severity];
  return (
    <svg width={size} height={size} viewBox="0 0 10 10" aria-hidden="true" className="shrink-0">
      {severity === "high" && <path d="M5 0.6 L9.6 9.2 H0.4 Z" fill={fill} />}
      {severity === "medium" && <path d="M5 0.3 L9.7 5 L5 9.7 L0.3 5 Z" fill={fill} />}
      {severity === "low" && <circle cx="5" cy="5" r="4.2" fill={fill} />}
      {severity === "info" && <rect x="1" y="1" width="8" height="8" rx="1.5" fill={fill} />}
    </svg>
  );
}

interface Props {
  severity?: Severity;
  score?: number | null;
  flagged?: boolean;
  /** Show the numeric score next to the label. */
  showScore?: boolean;
  className?: string;
}

/** Severity as icon + text (+ score). Text uses ink, the colour sits in the icon and ring. */
export function SeverityBadge({ severity, score, flagged = false, showScore = true, className }: Props) {
  const level = severity ?? severityOf(score, flagged);
  const tone = TONE[level];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md px-1.5 py-0.5 font-sans text-xs font-medium text-ink ring-1 ring-inset whitespace-nowrap ${className ?? ""}`}
      style={{
        background: `color-mix(in oklab, ${tone} 14%, transparent)`,
        ["--tw-ring-color" as string]: `color-mix(in oklab, ${tone} 45%, transparent)`,
      }}
    >
      <SeverityIcon severity={level} />
      <span>{SEVERITY_LABEL[level]}</span>
      {showScore && score !== null && score !== undefined && (
        <span className="font-mono tabular text-ink-muted">{formatScore(score)}</span>
      )}
    </span>
  );
}
