"use client";

/**
 * "Why flagged": the score's top feature contributions as a diverging bar
 * chart around zero. Right/red pushes towards vandalism, left/blue towards OK.
 * Direction is carried three ways (side of the axis, the signed number at the
 * bar tip, colour), so it never depends on colour alone. Each bar has a
 * hover/focus tooltip; the same numbers are available as a table.
 */
import { useId, useState } from "react";

import type { FeatureContribution } from "@/lib/api/live";
import { featureLabel, featureValue } from "@/lib/features";
import { formatSigned } from "@/lib/format";

const BAR_PX = 14;
const HALF = 40; // % of the plot width used by the longest bar on each side

export function ShapChart({ features, isRuleScore }: { features: FeatureContribution[]; isRuleScore: boolean }) {
  const [active, setActive] = useState<number | null>(null);
  const titleId = useId();
  const unit = isRuleScore ? "rule weight" : "log-odds";

  if (features.length === 0) {
    return <p className="text-sm text-ink-muted">No explanation stored for this score.</p>;
  }
  const rows = [...features].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  const max = Math.max(...rows.map((r) => Math.abs(r.contribution)), 1e-9);

  return (
    <figure aria-labelledby={titleId}>
      <figcaption id={titleId} className="sr-only">
        Top feature contributions to the score, in {unit}
      </figcaption>
      <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-ink-muted">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-3 rounded-sm bg-push-good" aria-hidden="true" />
          Towards OK
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2.5 w-3 rounded-sm bg-push-bad" aria-hidden="true" />
          Towards vandalism
        </span>
        <span className="ml-auto">{isRuleScore ? "Rule weights (score v0)" : "SHAP values, log-odds"}</span>
      </div>

      <ul className="space-y-1">
        {rows.map((r, i) => {
          const positive = r.contribution >= 0;
          const width = (Math.abs(r.contribution) / max) * HALF;
          const description = `${featureLabel(r.feature)} = ${featureValue(r.feature, r.value)}: ${formatSigned(r.contribution)} ${unit} towards ${positive ? "vandalism" : "OK"}${r.reason ? ` (${r.reason})` : ""}`;
          return (
            <li
              key={r.feature}
              tabIndex={0}
              aria-label={description}
              onMouseEnter={() => setActive(i)}
              onMouseLeave={() => setActive(null)}
              onFocus={() => setActive(i)}
              onBlur={() => setActive(null)}
              className="group relative grid grid-cols-[minmax(0,11rem)_1fr] items-center gap-3 rounded-md px-1 py-1.5 outline-none hover:bg-console-raised focus-visible:bg-console-raised"
            >
              <div className="min-w-0 text-sm">
                <div className="truncate text-ink">{featureLabel(r.feature)}</div>
                <div className="truncate font-mono text-[11px] text-ink-muted">{featureValue(r.feature, r.value)}</div>
              </div>
              <div className="relative h-7" aria-hidden="true">
                <div className="absolute inset-y-0 left-1/2 w-px bg-chart-axis" />
                <div
                  className={`absolute top-1/2 -translate-y-1/2 ${positive ? "bg-push-bad" : "bg-push-good"}`}
                  style={{
                    height: BAR_PX,
                    width: `${width}%`,
                    ...(positive
                      ? { left: "50%", borderRadius: "0 4px 4px 0" }
                      : { right: "50%", borderRadius: "4px 0 0 4px" }),
                  }}
                />
                <span
                  className="absolute top-1/2 -translate-y-1/2 px-1.5 font-mono text-xs text-ink tabular"
                  style={positive ? { left: `${50 + width}%` } : { right: `${50 + width}%` }}
                >
                  {formatSigned(r.contribution)}
                </span>
              </div>
              {active === i && (
                <div
                  role="tooltip"
                  className="pointer-events-none absolute bottom-full left-1/3 z-10 mb-1 max-w-xs rounded-md bg-console-raised px-3 py-2 text-xs text-ink shadow-lg ring-1 ring-line-strong"
                >
                  {description}
                </div>
              )}
            </li>
          );
        })}
      </ul>

      <details className="mt-3 text-xs text-ink-muted">
        <summary className="cursor-pointer hover:text-ink">Show as table</summary>
        <table className="mt-2 w-full text-left">
          <thead>
            <tr className="border-b border-line">
              <th className="py-1 font-medium">Feature</th>
              <th className="py-1 font-medium">Value</th>
              <th className="py-1 text-right font-medium">Contribution ({unit})</th>
            </tr>
          </thead>
          <tbody className="font-mono tabular text-ink">
            {rows.map((r) => (
              <tr key={r.feature} className="border-b border-line/60">
                <td className="py-1 font-sans">
                  {featureLabel(r.feature)}
                  {r.reason && <span className="block text-ink-muted">{r.reason}</span>}
                </td>
                <td className="py-1">{featureValue(r.feature, r.value)}</td>
                <td className="py-1 text-right">{formatSigned(r.contribution, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
