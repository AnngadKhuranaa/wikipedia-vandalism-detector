"use client";

/** Tooltip body for Recharts: label + one row per series (swatch + name + value). */
export interface TooltipRow {
  name: string;
  value: string;
  color?: string;
}

export function TooltipBox({ title, rows, paper = false }: { title: string; rows: TooltipRow[]; paper?: boolean }) {
  return (
    <div
      className={`rounded-md px-3 py-2 text-xs shadow-lg ring-1 ${
        paper ? "bg-paper-card text-paper-ink ring-paper-line" : "bg-console-raised text-ink ring-line-strong"
      }`}
    >
      <p className={`mb-1 font-medium ${paper ? "text-paper-ink" : "text-ink"}`}>{title}</p>
      {rows.map((r) => (
        <p key={r.name} className="flex items-center gap-2 tabular">
          {r.color && <span className="inline-block size-2.5 rounded-sm" style={{ background: r.color }} aria-hidden="true" />}
          <span className={paper ? "text-paper-muted" : "text-ink-muted"}>{r.name}</span>
          <span className="ml-auto pl-3 font-mono">{r.value}</span>
        </p>
      ))}
    </div>
  );
}
