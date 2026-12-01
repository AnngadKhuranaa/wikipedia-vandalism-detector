import type { ReactNode } from "react";

/** A headline number. Proportional figures (it stands alone), sans, never a chart. */
export function StatTile({ label, value, detail, status }: {
  label: string;
  value: ReactNode;
  detail?: ReactNode;
  status?: ReactNode;
}) {
  return (
    <div className="rounded-lg border border-line bg-console-surface p-4">
      <div className="flex items-start justify-between gap-2">
        <p className="text-xs font-medium uppercase tracking-wide text-ink-muted">{label}</p>
        {status}
      </div>
      <p className="mt-2 text-2xl font-semibold tracking-tight text-ink">{value}</p>
      {detail && <p className="mt-1 text-xs text-ink-muted">{detail}</p>}
    </div>
  );
}
