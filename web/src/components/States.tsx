import type { ReactNode } from "react";

/** Placeholder blocks while data loads (shape of the content, no spinner). */
export function Skeleton({ className = "h-24" }: { className?: string }) {
  return <div aria-hidden="true" className={`animate-pulse rounded-lg bg-console-raised/70 ${className}`} />;
}

export function LoadingBlock({ label, rows = 3, className }: { label: string; rows?: number; className?: string }) {
  return (
    <div role="status" aria-label={label} className={`space-y-3 ${className ?? ""}`}>
      {Array.from({ length: rows }, (_, i) => (
        <Skeleton key={i} />
      ))}
      <span className="sr-only">{label}</span>
    </div>
  );
}

export function EmptyState({ title, children, tone = "console" }: { title: string; children?: ReactNode; tone?: "console" | "paper" }) {
  const box = tone === "paper" ? "border-paper-line bg-paper-card text-paper-muted" : "border-line bg-console-surface text-ink-muted";
  return (
    <div className={`rounded-lg border px-5 py-10 text-center text-sm ${box}`}>
      <p className={`font-medium ${tone === "paper" ? "text-paper-ink" : "text-ink"}`}>{title}</p>
      {children && <div className="mx-auto mt-1 max-w-md">{children}</div>}
    </div>
  );
}

export function ErrorNote({ message, stale }: { message: string; stale?: boolean }) {
  return (
    <p role="alert" className="rounded-md border border-sev-high/40 bg-sev-high/10 px-3 py-2 text-sm text-ink">
      <span className="font-medium">Could not refresh:</span> {message}
      {stale && <span className="text-ink-muted"> Showing the last data received.</span>}
    </p>
  );
}

export function Card({ title, subtitle, actions, children, className }: {
  title: string;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`rounded-lg border border-line bg-console-surface p-5 ${className ?? ""}`}>
      <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wide text-ink-muted">{title}</h2>
          {subtitle && <p className="mt-0.5 text-sm text-ink-muted">{subtitle}</p>}
        </div>
        {actions}
      </div>
      {children}
    </section>
  );
}

export function PageHeader({ title, children, aside }: { title: string; children?: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        {children && <div className="mt-1 max-w-2xl text-sm text-ink-muted">{children}</div>}
      </div>
      {aside}
    </div>
  );
}
