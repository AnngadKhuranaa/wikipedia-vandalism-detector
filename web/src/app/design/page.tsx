import type { Metadata } from "next";

import { Footer } from "@/components/Footer";
import { LiveDot } from "@/components/LiveDot";
import { Logo, LogoMark } from "@/components/Logo";
import { SeverityBadge } from "@/components/SeverityBadge";

export const metadata: Metadata = { title: "Design system" };

const SWATCHES = [
  ["console-bg", "#0A0C10"],
  ["console-surface", "#11151C"],
  ["sev-high", "#F2555A"],
  ["sev-medium", "#FFB224"],
  ["sev-low", "#4CC38A"],
  ["sev-info", "#5B9BF8"],
  ["paper", "#F7F5F0"],
] as const;

/** Living reference for SPEC §12: both themes and the shared components. */
export default function DesignPage() {
  return (
    <div className="flex min-h-full flex-1 flex-col">
      <section className="bg-console-bg px-6 py-10 text-ink">
        <div className="mx-auto max-w-5xl space-y-8">
          <div className="flex items-center gap-6">
            <Logo />
            <LogoMark size={48} />
            <LogoMark size={20} className="text-ink-muted" />
          </div>
          <h1 className="text-2xl font-semibold">Console theme</h1>

          <div className="flex flex-wrap gap-3">
            {SWATCHES.map(([name, hex]) => (
              <div key={name} className="w-28 text-xs">
                <div className="h-12 rounded-md ring-1 ring-line" style={{ background: `var(--color-${name})` }} />
                <div className="mt-1 text-ink">{name}</div>
                <div className="font-mono text-ink-muted">{hex}</div>
              </div>
            ))}
          </div>

          <div className="space-y-3 rounded-lg border border-line bg-console-surface p-5">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-ink-muted">Severity</h2>
            <div className="flex flex-wrap gap-3">
              <SeverityBadge score={0.93} flagged />
              <SeverityBadge score={0.61} flagged />
              <SeverityBadge score={0.12} flagged={false} />
              <SeverityBadge score={null} />
            </div>
            <h2 className="pt-2 text-sm font-semibold uppercase tracking-wide text-ink-muted">Live dot</h2>
            <div className="flex flex-wrap gap-6">
              <LiveDot state="live" />
              <LiveDot state="connecting" />
              <LiveDot state="reconnecting" detail="retry in 4s" />
              <LiveDot state="offline" />
              <LiveDot state="paused" />
            </div>
            <h2 className="pt-2 text-sm font-semibold uppercase tracking-wide text-ink-muted">Stream text</h2>
            <p className="font-mono text-[13px] text-ink-muted">
              12:04:51 <span className="text-ink">Example page</span> −1,204 &quot;rm unsourced&quot;
            </p>
          </div>
        </div>
      </section>

      <section className="theme-newsroom px-6 py-10">
        <div className="mx-auto max-w-5xl space-y-6">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-paper-muted">Newsroom theme</p>
          <h1 className="text-4xl font-semibold">What the world is editing right now</h1>
          <div className="grid gap-4 sm:grid-cols-2">
            <article className="rounded-lg border border-paper-line bg-paper-card p-5">
              <p className="text-xs uppercase tracking-wide text-paper-muted">Spiking · 23 edits in 15 min</p>
              <h2 className="mt-1 text-2xl font-semibold">Example headline card</h2>
              <p className="mt-2 text-sm text-paper-muted">
                Serif headlines (Source Serif 4) on warm paper; body stays in Inter.
              </p>
            </article>
            <article className="rounded-lg border border-paper-line bg-paper-card p-5">
              <p className="text-xs uppercase tracking-wide text-paper-muted">Analytics header</p>
              <h2 className="mt-1 text-2xl font-semibold">Edits per hour</h2>
              <p className="mt-2 text-sm text-paper-muted">Charts sit on the paper card surface.</p>
            </article>
          </div>
        </div>
      </section>
      <div className="bg-console-bg">
        <Footer />
      </div>
    </div>
  );
}
