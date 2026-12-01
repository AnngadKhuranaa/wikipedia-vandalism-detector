"use client";

/**
 * Trending (SPEC §11.4): "What the world is editing right now". Spiking pages
 * as headline cards (lead story = strongest spike), top edited pages as a
 * ranked list, both with 6-hour sparklines. Polled every minute; a "spikes"
 * WebSocket message refetches at once.
 */
import { LiveDot } from "@/components/LiveDot";
import { Sparkline } from "@/components/charts/Sparkline";
import { SERIES_PAPER } from "@/components/charts/theme";
import { EmptyState, ErrorNote } from "@/components/States";
import { useLiveSocket } from "@/hooks/useLiveSocket";
import { dataOf, usePolling } from "@/hooks/usePolling";
import { api, type SpikeOut, type TopPage } from "@/lib/api/client";
import { wikipediaPageUrl } from "@/lib/format";

const INK_LINE = SERIES_PAPER[0];
const dateline = new Intl.DateTimeFormat(undefined, { weekday: "long", day: "numeric", month: "long", year: "numeric" });
const clock = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });

export function TrendingView() {
  const { result, reload } = usePolling((signal) => api.trending(signal), 60_000);
  const socket = useLiveSocket(["spikes"], () => reload());
  const data = dataOf(result);

  const spikes = data ? [...data.spikes].sort((a, b) => b.z_score - a.z_score) : [];
  const [lead, ...rest] = spikes;

  return (
    <article>
      <header className="border-b-2 border-paper-ink pb-5">
        <div className="flex flex-wrap items-center justify-between gap-3 text-xs uppercase tracking-[0.16em] text-paper-muted">
          <span>{data ? `${dateline.format(new Date(data.as_of))} · as of ${clock.format(new Date(data.as_of))}` : "Trending"}</span>
          <span className="normal-case tracking-normal">
            <LiveDot paper state={socket.status === "open" ? "live" : socket.status === "closed" ? "offline" : "reconnecting"} />
          </span>
        </div>
        <h1 className="mt-4 text-4xl font-semibold leading-tight sm:text-5xl">What the world is editing right now</h1>
        <p className="mt-2 max-w-2xl text-paper-muted">
          Pages edited far above their own normal pace in the last 15 minutes, against each page&apos;s 7-day
          baseline. Sudden bursts often mean breaking news.
        </p>
      </header>

      {result.state === "error" && <div className="mt-4"><ErrorNote message={result.message} stale={!!data} /></div>}

      {!data ? (
        <TrendingSkeleton />
      ) : (
        <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
          <section aria-labelledby="spikes-title">
            <h2 id="spikes-title" className="mb-4 font-sans text-xs font-semibold uppercase tracking-[0.16em] text-paper-muted">
              Spiking now
            </h2>
            {!lead ? (
              <EmptyState tone="paper" title="Quiet right now">
                No page is being edited far above its normal pace. The most edited pages are on the right.
              </EmptyState>
            ) : (
              <div className="space-y-5">
                <SpikeCard spike={lead} start={data.sparkline_start} lead />
                {rest.length > 0 && (
                  <div className="grid gap-5 sm:grid-cols-2">
                    {rest.map((s) => (
                      <SpikeCard key={s.id} spike={s} start={data.sparkline_start} />
                    ))}
                  </div>
                )}
              </div>
            )}
          </section>

          <section aria-labelledby="top-title" className="lg:border-l lg:border-paper-line lg:pl-8">
            <h2 id="top-title" className="mb-4 font-sans text-xs font-semibold uppercase tracking-[0.16em] text-paper-muted">
              Most edited, last hour
            </h2>
            {data.top_pages.length === 0 ? (
              <p className="text-sm text-paper-muted">No edits in the last hour.</p>
            ) : (
              <ol className="divide-y divide-paper-line">
                {data.top_pages.map((p, i) => (
                  <TopRow key={p.page_id} page={p} rank={i + 1} start={data.sparkline_start} />
                ))}
              </ol>
            )}
          </section>
        </div>
      )}
    </article>
  );
}

function SpikeCard({ spike, start, lead = false }: { spike: SpikeOut; start: string; lead?: boolean }) {
  const times = spike.baseline_mean > 0 ? spike.edit_count / spike.baseline_mean : null;
  return (
    <article className={`rounded-lg border border-paper-line bg-paper-card ${lead ? "p-6" : "p-5"}`}>
      <p className="text-xs font-semibold uppercase tracking-[0.14em] text-paper-muted">
        Spiking · {spike.edit_count} edits in 15 min
      </p>
      <h3 className={`mt-2 font-semibold leading-snug ${lead ? "text-3xl sm:text-4xl" : "text-2xl"}`}>
        <a href={wikipediaPageUrl(spike.page_title)} target="_blank" rel="noreferrer" className="hover:underline">
          {spike.page_title}
        </a>
      </h3>
      <p className="mt-2 text-sm text-paper-muted">
        {times !== null && times >= 2 ? `${Math.round(times)}× its usual pace` : "Normally barely edited"} (usually{" "}
        {spike.baseline_mean.toFixed(1)} per 15 min) · z {spike.z_score.toFixed(1)}
        {" · "}detected {clock.format(new Date(spike.detected_at))}
      </p>
      <div className="mt-4">
        <Sparkline values={spike.sparkline} start={start} color={INK_LINE} label={`${spike.page_title} edits`} paper height={lead ? 72 : 48} />
        <p className="mt-1 text-[11px] text-paper-muted">Edits per 15 min, last 6 hours</p>
      </div>
    </article>
  );
}

function TopRow({ page, rank, start }: { page: TopPage; rank: number; start: string }) {
  return (
    <li className="grid grid-cols-[1.5rem_minmax(0,1fr)_5.5rem] items-center gap-3 py-3">
      <span className="font-serif text-xl text-paper-muted">{rank}</span>
      <div className="min-w-0">
        <a href={wikipediaPageUrl(page.page_title)} target="_blank" rel="noreferrer" className="block truncate font-serif text-lg leading-snug hover:underline">
          {page.page_title}
        </a>
        <p className="text-xs text-paper-muted">{page.edit_count} edits</p>
      </div>
      <Sparkline values={page.sparkline} start={start} color={INK_LINE} label={`${page.page_title} edits`} paper height={32} />
    </li>
  );
}

function TrendingSkeleton() {
  return (
    <div role="status" aria-label="Loading trending pages" className="mt-8 grid gap-10 lg:grid-cols-[2fr_1fr]">
      <div className="space-y-5">
        <div className="h-64 animate-pulse rounded-lg bg-paper-line/60" />
        <div className="grid gap-5 sm:grid-cols-2">
          <div className="h-44 animate-pulse rounded-lg bg-paper-line/60" />
          <div className="h-44 animate-pulse rounded-lg bg-paper-line/60" />
        </div>
      </div>
      <div className="space-y-3">
        {Array.from({ length: 6 }, (_, i) => (
          <div key={i} className="h-12 animate-pulse rounded bg-paper-line/60" />
        ))}
      </div>
    </div>
  );
}
