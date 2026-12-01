"use client";

/**
 * Edit detail (SPEC §11.2): page + link to the real diff, rendered diff,
 * score meter, "why flagged" SHAP chart, labels, reviewer buttons.
 */
import Link from "next/link";
import { use, useCallback, useEffect, useState } from "react";

import { DiffView } from "@/components/DiffView";
import { ReviewButtons } from "@/components/ReviewButtons";
import { ScoreMeter } from "@/components/ScoreMeter";
import { SeverityBadge } from "@/components/SeverityBadge";
import { ShapChart } from "@/components/ShapChart";
import { ApiError, api, type EditDetail, type LabelOut, type LabelValue } from "@/lib/api/client";
import type { FeatureContribution } from "@/lib/api/live";
import { useAuth } from "@/lib/auth";
import { formatDateTime, formatDelta, formatScore, wikipediaPageUrl } from "@/lib/format";

type Load = { state: "loading" } | { state: "error"; message: string; status: number } | { state: "ok"; edit: EditDetail };

export function EditDetailView({ params }: { params: Promise<{ revId: string }> }) {
  const { revId: raw } = use(params);
  const revId = Number(raw);
  const valid = Number.isSafeInteger(revId) && revId > 0;
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const { session } = useAuth();

  // State is only set in the request's callbacks (never synchronously in the effect).
  const fetchEdit = useCallback(
    (signal?: AbortSignal) =>
      api.edit(revId, signal).then(
        (edit) => setLoad({ state: "ok", edit }),
        (err: Error) => {
          if (err.name === "AbortError") return;
          const status = err instanceof ApiError ? err.status : 0;
          setLoad({ state: "error", status, message: err instanceof ApiError ? err.detail : "Could not load the edit." });
        },
      ),
    [revId],
  );

  useEffect(() => {
    if (!valid) return;
    const controller = new AbortController();
    void fetchEdit(controller.signal);
    return () => controller.abort();
  }, [valid, fetchEdit]);

  if (!valid) return <NotFound message="That is not a revision id." />;
  if (load.state === "loading") return <p className="text-sm text-ink-muted">Loading edit {revId}…</p>;
  if (load.state === "error") {
    return load.status === 404 ? <NotFound message={load.message} /> : <p role="alert" className="text-sm text-sev-high">{load.message}</p>;
  }

  const e = load.edit;
  const score = e.score;
  const mine = session ? latestReviewBy(e.labels, session.email) : null;

  return (
    <article className="space-y-6">
      <header className="space-y-3">
        <Link href="/" className="text-sm text-ink-muted hover:text-ink">
          ← Live feed
        </Link>
        <div className="flex flex-wrap items-start gap-x-4 gap-y-2">
          <h1 className="text-2xl font-semibold tracking-tight">{e.page_title}</h1>
          {score && <SeverityBadge score={score.final_score} flagged={score.flagged} className="mt-1.5" />}
        </div>
        <div className="flex flex-wrap gap-x-5 gap-y-2 text-sm">
          <a href={e.wikipedia_diff_url} target="_blank" rel="noreferrer" className="font-medium text-sev-info hover:underline">
            View this diff on Wikipedia ↗
          </a>
          <a href={wikipediaPageUrl(e.page_title)} target="_blank" rel="noreferrer" className="text-ink-muted hover:text-ink hover:underline">
            Article ↗
          </a>
        </div>
        <dl className="grid grid-cols-2 gap-x-6 gap-y-2 rounded-lg border border-line bg-console-surface p-4 text-sm sm:grid-cols-4">
          <Meta label="Editor">
            {e.user_name ?? <span className="italic">hidden</span>}
            {e.user_is_anon && " · anonymous"}
            {e.user_is_bot && " · bot"}
            {e.user_edit_count !== null && !e.user_is_anon && (
              <span className="block text-xs text-ink-muted">{e.user_edit_count.toLocaleString()} edits</span>
            )}
          </Meta>
          <Meta label="Time">
            <time dateTime={e.ts}>{formatDateTime(e.ts)}</time>
          </Meta>
          <Meta label="Size">
            <span className="font-mono tabular">{formatDelta(e.byte_delta)} B</span>
            <span className="block text-xs text-ink-muted">
              {e.old_len?.toLocaleString() ?? "new page"} → {e.new_len.toLocaleString()}
            </span>
          </Meta>
          <Meta label="Revision">
            <span className="font-mono">{e.rev_id}</span>
            {(e.is_minor || e.is_revert) && (
              <span className="block text-xs text-ink-muted">
                {[e.is_minor && "minor", e.is_revert && `revert (${e.revert_method ?? "?"})`].filter(Boolean).join(" · ")}
              </span>
            )}
          </Meta>
          <div className="col-span-full">
            <dt className="text-xs text-ink-muted">Edit summary</dt>
            <dd className="mt-0.5 font-mono text-[13px]">{e.comment || <span className="italic text-ink-faint">no summary</span>}</dd>
          </div>
        </dl>
      </header>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)]">
        <div className="space-y-6">
          <Card title="Score">
            {score ? (
              <ScoreMeter score={score.final_score} flagged={score.flagged} modelVersion={score.model_version} />
            ) : (
              <p className="text-sm text-ink-muted">Not scored yet.</p>
            )}
            {e.scores.length > 1 && (
              <details className="mt-4 text-sm text-ink-muted">
                <summary className="cursor-pointer hover:text-ink">Other model versions ({e.scores.length - 1})</summary>
                <ul className="mt-2 space-y-1 font-mono text-xs">
                  {e.scores.slice(1).map((s) => (
                    <li key={s.model_version} className="flex justify-between gap-3">
                      <span className="truncate">{s.model_version}</span>
                      <span className="text-ink tabular">
                        {formatScore(s.final_score)} {s.flagged ? "flagged" : ""}
                      </span>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </Card>

          <Card title="Labels">
            <LabelSummary edit={e} />
            <div className="mt-4 border-t border-line pt-4">
              <ReviewButtons revId={e.rev_id} current={mine} onReviewed={() => void fetchEdit()} />
            </div>
          </Card>
        </div>

        <div className="space-y-6">
          <Card title="Why flagged">
            {score ? (
              <ShapChart
                features={(score.top_features ?? []) as unknown as FeatureContribution[]}
                isRuleScore={score.model_version.startsWith("rules")}
              />
            ) : (
              <p className="text-sm text-ink-muted">No score, so no explanation.</p>
            )}
          </Card>
          <Card title="Diff">
            <DiffView html={e.diff_html} error={e.diff_error} wikipediaUrl={e.wikipedia_diff_url} />
          </Card>
        </div>
      </div>
    </article>
  );
}

function latestReviewBy(labels: LabelOut[], email: string): LabelValue | null {
  // labels are newest first
  return labels.find((l) => l.source === "REVIEWER" && l.reviewer_email === email)?.label ?? null;
}

function LabelSummary({ edit }: { edit: EditDetail }) {
  const eff = edit.effective_label;
  return (
    <div className="space-y-3 text-sm">
      <p>
        <span className="text-ink-muted">Current label: </span>
        {eff.label ? (
          <>
            <span className="font-medium">{eff.label === "OK" ? "OK" : eff.label.charAt(0) + eff.label.slice(1).toLowerCase()}</span>
            <span className="text-ink-muted"> ({eff.source === "REVIEWER" ? "reviewer" : "automatic, from reverts"})</span>
          </>
        ) : (
          <span className="text-ink-muted">none yet</span>
        )}
      </p>
      {edit.labels.length > 0 && (
        <ul className="space-y-1 text-xs text-ink-muted">
          {edit.labels.map((l) => (
            <li key={l.id} className="flex justify-between gap-3">
              <span className="truncate">{l.source === "REVIEWER" ? l.reviewer_email : "Auto (revert check)"}</span>
              <span className="font-mono text-ink">{l.label}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="rounded-lg border border-line bg-console-surface p-5">
      <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-ink-muted">{title}</h2>
      {children}
    </section>
  );
}

function Meta({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <dt className="text-xs text-ink-muted">{label}</dt>
      <dd className="mt-0.5">{children}</dd>
    </div>
  );
}

function NotFound({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-line bg-console-surface px-4 py-10 text-center">
      <p className="font-medium">Edit not found</p>
      <p className="mt-1 text-sm text-ink-muted">{message}</p>
      <Link href="/" className="mt-4 inline-block text-sm text-sev-info hover:underline">
        Back to the live feed
      </Link>
    </div>
  );
}
