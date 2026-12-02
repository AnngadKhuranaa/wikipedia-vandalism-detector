"use client";

/**
 * Model (SPEC §11.6): active version, holdout metrics vs the rule baseline,
 * precision/recall curve with the operating point, calibration, feature
 * importance, version history with the promotion decision, benchmark vs
 * Wikimedia, and the Train button (reviewers only).
 */
import Link from "next/link";
import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { TooltipBox } from "@/components/charts/ChartTooltip";
import { DataTable } from "@/components/charts/DataTable";
import { Legend } from "@/components/charts/Legend";
import { AXIS, GRID, INK_MUTED, SERIES_DARK, axisTick, niceTicks, pct } from "@/components/charts/theme";
import { StatTile } from "@/components/StatTile";
import { Card, EmptyState, ErrorNote, LoadingBlock, PageHeader } from "@/components/States";
import { useNow } from "@/hooks/useNow";
import { dataOf, usePolling } from "@/hooks/usePolling";
import { ApiError, api, type ModelOut, type TrainingOut } from "@/lib/api/client";
import { type Benchmark as BenchmarkData, type CurvePoint, type Evaluation, type ModelMetrics, type Promotion, precisionAtK } from "@/lib/api/metrics";
import { useAuth } from "@/lib/auth";
import { featureLabel } from "@/lib/features";
import { formatDateTime } from "@/lib/format";
import { benchmarkRows, gateComparison, modelKind, prAucGap, scheduleText } from "@/lib/models";

const n3 = (v: number | null | undefined) => (v === null || v === undefined ? "n/a" : v.toFixed(3));
const p1 = (v: number | null | undefined) => (v === null || v === undefined ? "n/a" : pct(v, 1));

export function ModelView() {
  const { result, reload } = usePolling((signal) => api.models(signal), 60_000);
  const models = dataOf(result);
  const [picked, setPicked] = useState<string | null>(null);

  const active = models?.find((m) => m.is_active) ?? null;
  const selected = models?.find((m) => m.version === picked) ?? active ?? models?.[0] ?? null;

  return (
    <section>
      <PageHeader
        title="Model"
        aside={<TrainPanel onFinished={reload} />}
      >
        {active ? (
          <>
            Scoring with <span className="font-mono text-ink">{active.version}</span>, trained{" "}
            {formatDateTime(active.created_at)}.
          </>
        ) : models ? (
          "No trained model is active: the worker scores with the rule baseline (rules-v0)."
        ) : null}
      </PageHeader>

      {result.state === "error" && <div className="mb-4"><ErrorNote message={result.message} stale={!!models} /></div>}
      {result.state === "loading" ? (
        <LoadingBlock label="Loading models" rows={3} />
      ) : !models || models.length === 0 || !selected ? (
        <EmptyState title="No models trained yet">
          Run <code className="font-mono text-ink">python ml/retrain.py</code>, log in and press Train model, or wait for the weekly retrain.
        </EmptyState>
      ) : (
        <div className="space-y-6">
          {selected.version !== active?.version && (
            <p className="rounded-md bg-sev-info/10 px-3 py-2 text-sm ring-1 ring-sev-info/40">
              Viewing <span className="font-mono">{selected.version}</span>, which is not the active model.{" "}
              <button type="button" className="text-sev-info underline" onClick={() => setPicked(null)}>
                Back to the active one
              </button>
            </p>
          )}
          <Metrics model={selected} />
          <div className="grid gap-6 xl:grid-cols-2">
            <PrCurve model={selected} />
            <Calibration model={selected} />
          </div>
          <div className="grid gap-6 xl:grid-cols-2">
            <Importance model={selected} />
            <Benchmark model={selected} />
          </div>
          <History models={models} selected={selected.version} onSelect={setPicked} />
        </div>
      )}
    </section>
  );
}

function metricsOf(m: ModelOut): ModelMetrics {
  return m.metrics as ModelMetrics;
}

function Metrics({ model }: { model: ModelOut }) {
  const m = metricsOf(model);
  const ho = m.holdout;
  const rules = m.baselines?.rules_v0;
  const pak = precisionAtK(ho);
  const delta = ho?.pr_auc != null && rules?.pr_auc != null ? ho.pr_auc - rules.pr_auc : null;
  return (
    <div className="grid grid-cols-2 gap-4 lg:grid-cols-3 xl:grid-cols-6">
      <StatTile
        label="PR-AUC"
        value={n3(ho?.pr_auc)}
        detail={rules?.pr_auc != null ? `rules-v0 ${n3(rules.pr_auc)}${delta !== null ? ` (${delta >= 0 ? "+" : "−"}${Math.abs(delta).toFixed(3)})` : ""}` : "holdout"}
      />
      <StatTile label={`Precision@${pak?.k ?? 100}`} value={p1(pak?.value)} detail="per day, mean" />
      <StatTile label="Precision" value={p1(ho?.precision_at_threshold)} detail="at the flag threshold" />
      <StatTile label="Recall" value={p1(ho?.recall_at_threshold)} detail="at the flag threshold" />
      <StatTile label="Threshold" value={n3(model.threshold ?? ho?.threshold)} detail={ho?.flag_rate != null ? `flags ${pct(ho.flag_rate, 2)} of edits` : undefined} />
      <StatTile label="Calibration" value={n3(ho?.calibration?.ece)} detail={`ECE · Brier ${n3(ho?.calibration?.brier)}`} />
    </div>
  );
}

function PrCurve({ model }: { model: ModelOut }) {
  const m = metricsOf(model);
  const ho = m.holdout;
  const curves: { name: string; color: string; points: CurvePoint[] }[] = [
    { name: model.version.startsWith("lgbm") ? "This model" : model.version, color: SERIES_DARK[0], points: ho?.pr_curve ?? [] },
    { name: "rules-v0", color: SERIES_DARK[1], points: m.baselines?.rules_v0?.pr_curve ?? [] },
  ].filter((c) => c.points.length > 0);

  return (
    <Card title="Precision / recall" subtitle="Holdout set. The dot is the operating point at the flag threshold.">
      {curves.length === 0 ? (
        <EmptyState title="No curve stored for this version">
          Versions trained before the curve was recorded only have the summary metrics. The next training run stores it.
        </EmptyState>
      ) : (
        <>
          {curves.length > 1 && <Legend items={curves.map((c) => ({ name: c.name, color: c.color, shape: "line" }))} />}
          <div className="mt-3 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart margin={{ top: 8, right: 12, bottom: 16, left: 0 }}>
                <CartesianGrid stroke={GRID} />
                <XAxis
                  type="number"
                  dataKey="recall"
                  domain={[0, 1]}
                  tick={axisTick}
                  stroke={AXIS}
                  tickFormatter={(v: number) => pct(v, 0)}
                  label={{ value: "Recall", position: "insideBottom", offset: -10, fill: INK_MUTED, fontSize: 11 }}
                />
                <YAxis type="number" domain={[0, 1]} tick={axisTick} stroke={AXIS} tickFormatter={(v: number) => pct(v, 0)} width={44} />
                {ho?.base_rate != null && (
                  <ReferenceLine
                    y={ho.base_rate}
                    stroke={AXIS}
                    label={{ value: `base rate ${pct(ho.base_rate)}`, position: "insideTopRight", fill: INK_MUTED, fontSize: 11 }}
                  />
                )}
                <Tooltip
                  cursor={{ stroke: AXIS }}
                  content={({ active, payload }) => {
                    const p = active ? (payload?.[0]?.payload as CurvePoint | undefined) : undefined;
                    return p ? (
                      <TooltipBox
                        title={`Threshold ${p.threshold.toFixed(3)}`}
                        rows={[
                          { name: "Recall", value: pct(p.recall), color: payload?.[0]?.color },
                          { name: "Precision", value: pct(p.precision) },
                        ]}
                      />
                    ) : null;
                  }}
                />
                {curves.map((c) => (
                  <Line key={c.name} data={c.points} dataKey="precision" name={c.name} stroke={c.color} strokeWidth={2} dot={false} type="stepAfter" isAnimationActive={false} />
                ))}
                {ho?.recall_at_threshold != null && ho.precision_at_threshold != null && (
                  <ReferenceDot
                    x={ho.recall_at_threshold}
                    y={ho.precision_at_threshold}
                    r={6}
                    fill={SERIES_DARK[0]}
                    stroke="#11151c"
                    strokeWidth={2}
                    label={{ value: "threshold", position: "right", fill: INK_MUTED, fontSize: 11 }}
                  />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <DataTable
            caption="Precision/recall points"
            columns={["Threshold", "Recall", "Precision"]}
            rows={(curves[0]?.points ?? []).map((p) => [p.threshold.toFixed(3), pct(p.recall), pct(p.precision)])}
          />
        </>
      )}
    </Card>
  );
}

function Calibration({ model }: { model: ModelOut }) {
  const bins = metricsOf(model).holdout?.calibration?.bins ?? [];
  if (bins.length === 0) {
    return (
      <Card title="Calibration">
        <EmptyState title="No calibration data for this version" />
      </Card>
    );
  }
  const top = Math.max(...bins.map((b) => Math.max(b.mean_predicted, b.observed_rate)), 0.01);
  const ticks = niceTicks(Math.min(1, top));
  const max = ticks[ticks.length - 1];
  return (
    <Card title="Calibration" subtitle="Predicted vs observed vandalism rate, 10 equal-count bins. On the diagonal = calibrated.">
      <div className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 8, right: 12, bottom: 16, left: 0 }}>
            <CartesianGrid stroke={GRID} />
            <XAxis
              type="number"
              dataKey="mean_predicted"
              domain={[0, max]}
              ticks={ticks}
              tick={axisTick}
              stroke={AXIS}
              tickFormatter={(v: number) => pct(v, 0)}
              label={{ value: "Predicted", position: "insideBottom", offset: -10, fill: INK_MUTED, fontSize: 11 }}
            />
            <YAxis type="number" dataKey="observed_rate" domain={[0, max]} ticks={ticks} tick={axisTick} stroke={AXIS} tickFormatter={(v: number) => pct(v, 0)} width={44} />
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: max, y: max }]} stroke={AXIS} />
            <Tooltip
              cursor={false}
              content={({ active, payload }) => {
                const b = active ? (payload?.[0]?.payload as (typeof bins)[number] | undefined) : undefined;
                return b ? (
                  <TooltipBox
                    title={`${b.n.toLocaleString()} edits`}
                    rows={[
                      { name: "Predicted", value: pct(b.mean_predicted, 2), color: SERIES_DARK[0] },
                      { name: "Observed", value: pct(b.observed_rate, 2) },
                    ]}
                  />
                ) : null;
              }}
            />
            <Scatter data={bins} fill={SERIES_DARK[0]} stroke="#11151c" strokeWidth={2} isAnimationActive={false} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <DataTable
        caption="Calibration bins"
        columns={["Bin", "Edits", "Predicted", "Observed"]}
        rows={bins.map((b, i) => [i + 1, b.n.toLocaleString(), pct(b.mean_predicted, 2), pct(b.observed_rate, 2)])}
      />
    </Card>
  );
}

function Importance({ model }: { model: ModelOut }) {
  const fi = metricsOf(model).feature_importance ?? {};
  const rows = Object.entries(fi)
    .map(([name, value]) => ({ name, label: featureLabel(name), value }))
    .sort((a, b) => b.value - a.value);
  return (
    <Card title="Feature importance" subtitle="Mean |SHAP| on the holdout (log-odds): how much each feature moves scores.">
      {rows.length === 0 ? (
        <EmptyState title="No feature importance stored" />
      ) : (
        <>
          <div style={{ height: rows.length * 26 + 24 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={rows} layout="vertical" margin={{ top: 0, right: 40, bottom: 0, left: 0 }}>
                <CartesianGrid stroke={GRID} horizontal={false} />
                <XAxis type="number" tick={axisTick} stroke={AXIS} />
                <YAxis type="category" dataKey="label" tick={axisTick} stroke={AXIS} width={190} interval={0} />
                <Tooltip
                  cursor={{ fill: "rgba(255,255,255,0.04)" }}
                  content={({ active, payload }) => {
                    const r = active ? (payload?.[0]?.payload as (typeof rows)[number] | undefined) : undefined;
                    return r ? <TooltipBox title={r.label} rows={[{ name: "Mean |SHAP|", value: r.value.toFixed(3), color: SERIES_DARK[0] }]} /> : null;
                  }}
                />
                <Bar
                  dataKey="value"
                  fill={SERIES_DARK[0]}
                  radius={[0, 4, 4, 0]}
                  maxBarSize={14}
                  isAnimationActive={false}
                  label={{ position: "right", fill: INK_MUTED, fontSize: 11, formatter: (v: unknown) => Number(v).toFixed(2) }}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <DataTable caption="Feature importance" columns={["Feature", "Mean |SHAP|"]} rows={rows.map((r) => [r.label, r.value.toFixed(4)])} />
        </>
      )}
    </Card>
  );
}

function Benchmark({ model }: { model: ModelOut }) {
  const bench = model.benchmark as BenchmarkData | null;
  const rows = bench?.ours && bench.liftwing ? benchmarkRows(bench) : [];
  const smp = bench?.sample;
  const gap = bench ? prAucGap(bench) : null;
  return (
    <Card title="Benchmark vs Wikimedia" subtitle="This model against Lift Wing's revert-risk model, on the same labelled edits this model never saw.">
      {!bench || rows.length === 0 ? (
        <EmptyState title="Not benchmarked yet">
          Every retraining run benchmarks the active model; or run <code className="font-mono text-ink">python ml/benchmark.py</code>.
        </EmptyState>
      ) : (
        <div className="space-y-3">
          <table className="w-full text-left text-sm">
            <caption className="sr-only">Our model versus Lift Wing</caption>
            <thead className="border-b border-line text-xs text-ink-muted">
              <tr>
                <th scope="col" className="py-2 pr-3 font-medium">Metric</th>
                <th scope="col" className="py-2 pr-3 text-right font-medium">This model</th>
                <th scope="col" className="py-2 text-right font-medium">Lift Wing</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.label} className="border-b border-line/70 last:border-0">
                  <th scope="row" className="py-2 pr-3 font-normal text-ink-muted">{r.label}</th>
                  <td className={`py-2 pr-3 text-right font-mono tabular ${r.better === "ours" ? "font-semibold text-ink" : "text-ink-muted"}`}>{r.ours}</td>
                  <td className={`py-2 text-right font-mono tabular ${r.better === "liftwing" ? "font-semibold text-ink" : "text-ink-muted"}`}>{r.liftwing}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {gap && (
            <p className="text-sm text-ink-muted">
              PR-AUC difference (this model minus Lift Wing): <span className="font-mono text-ink">{gap}</span>
            </p>
          )}
          {smp && (
            <p className="text-xs text-ink-muted">
              {smp.rows.toLocaleString()} edits ({smp.positives.toLocaleString()} reverted), {formatDateTime(smp.from)} to{" "}
              {formatDateTime(smp.to)}
              {smp.not_scored_by_liftwing > 0 && <>; {smp.not_scored_by_liftwing} Lift Wing could not score were left out of both</>}.{" "}
              {bench.liftwing_model}
              {bench.liftwing_model_version && <> v{bench.liftwing_model_version}</>}
              {bench.benchmarked_at && <>, run {formatDateTime(bench.benchmarked_at)}</>}.
            </p>
          )}
        </div>
      )}
    </Card>
  );
}

function History({ models, selected, onSelect }: { models: ModelOut[]; selected: string; onSelect: (v: string) => void }) {
  return (
    <Card title="Version history" subtitle="Promotion gate: a new version goes live only if its holdout PR-AUC is at least the live model's, re-scored on the same holdout.">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[40rem] text-left text-sm">
          <thead className="border-b border-line text-xs text-ink-muted">
            <tr>
              <th scope="col" className="py-2 pr-3 font-medium">Version</th>
              <th scope="col" className="py-2 pr-3 font-medium">Kind</th>
              <th scope="col" className="py-2 pr-3 font-medium">Trained</th>
              <th scope="col" className="py-2 pr-3 text-right font-medium">Rows</th>
              <th scope="col" className="py-2 pr-3 text-right font-medium">PR-AUC</th>
              <th scope="col" className="py-2 font-medium">Promotion</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => {
              const ev: Evaluation | undefined = metricsOf(m).holdout;
              const promo = m.promotion as Promotion | null;
              const gate = gateComparison(promo);
              const isSel = m.version === selected;
              return (
                <tr key={m.version} className={`border-b border-line/70 last:border-0 ${isSel ? "bg-console-raised" : ""}`}>
                  <td className="py-2 pr-3">
                    <button
                      type="button"
                      onClick={() => onSelect(m.version)}
                      aria-pressed={isSel}
                      className="text-left font-mono text-ink hover:text-sev-info hover:underline"
                    >
                      {m.version}
                    </button>
                    {m.is_active && (
                      <span className="ml-2 rounded bg-sev-low/15 px-1.5 py-px text-[10px] font-semibold uppercase tracking-wide text-ink ring-1 ring-sev-low/50">
                        active
                      </span>
                    )}
                  </td>
                  <td className="py-2 pr-3 text-ink-muted">{modelKind(metricsOf(m))}</td>
                  <td className="py-2 pr-3 text-ink-muted">{formatDateTime(m.created_at)}</td>
                  <td className="py-2 pr-3 text-right font-mono tabular text-ink-muted">{m.train_rows.toLocaleString()}</td>
                  <td className="py-2 pr-3 text-right font-mono tabular">{n3(ev?.pr_auc)}</td>
                  <td className="py-2 text-ink-muted">
                    {promo ? (
                      <>
                        <span className="font-medium text-ink">{promo.promoted ? "Promoted" : "Not promoted"}</span>
                        {promo.reason && <span className="block text-xs">{promo.reason}</span>}
                        {gate && !promo.reason?.includes("PR-AUC") && <span className="block text-xs font-mono">{gate}</span>}
                      </>
                    ) : (
                      "n/a"
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

/** Train button + status of the background run (POST/GET /api/models/train). */
function TrainPanel({ onFinished }: { onFinished: () => void }) {
  const { session, logout } = useAuth();
  const [error, setError] = useState<string | null>(null);
  const [lastSeen, setLastSeen] = useState<TrainingOut["status"] | null>(null);
  const { result, reload } = usePolling((signal) => api.trainingStatus(signal), lastSeen === "running" ? 3_000 : 30_000, [lastSeen]);
  const status = dataOf(result);

  if (status && status.status !== lastSeen) {
    // Render-time sync of derived state (React's documented pattern): when a
    // run we watched finishes, refresh the model list once.
    setLastSeen(status.status);
    if (lastSeen === "running" && status.status !== "running") onFinished();
  }

  async function start() {
    if (!session) return;
    setError(null);
    try {
      await api.startTraining(session.token);
      reload();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) logout();
      setError(err instanceof ApiError ? err.detail : "Could not start training.");
    }
  }

  const running = status?.status === "running";
  const now = useNow();
  const schedule = now !== null ? scheduleText(status?.schedule, now, formatDateTime) : null;
  return (
    <div className="w-full max-w-sm space-y-2 sm:w-auto">
      {session ? (
        <button
          type="button"
          onClick={start}
          disabled={running}
          className="w-full rounded-md bg-sev-info px-4 py-2 text-sm font-semibold text-console-bg hover:brightness-110 disabled:opacity-60 sm:w-auto"
        >
          {running ? "Training…" : "Train model"}
        </button>
      ) : (
        <p className="text-sm text-ink-muted">
          <Link href="/login?next=/model" className="text-ink underline underline-offset-2">
            Log in
          </Link>{" "}
          to train a new version.
        </p>
      )}
      {status && status.status !== "idle" && (
        <details className="text-xs text-ink-muted" open={running}>
          <summary className="cursor-pointer">
            Last run: <span className="font-medium text-ink">{status.status}</span>
            {status.started_by && <> by {status.started_by === "scheduler" ? "the weekly schedule" : status.started_by}</>}
          </summary>
          {status.output_tail.length > 0 && (
            <pre className="mt-2 max-h-48 overflow-auto rounded-md bg-console-raised p-2 font-mono text-[11px] text-ink ring-1 ring-line">
              {status.output_tail.join("\n")}
            </pre>
          )}
        </details>
      )}
      {schedule && <p className="text-xs text-ink-muted">{schedule}</p>}
      {error && <p role="alert" className="text-sm text-sev-high">{error}</p>}
    </div>
  );
}
