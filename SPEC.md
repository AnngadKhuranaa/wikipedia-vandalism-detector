# Revert — Real-time Wikipedia Vandalism & Edit-War Detector

## 1. One-liner
Revert streams every English Wikipedia article edit in real time, scores it for vandalism with a two-stage ML model, explains why it was flagged, detects edit wars and breaking-news spikes, and learns from human reviewer feedback.

## 2. Problem
- English Wikipedia receives edits every second; vandalism must be caught fast.
- Edit wars (users repeatedly reverting each other) damage articles and are hard to spot as they happen.
- Sudden bursts of edits on a page often signal breaking news before it trends elsewhere.

## 3. Scope

### In scope
- English Wikipedia (`enwiki`), main/article namespace (0), edits only
- Real-time ingestion → Kafka-compatible broker (Redpanda) → processing → TimescaleDB
- Stage 1 model: metadata features on every edit (LightGBM)
- Stage 2 model (Advanced): text features from the actual diff, only for edits Stage 1 finds suspicious
- Per-edit explanations (SHAP top features)
- Edit-war detection and per-page spike detection
- Automatic labels from reverts + human reviewer feedback labels
- Retraining pipeline with a promotion gate (new model must beat current on holdout)
- Benchmark against Wikimedia's own revert-risk model on a sample
- Dashboard: live feed, edit detail, edit wars, trending, analytics, model, system health

### Out of scope
- Other languages, other Wikimedia projects
- Taking any action on Wikipedia (Revert is read-only toward Wikipedia; it never edits or reverts)
- Public user accounts (only seeded reviewer accounts)

## 4. Tech stack (all open-source, $0 software cost)
| Layer | Choice |
|---|---|
| Language (backend) | Python 3.12, shared package `revert_core` |
| Ingestion | Async SSE client for Wikimedia EventStreams |
| Broker | Redpanda (Kafka API), single node; client: confluent-kafka or aiokafka |
| Storage | TimescaleDB (Postgres 16 + Timescale), SQLAlchemy 2 + Alembic |
| ML | pandas, LightGBM, scikit-learn, SHAP, MLflow (local file store as model registry) |
| API | FastAPI + WebSockets, JWT auth for reviewers |
| Frontend | Next.js (App Router) + TypeScript + Tailwind + Recharts |
| Observability | Prometheus-style metrics endpoint per service; optional Grafana; Redpanda Console in dev |
| Tests | pytest |
| Dev | docker-compose |
| Production | One Linux VM (Azure, paid from credits; ~4 GB RAM) running docker compose + Caddy (auto HTTPS); frontend on Vercel (free); CI/CD with GitHub Actions |

## 5. Repo structure
```
revert/
  services/
    ingestor/     # EventStreams -> Redpanda topic edits.raw
    worker/       # consumer: features, scoring, storage, detectors
    labeler/      # scheduled: revert labels for older edits
    api/          # FastAPI REST + WebSocket
  packages/
    revert_core/  # shared models, db, config, feature code
  ml/             # training, evaluation, benchmark scripts
  web/            # Next.js dashboard
  infra/          # docker-compose.yml, docker-compose.prod.yml, Caddyfile
  docs/           # STREAMS.md, ARCHITECTURE.md
  SPEC.md
  CLAUDE.md
```

## 6. Data flow
1. **Ingestor** connects to Wikimedia EventStreams, keeps only enwiki namespace-0 edits, produces JSON to topic `edits.raw` (key = page id). Resumes after disconnect using the last event id.
2. **Worker** (consumer group `scorers`) reads `edits.raw`:
   - idempotent upsert into `edits` (dedupe by revision id)
   - computes metadata features (+ rolling window features from Timescale)
   - Stage 1 score; if above threshold, fetch diff from the MediaWiki API and run Stage 2
   - stores score, explanation, flag status; publishes flagged edits to `edits.flagged`
3. **Detectors** (in worker, on timers) compute edit wars and spikes from recent data.
4. **Labeler** (every 30 min) finds edits older than 48 h and asks the MediaWiki API whether they were reverted; writes auto labels.
5. **API** serves REST + pushes `edits.flagged`, new edit wars and spikes over WebSockets.
6. **Training** (manual button or weekly schedule) builds a dataset from auto labels + reviewer labels, trains, evaluates on a time-based holdout, promotes only if better.

## 7. Data model (TimescaleDB)
- **edits** (hypertable on `ts`): rev_id (PK with ts), page_id, page_title, user_name, user_is_anon, user_is_bot, is_minor, comment, old_len, new_len, byte_delta, is_revert (bool), reverted_rev_ids (array, nullable), ts
- **scores**: rev_id, model_version, stage1_score, stage2_score (nullable), final_score, flagged (bool), top_features (jsonb), scored_at
- **labels**: rev_id, source (AUTO_REVERT | REVIEWER), label (VANDALISM | OK | UNSURE), reviewer_id (nullable), created_at; reviewer label overrides auto label
- **edit_wars**: id, page_id, page_title, users (array), revert_count, started_at, last_activity_at, status (ACTIVE | COOLED)
- **spikes**: id, page_id, page_title, window_start, edit_count, baseline_mean, z_score, detected_at
- **model_versions**: version, created_at, train_rows, metrics (jsonb), is_active, benchmark (jsonb)
- **reviewers**: id, email, password_hash, created_at
- Continuous aggregates: edits per hour (by anon/registered/bot), flags per hour, per-page edits per 15 min
- Retention: raw `edits` 14 days; aggregates and labeled rows kept longer (labeled edits copied to `training_examples`)

## 8. ML design
### Labels
- **Auto:** an edit later reverted (MediaWiki revision tag `mw-reverted`, or referenced in a later revert's reverted ids) = VANDALISM-proxy; not reverted after 48 h = OK. Note in docs: reverts include good-faith mistakes, so labels are noisy.
- **Reviewer:** human verdicts from the dashboard; highest priority.
- **Bootstrap:** before live data accumulates, pull the last ~30 days of enwiki recent changes + revert tags via the MediaWiki API to build the first training set.

### Stage 1 features (every edit, cheap)
byte_delta, abs_delta, relative size change, user_is_anon, user_is_bot, is_minor, comment empty/length, hour of day, page edits in last 15 min / 24 h, user edits in last 1 h, user previously reverted (from our data), new page vs existing.

### Stage 2 features (Advanced; only suspicious edits)
From the diff's added/removed text: profanity hits, ALL-CAPS ratio, repeated characters, added external links, removed references/citations, text removed entirely (blanking), TF-IDF character n-grams of added text (linear model), combined with Stage 1 output in a final model.

### Explanations
SHAP TreeExplainer on the LightGBM model → top 5 features with direction, stored in `scores.top_features`.

### Evaluation
Time-based split (train on older, test on newest). Report PR-AUC, precision@top-100 per day, recall at the chosen threshold, calibration. Threshold chosen for a target precision.

### Promotion gate
New model becomes active only if PR-AUC on the shared holdout ≥ current model's. All versions tracked in MLflow + `model_versions`.

### Benchmark
On a random sample of scored edits, fetch Wikimedia's own revert-risk prediction (Lift Wing inference API; check the current endpoint and rate limits) and compare against ours on the same labels.

## 9. Detectors
- **Edit war:** on one page, ≥ 3 revert edits involving the same ≥ 2 users within 60 minutes → ACTIVE; no revert for 2 hours → COOLED.
- **Spike:** per page, 15-minute edit count vs its own 7-day 15-minute baseline; spike if count ≥ 5 and z-score ≥ 4.
- All thresholds in config.

## 10. API (prefix /api)
- GET /edits/live?limit= (recent scored edits), GET /edits/{rev_id} (detail + features + explanation + diff HTML + labels)
- GET /flags?status=&min_score=
- POST /edits/{rev_id}/review {label} (reviewer auth)
- GET /edit-wars?status=ACTIVE, GET /edit-wars/{id}
- GET /trending (spikes + top edited pages)
- GET /analytics/hourly?days=7
- GET /models, GET /models/active, POST /models/train (reviewer auth)
- GET /health/system (events/sec, consumer lag, p95 processing latency, errors, last event time)
- POST /auth/login, GET /auth/me
- WebSocket /ws/live: channels `flagged`, `edit_wars`, `spikes`, `health`

## 11. Screens
1. **Live feed (console):** scrolling stream of edits; flagged ones highlighted with score; filters (flagged only, anon only, min score); pause button
2. **Edit detail:** page title + link to the real diff on Wikipedia, rendered diff, score gauge, "why flagged" bar chart (SHAP), labels, reviewer buttons (Vandalism / OK / Unsure)
3. **Edit wars (console):** active wars as cards (page, users, revert count, live timer), detail timeline
4. **Trending (newsroom style):** "What the world is editing right now" — spiking pages with headline-style cards, edit counts, sparklines
5. **Analytics:** edits per hour, flag rate over time, anon vs registered vs bot, flag rate by hour of day
6. **Model:** active version, metrics, precision/recall curve, feature importance, version history, benchmark vs Wikimedia, Train button
7. **System health:** events/sec, consumer lag, processing latency p95, error count, uptime of each service

## 12. Design direction: hybrid
- **Console pages** (live feed, edit wars, detail, health): dark (#0A0C10 background, #11151C surfaces), monospace for streams (JetBrains Mono), UI font Inter. Severity colours: high #F2555A, medium #FFB224, low #4CC38A, info #5B9BF8. Live blinking dot on streaming views.
- **Newsroom page** (trending, and analytics headers): warm paper background (#F7F5F0), serif headlines (Source Serif 4 or Newsreader), clean cards, sparklines.
- Never colour-only: severity always also shown as text.
- Original logo: a circular "undo" arrow. Do not use Wikipedia/Wikimedia logos. Footer: "Not affiliated with the Wikimedia Foundation. Edit content © Wikipedia contributors, CC BY-SA."

## 13. Non-functional
- Wikimedia API etiquette: descriptive User-Agent with contact email on every request; respect rate limits; batch API calls (up to 50 revisions per request); back off on errors.
- At-least-once processing; idempotent writes by rev_id.
- Graceful reconnect for EventStreams and broker.
- Config via environment variables; `.env.example` provided.
- Metrics endpoint on every service.
- Tests: feature functions, detectors, labeler logic, idempotency, API routes.

## 14. Interview talking points
Kafka partitions keyed by page, consumer groups and lag, at-least-once + idempotency, backpressure, two-stage scoring to control API cost, noisy labels from reverts, time-based validation, SHAP explanations, promotion gates, comparing against a production model, retention policies and continuous aggregates.
