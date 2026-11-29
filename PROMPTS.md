# Revert — Claude Code prompt sequence

How to use:
- Put SPEC.md and CLAUDE.md in an empty `revert/` folder (separate from Pulse).
- ONE prompt per session. Test, commit, push, then `/clear`.
- After each prompt run the "Understand it" prompt at the bottom, then change one small thing yourself.
- Use Copilot for small fixes and styling between prompts.
- Days 1–3 = Standard. Day 4 = Advanced (do it only if Days 1–3 are solid).

---

## Day 1 — Streaming backbone

### Prompt 1 — Scaffold
```
Read SPEC.md and CLAUDE.md. Create the repo structure from SPEC section 5:
- packages/revert_core (pydantic settings config with all thresholds from SPEC sections 8–9, logging, db session) installable in editable mode
- empty service packages: ingestor, worker, labeler, api (FastAPI with /healthz)
- infra/docker-compose.yml: Redpanda (single node, dev mode, low memory), Redpanda Console, TimescaleDB
- Alembic set up against TimescaleDB
- ruff, mypy, pytest configured; one passing test
- web/: Next.js App Router + TypeScript + Tailwind, empty home page
- .env.example, .gitignore, README with run commands
No features yet. Plan first, then implement.
```

### Prompt 2 — Explore the streams, then build the ingestor
```
Step 1: Investigate Wikimedia EventStreams. Connect briefly to the recentchange stream (and check whether mediawiki.revision-create or page_change exposes revert info like rev_is_revert / reverted revision ids). Write docs/STREAMS.md: available fields, which stream(s) we will use and why, how revert information can be detected, event id/resume behaviour, observed events/sec for enwiki namespace 0.
Step 2: Build services/ingestor: async SSE client, filter enwiki + namespace 0 + edits, normalise to a pydantic Edit model, produce JSON to topic edits.raw keyed by page id, resume from last event id after disconnect (persist it), exponential backoff, metrics (events in/out, reconnects). Proper User-Agent.
Tests for the filter and normalisation. Show me events arriving in Redpanda Console.
```

### Prompt 3 — Schema + worker storage
```
Implement the TimescaleDB schema from SPEC section 7 via Alembic: hypertable for edits, the other tables, indexes, continuous aggregates, 14-day retention policy on edits.
Build services/worker: consumer group 'scorers' on edits.raw, idempotent upsert by rev_id, manual offset commit after successful DB write, batch inserts, graceful shutdown, metrics (consumed/sec, lag, p95 processing latency, errors).
Tests: idempotency (same event twice -> one row), parsing.
```

### Prompt 4 — Features + rule score v0
```
Implement Stage 1 feature extraction in revert_core (SPEC section 8) including rolling features from TimescaleDB (page edits last 15 min / 24 h, user edits last hour, user previously reverted). Keep feature code shared between live scoring and training.
Add a transparent rule-based score v0 so the system is useful before the ML model exists. Store scores, publish flagged edits to topic edits.flagged.
Unit tests for every feature function.
```

---

## Day 2 — ML

### Prompt 5 — Bootstrap dataset
```
Write ml/bootstrap_dataset.py: using the MediaWiki API (batched, polite, resumable), pull enwiki namespace-0 recent changes for the last ~30 days, attach revert labels (mw-reverted tag / revert info), compute the same Stage 1 features (reuse revert_core), and save to Parquet with a data report (row count, label balance, time range). Use a time cursor so it can resume if interrupted.
```

### Prompt 6 — Labeler service
```
Build services/labeler: every 30 min, find edits older than 48 h without an auto label, query revision tags in batches of 50, write AUTO_REVERT labels (VANDALISM if reverted, OK otherwise), and copy labeled edits + features into training_examples. Metrics and tests with mocked API responses.
```

### Prompt 7 — Stage 1 model + explanations
```
Build ml/train.py: dataset = bootstrap + training_examples (+ reviewer labels overriding auto labels), time-based split, LightGBM with class imbalance handling, threshold chosen for a target precision from config, metrics from SPEC section 8, log run + model to MLflow, write model_versions row, promotion gate.
Worker: load the active model, hot-reload when the active version changes, score every edit, compute SHAP top-5 features into scores.top_features. Fall back to the rule score if no model.
Print an evaluation report and explain the metrics to me.
```

### Prompt 8 — Detectors
```
Implement the edit-war and spike detectors from SPEC section 9 as timed tasks in the worker, writing edit_wars and spikes, publishing new/updated ones for the API. Tests with synthetic event sequences (war starts, cools down; spike vs normal busy page).
```

---

## Day 3 — API + dashboard + deploy

### Prompt 9 — API
```
Build the FastAPI app from SPEC section 10: all REST routes, reviewer JWT auth (seed script for 2 reviewer accounts), review endpoint, WebSocket /ws/live fed by consuming edits.flagged and detector updates (separate consumer group), diff HTML fetched from the MediaWiki compare API and sanitised, /health/system aggregating service metrics. CORS for the Vercel domain from config. Tests for routes.
```

### Prompt 10 — Design system + live feed + edit detail
```
In web/: build the hybrid design system from SPEC section 12 (console dark theme, newsroom paper theme, severity badge with text, live dot, original undo-arrow logo as SVG, footer attribution). Typed API client + WebSocket hook with reconnect.
Build the Live feed and Edit detail screens from SPEC section 11 (SHAP bar chart, rendered diff, link to the real Wikipedia diff, reviewer buttons when logged in).
```

### Prompt 11 — Remaining screens
```
Build Edit wars, Trending (newsroom style), Analytics, Model and System health screens from SPEC section 11, plus reviewer login. Use Recharts. Responsive layout with a sidebar nav. Empty and loading states everywhere.
```

### Prompt 12 — Deployment
```
Prepare production:
- Dockerfiles for each Python service (shared base image) and infra/docker-compose.prod.yml (Redpanda with tight memory limits, TimescaleDB with a volume, ingestor, worker, labeler, api, Caddy with automatic HTTPS) sized for a ~4 GB RAM VM
- Caddyfile using the VM's free Azure DNS name
- GitHub Actions: on PR run ruff, mypy, pytest (Timescale + Redpanda service containers) and web lint/build; on main build images, push to GitHub Container Registry, deploy to the VM over SSH (docker compose pull && up -d), run Alembic migrations
- Vercel setup for web/ with the API URL env var
- Backups: nightly pg_dump of labels, model_versions, training_examples
Write docs/DEPLOY.md with exact manual steps: create the Azure VM (size, ports 80/443/22 only, DNS name label), install Docker, secrets, first deploy, and how to check the Azure cost estimate.
```

---

## Day 4 — Advanced (optional)

### Prompt 13 — Stage 2 text model
```
Implement Stage 2 from SPEC section 8: for edits with stage1_score above a config threshold, fetch the diff (batched, cached), extract text features + TF-IDF char n-grams of added text, train a Stage 2 model and a final combiner on the same time-based split, compare against Stage 1 alone, and wire it into the worker. Report how many API calls per hour Stage 2 costs and how much it improves precision.
```

### Prompt 14 — Feedback loop + benchmark
```
1. Retraining loop: POST /models/train and a weekly schedule run ml/train.py including reviewer labels; promotion gate; model page shows version history and why a version was or wasn't promoted.
2. Benchmark: ml/benchmark.py samples recently labeled edits, fetches Wikimedia's revert-risk predictions (Lift Wing; check current endpoint, polite rate), compares PR-AUC and precision@k with ours, stores results in model_versions.benchmark, shown on the Model page.
```

### Prompt 15 — Docs for interviews
```
Write docs/ARCHITECTURE.md: mermaid system diagram, event lifecycle from Wikipedia to dashboard, partitioning and consumer-group design, delivery guarantees and idempotency, what happens under backpressure, two-stage scoring and its cost trade-off, label noise, validation strategy, promotion gate, scaling to all Wikipedias (100x). End with 25 likely interview questions and concise answers. Polish README: features, screenshots placeholders, architecture image, run locally in 5 minutes, live demo link.
```

---

## "Understand it" prompt (after every prompt)
```
Explain what you just built as if I must defend it in an interview: walk through the key files in order, the 2-3 most important design decisions and their alternatives, and ask me 3 questions to check my understanding. Do not change any code.
```
