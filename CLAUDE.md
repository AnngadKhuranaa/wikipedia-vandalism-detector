# CLAUDE.md — Revert

Read SPEC.md before any task. It is the source of truth for scope, data model, ML design and UI.

## Project
Revert: real-time English Wikipedia vandalism and edit-war detector. Python services (ingestor, worker, labeler, api) sharing `packages/revert_core`; Redpanda (Kafka API); TimescaleDB; Next.js dashboard in `web/`. Dev and prod both run via docker compose (`infra/`).

## Working rules
- Do ONLY the task in the current prompt. Do not build other sections of SPEC.md unless asked.
- Give a short plan (files to create/change) before writing code.
- Python: type hints everywhere, ruff + mypy clean, pydantic settings for config. No hardcoded thresholds; they live in `revert_core/config.py`.
- Every Wikimedia request must send the User-Agent from config (`Revert/0.1 (<contact email>)`), use batching, and back off on 429/5xx.
- Revert never writes to Wikipedia.
- Writes must be idempotent by rev_id (at-least-once delivery).
- SQL via SQLAlchemy or parameterized queries only; schema changes via Alembic migrations.
- ML: time-based splits only (never random split across time). Log every training run to MLflow.
- Write pytest tests for features, detectors, labeler logic and API routes. Run them before saying a task is done.
- Do not add dependencies without saying why. Never commit secrets; maintain `.env.example`.

## When finishing a task
1. Run ruff, mypy and pytest; fix failures.
2. Summarise what changed, files touched, and how to test manually.
3. Explain the single most important design decision in 3–5 lines (I must defend it in interviews).

## Commands (fill in as the project grows)
- `docker compose -f infra/docker-compose.yml up -d` — Redpanda, Redpanda Console, TimescaleDB
- `source .venv/bin/activate && pip install -r requirements-dev.txt` — editable install of all packages
- `alembic upgrade head` — apply migrations (TimescaleDB on localhost:5435)
- `python -m ingestor` / `python -m worker` / `python -m labeler` / `uvicorn api.main:app --reload`
- Ingestor: metrics at http://localhost:9101/metrics; resume cursor in `.state/ingestor_cursor.json` (delete it to start from live); stream notes in docs/STREAMS.md
- Worker: metrics at http://localhost:9102/metrics (`worker_consumer_lag_total`, `worker_processing_latency_p95_seconds`, …); replay test: `docker exec revert-redpanda-1 rpk group seek scorers --to start` (worker stopped) -> restart, `worker_edits_duplicate_total` rises, row count does not
- Scoring: Stage 1 features in `revert_core/features.py` (+ `rolling.py`, SQL and in-memory backends with a parity test), rule score v0 in `revert_core/rules.py` (weights in `RuleScoreSettings`). Watch flags: `docker exec revert-redpanda-1 rpk topic consume edits.flagged -f '%v\n'`; metrics `worker_edits_scored_total`, `worker_flags_published_total`
- Schema: `alembic check` must report no drift between `revert_core/tables.py` and migrations; worker DB tests use a throwaway `revert_test` database (override with `REVERT_TEST_DB_URL`)
- Labeler: `python -m labeler` runs now and every 30 min; metrics at http://localhost:9103/metrics (`labeler_backlog`, `labeler_labels_written_total{label}`, `labeler_runs_total{outcome}`, …). Reverted = `mw-reverted` tag OR covered by a revert in `edits`; rule shared with the bootstrap in `revert_core/labels.py`. Writes `labels` (AUTO_REVERT) + `training_examples` (edit + earliest `scores.features` snapshot) per 50-revision batch in one transaction; API-missing revisions go to `label_skips`. Shared MediaWiki client: `revert_core/mediawiki.py`. DB test fixture `db_engine` lives in the root `conftest.py`
- Bootstrap dataset: `python ml/bootstrap_dataset.py [fetch|build] [--days N] [--out DIR]` -> `data/bootstrap/{dataset.parquet,report.json,REPORT.md}`; resumable via `fetch_state.json` (rccontinue time cursor); features via `extract_stage1` + `HistoryIndex`, built per UTC day on a trimmed history (equivalence test in `ml/tests`)
- Training: `python ml/train.py [--no-promote] [--bootstrap PATH]` (macOS needs `brew install libomp`). Dataset = bootstrap Parquet + `training_examples`, latest non-UNSURE reviewer label overrides. Split train/valid/holdout by time; class weight in {1, sqrt, balanced} picked on validation PR-AUC; Platt scaling + threshold (target precision) fitted on validation; holdout only for metrics + the gate. Gate re-scores the active model (or rules-v0) on the new holdout; promotion = one transaction under an advisory lock. MLflow: `sqlite:///mlflow.db` (MLflow 3 refuses `file:` stores), registered model `revert-stage1`, alias `champion`. Report in `data/models/<version>/REPORT.md`
- Serving: `revert_core/model.py` (`Stage1Model`, needs `revert-core[ml]`) loads `model_versions.model_text`; SHAP = LightGBM `pred_contrib` (TreeSHAP, no `shap` package), scaled into calibrated log-odds. Worker: `worker/models.py` `ActiveModelSource` polls the active version every `worker.model_poll_seconds`, hot-reloads, keeps the previous scorer if a version will not load, rules-v0 when none is active; metrics `worker_model_info{version}`, `worker_model_reloads_total`, `worker_model_load_errors_total`
- Detectors (SPEC §9) run inside the worker on timers (`worker/detectors.py` `DetectorLoop`, every `check_interval_seconds`): `worker/edit_wars.py` (war = users reverting *each other*: reverter ∩ reverted authors, so patrollers reverting one vandal is not a war) and `worker/spikes.py` (reads the `page_edits_15m` continuous aggregate; baseline counts empty buckets as 0 and starts at our first stored edit; std floored at `spike.min_std`). Clock = event time (newest stored edit). Each run = one transaction under a `pg_try_advisory_xact_lock`, publish before commit. Topics `detections.edit_wars` / `detections.spikes` carry full-row snapshots (`EditWarEvent` / `SpikeEvent`, upsert by id). Watch: `docker exec revert-redpanda-1 rpk topic consume detections.spikes -f '%v\n'`; metrics `worker_detector_runs_total{detector,outcome}`, `worker_detections_published_total{detector,change}`, `worker_edit_wars_active`. DB tests that read the aggregate call `refresh_continuous_aggregate` themselves
- API: `uvicorn api.main:app --reload` (docs at http://localhost:8000/docs). REST + WebSocket under `/api` (`/api/ws/live?channels=flagged,edit_wars,spikes,health`), `/healthz` + `/metrics` at the root. Routes are sync `def` + sync SQLAlchemy (thread pool); MediaWiki diffs (`api/diffs.py`, compare API, LRU-cached, sanitised with nh3), metrics scraping (`api/health.py`) and the Kafka live feed (`api/live.py`, group `api-live`, latest offset, per-client bounded queue dropping oldest) are async. Seed reviewers: `python -m api.seed` (prints generated passwords; `--email`, `--reset`). Auth = scrypt hashes + HS256 JWT (`REVERT_API__JWT_SECRET`, required in prod). `POST /api/models/train` runs `ml/train.py` as a subprocess, one at a time; poll `GET /api/models/train`. Tests use `create_app(engine=..., diffs=..., metrics_fetch=..., live_feed=False)` with fakes from `api/testing.py`
- `cd web && npm run dev`
- `ruff check . && ruff format --check . && mypy && pytest`
