# Revert

Real-time English Wikipedia vandalism and edit-war detector. See [SPEC.md](SPEC.md) for scope and design.

> Not affiliated with the Wikimedia Foundation. Edit content © Wikipedia contributors, CC BY-SA.

## Layout

```
packages/revert_core/   shared config (all thresholds), logging, db session
services/ingestor/      EventStreams -> Redpanda topic edits.raw
services/worker/        consumer: features, scoring, storage, detectors
services/labeler/       scheduled revert labels
services/api/           FastAPI REST + WebSocket
migrations/             Alembic migrations (TimescaleDB)
ml/                     training, evaluation, benchmark
web/                    Next.js dashboard
infra/                  docker compose (dev + prod), Caddyfile, Dockerfiles, deploy/backup scripts
docs/                   design notes
```

## Prerequisites

Python 3.12, Node 20+, Docker with Compose v2.

## Setup

```bash
cp .env.example .env                      # set REVERT_WIKIMEDIA__CONTACT_EMAIL
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt       # all packages in editable mode + dev tools
(cd web && npm install)
```

## Run

```bash
# Infrastructure: Redpanda, Redpanda Console, TimescaleDB
docker compose -f infra/docker-compose.yml up -d --wait

# Database migrations
alembic upgrade head

# Services (each in its own terminal)
python -m ingestor
python -m worker
python -m labeler
uvicorn api.main:app --reload             # http://localhost:8000/healthz

# Dashboard
cd web && npm run dev                     # http://localhost:3000
```

| Service | Host address |
|---|---|
| Kafka API (Redpanda) | `localhost:19092` |
| Redpanda Console | http://localhost:8080 |
| TimescaleDB | `localhost:5435` (user/pass/db `revert`) |
| API | http://localhost:8000 |
| Ingestor metrics | http://localhost:9101/metrics |
| Worker metrics | http://localhost:9102/metrics |
| Labeler metrics | http://localhost:9103/metrics |

TimescaleDB is published on host port **5435** to avoid clashing with other local Postgres instances. Override it with `POSTGRES_PORT`, and update `REVERT_DB__URL` to match.

Stop with `docker compose -f infra/docker-compose.yml down`. Add `-v` to wipe the data volumes.

## Bootstrap training set

The first model trains on the last 30 days of enwiki article edits, pulled from the MediaWiki recent changes API (no database needed):

```bash
python ml/bootstrap_dataset.py             # fetch (~6.5k requests, ~5-6 h at the API's pace) + build
python ml/bootstrap_dataset.py build       # recompute features/labels from the raw parts
python ml/bootstrap_dataset.py --days 0.02 --out /tmp/smoke   # ~30 min smoke run
```

Output goes to `data/bootstrap/` (gitignored): `dataset.parquet`, `report.json`, `REPORT.md`. The fetch is resumable: interrupt it and run again, and it continues from the cursor in `fetch_state.json`. Delete the folder to start a new window. Labels are the revert proxy from SPEC §8 (VANDALISM = reverted within 48 h). Reverts include good-faith mistakes, so the labels are noisy. Edits younger than 48 h at fetch time stay unlabelled (`label` is null).

## Train the Stage 1 model

```bash
brew install libomp                        # macOS only: LightGBM's OpenMP runtime
python ml/train.py                         # bootstrap + training_examples + reviewer labels
python ml/train.py --no-promote            # record the version, never activate it
```

Prints an evaluation report (also saved to `data/models/<version>/REPORT.md`): time-based train / validation / holdout split, PR-AUC, precision@100 per day, recall at the threshold, calibration, comparison with rules-v0 and the active model, mean |SHAP| feature importance. The threshold is chosen on validation for `REVERT_SCORING__TARGET_PRECISION`. The new version becomes active only if its holdout PR-AUC is at least the active model's on the same holdout (rules-v0 if there is none). Every run goes to MLflow (`mlflow.db` + `mlartifacts/`, gitignored) and to `model_versions`.

The worker picks up a newly active model within `REVERT_WORKER__MODEL_POLL_SECONDS` (default 30 s) without a restart, and falls back to rules-v0 if no model is active. To roll back, activate an older version: `UPDATE model_versions SET is_active = (version = '<old>')`.

## Configuration

All settings live in [`revert_core/config.py`](packages/revert_core/src/revert_core/config.py) and are overridden through `REVERT_*` environment variables, with `__` for nested groups (e.g. `REVERT_SPIKE__MIN_Z_SCORE=4.0`). See [.env.example](.env.example).

## Checks

```bash
ruff check . && ruff format --check .
mypy
pytest
(cd web && npm run lint)
```

## New migration

```bash
alembic revision -m "describe change"     # edit the generated file in migrations/versions/
alembic upgrade head
```

## Deploy

Production runs on one Azure VM (docker compose + Caddy, automatic HTTPS) with the dashboard on Vercel. GitHub Actions (`.github/workflows/ci.yml`) checks every pull request; each push to `main` builds the images, pushes them to ghcr.io and deploys over SSH (pull, migrate, `up -d`). Step-by-step setup, secrets, backups and cost checks: [docs/DEPLOY.md](docs/DEPLOY.md).

Build the images locally (from the repo root):

```bash
docker build -f infra/docker/base.Dockerfile -t revert-base:local .
docker build -f services/api/Dockerfile --build-arg BASE_IMAGE=revert-base:local -t revert-api:local .
```
