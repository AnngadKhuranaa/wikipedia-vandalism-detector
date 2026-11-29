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
infra/                  docker compose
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
python ml/bootstrap_dataset.py             # fetch (~4.5k requests, ~1.5 h) + build
python ml/bootstrap_dataset.py build       # recompute features/labels from the raw parts
python ml/bootstrap_dataset.py --days 0.02 --out /tmp/smoke   # ~30 min smoke run
```

Output goes to `data/bootstrap/` (gitignored): `dataset.parquet`, `report.json`, `REPORT.md`. The fetch is resumable: interrupt it and run again, and it continues from the cursor in `fetch_state.json`. Delete the folder to start a new window. Labels are the revert proxy from SPEC §8 (VANDALISM = reverted within 48 h). Reverts include good-faith mistakes, so the labels are noisy. Edits younger than 48 h at fetch time stay unlabelled (`label` is null).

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
