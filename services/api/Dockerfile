# syntax=docker/dockerfile:1.7
# Build from the repo root:
#   docker build -f services/api/Dockerfile --build-arg BASE_IMAGE=revert-base:local .
#
# Besides the API this image carries:
# - alembic + migrations/: the `migrate` one-shot in docker-compose.prod.yml
#   runs `alembic upgrade head` from this image before the services start;
# - ml/ + the training stack (requirements-ml.txt): POST /api/models/train runs
#   ml/train.py as a subprocess of the API (api/training.py).
ARG BASE_IMAGE=revert-base:local
FROM ${BASE_IMAGE}

COPY requirements-ml.txt ./
COPY services/api services/api
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -e "packages/revert_core[ml]" -e services/api -r requirements-ml.txt "alembic>=1.14"

COPY alembic.ini ./
COPY migrations migrations
COPY ml ml
# Training data, MLflow store and model reports (a volume in prod).
RUN mkdir -p /app/data && chown revert:revert /app/data

USER revert
EXPOSE 8000
# One process: the WebSocket hub and the training runner live in memory.
# --proxy-headers: Caddy terminates TLS in front of it.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header"]
