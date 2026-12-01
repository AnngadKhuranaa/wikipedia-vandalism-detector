# syntax=docker/dockerfile:1.7
# Shared base for every Revert Python service: Python 3.12, the OpenMP runtime
# LightGBM needs, a non-root user and revert_core installed. Service images
# (services/*/Dockerfile) start FROM this and add only their own package.
#
#   docker build -f infra/docker/base.Dockerfile -t revert-base:local .
#
# Packages are installed editable so the container keeps the repo layout under
# /app: the API finds ml/train.py and alembic.ini/migrations/ there, exactly
# as in development.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    REVERT_ENV=prod \
    REVERT_LOG_JSON=true

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin revert

WORKDIR /app
COPY packages/revert_core packages/revert_core
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -e packages/revert_core

# Service images run as this user after their own `pip install`.
# USER revert is set there, not here, because installing needs root.
