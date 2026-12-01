# syntax=docker/dockerfile:1.7
# Build from the repo root:
#   docker build -f services/ingestor/Dockerfile --build-arg BASE_IMAGE=revert-base:local .
ARG BASE_IMAGE=revert-base:local
FROM ${BASE_IMAGE}

COPY services/ingestor services/ingestor
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -e services/ingestor \
    # Resume cursor lives in /app/.state (a volume in prod); a named volume
    # mounted here inherits this ownership.
    && mkdir -p /app/.state && chown revert:revert /app/.state

USER revert
EXPOSE 9101
CMD ["python", "-m", "ingestor"]
