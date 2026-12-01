# syntax=docker/dockerfile:1.7
# Build from the repo root:
#   docker build -f services/worker/Dockerfile --build-arg BASE_IMAGE=revert-base:local .
ARG BASE_IMAGE=revert-base:local
FROM ${BASE_IMAGE}

COPY services/worker services/worker
# revert_core[ml]: LightGBM + numpy to serve the active Stage 1 model.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -e "packages/revert_core[ml]" -e services/worker

USER revert
EXPOSE 9102
CMD ["python", "-m", "worker"]
