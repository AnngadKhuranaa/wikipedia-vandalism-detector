# syntax=docker/dockerfile:1.7
# Build from the repo root:
#   docker build -f services/labeler/Dockerfile --build-arg BASE_IMAGE=revert-base:local .
ARG BASE_IMAGE=revert-base:local
FROM ${BASE_IMAGE}

COPY services/labeler services/labeler
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -e services/labeler

USER revert
EXPOSE 9103
CMD ["python", "-m", "labeler"]
