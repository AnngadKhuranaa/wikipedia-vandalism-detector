"""Prometheus metrics for the labeler (served on REVERT_LABELER__METRICS_PORT)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

RUNS = Counter("labeler_runs", "Labelling runs", ["outcome"])  # ok | error
RUN_DURATION = Histogram(
    "labeler_run_duration_seconds",
    "Wall time of one labelling run",
    buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1800),
)
LABELS_WRITTEN = Counter("labeler_labels_written", "New AUTO_REVERT labels", ["label"])
EXAMPLES_WRITTEN = Counter("labeler_training_examples_written", "New training_examples rows")
MISSING_FEATURES = Counter(
    "labeler_examples_missing_features",
    "Labelled edits not copied to training_examples: no stored feature snapshot",
)
REVISIONS_MISSING = Counter(
    "labeler_revisions_missing",
    "Revisions the API reports missing (deleted / suppressed); recorded in label_skips",
)
REVISIONS_UNRESOLVED = Counter(
    "labeler_revisions_unresolved", "Revisions absent from the API response; retried next run"
)
API_REQUESTS = Counter("labeler_api_requests", "MediaWiki API requests (including retries)")
API_RETRIES = Counter("labeler_api_retries", "MediaWiki API requests that were retried")
ERRORS = Counter("labeler_errors", "Failed runs by stage", ["stage"])  # api | db | other
BACKLOG = Gauge("labeler_backlog", "Edits past the horizon still without an auto label")
LAST_SUCCESS_TS = Gauge(
    "labeler_last_success_timestamp_seconds", "Wall time the last run finished successfully"
)
