"""Prometheus metrics for the worker (served on REVERT_WORKER__METRICS_PORT).

Counters and histograms are for Prometheus (``rate()``, ``histogram_quantile()``).
The ``*_per_second`` and ``*_p95_*`` gauges are computed in-process over a
sliding window so ``/health/system`` can read them from a single scrape,
without a Prometheus server.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable

from prometheus_client import Counter, Gauge, Histogram

MESSAGES_CONSUMED = Counter("worker_messages_consumed", "Records fetched from edits.raw")
EDITS_INSERTED = Counter("worker_edits_inserted", "New rows written to edits")
EDITS_DUPLICATE = Counter(
    "worker_edits_duplicate", "Edits skipped because the rev_id was already stored (replays)"
)
EDITS_SCORED = Counter("worker_edits_scored", "New rows written to scores")
FLAGS_PUBLISHED = Counter(
    "worker_flags_published", "Flagged edits produced to edits.flagged (replays publish again)"
)
# stage: parse|db|db_row|score|publish|commit
ERRORS = Counter("worker_errors", "Processing errors", ["stage"])
BATCH_SIZE = Histogram(
    "worker_batch_size", "Records per poll batch", buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000)
)
BATCH_DURATION = Histogram(
    "worker_batch_duration_seconds",
    "Parse + DB write + scoring + publish + offset commit, per batch",
)
PROCESSING_LATENCY = Histogram(
    "worker_processing_latency_seconds",
    "Per edit: produced to edits.raw -> stored and committed (includes time spent in lag)",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 300, 1800),
)
CONSUMER_LAG = Gauge(
    "worker_consumer_lag", "Records behind the partition high-water mark", ["partition"]
)
CONSUMER_LAG_TOTAL = Gauge("worker_consumer_lag_total", "Sum of lag over assigned partitions")
CONSUMED_PER_SECOND = Gauge("worker_consumed_per_second", "Records consumed/sec, sliding window")
LATENCY_P95 = Gauge(
    "worker_processing_latency_p95_seconds", "p95 of processing latency, sliding window"
)
LAST_COMMIT_TS = Gauge("worker_last_commit_timestamp_seconds", "Wall time of last offset commit")
MODEL_INFO = Gauge(
    "worker_model_info", "1 for the model version scoring edits (rules-v0 = fallback)", ["version"]
)
MODEL_RELOADS = Counter("worker_model_reloads", "Active model (re)loaded from model_versions")
MODEL_LOAD_ERRORS = Counter(
    "worker_model_load_errors", "Active model could not be loaded; previous scorer kept"
)

# detector: edit_wars|spikes; outcome: ok|db_unavailable|publish_failed|error
# Stage 2 (diff text). The API cost of Stage 2 is rate(worker_stage2_api_requests_total[1h]).
STAGE2_EDITS = Counter(
    "worker_stage2_edits",
    "Edits at or above the Stage 2 trigger, by outcome "
    "(scored | unavailable = revision text gone | error = API failed | disabled = no client)",
    ["outcome"],
)
STAGE2_API_REQUESTS = Counter(
    "worker_stage2_api_requests", "MediaWiki requests made for Stage 2 revision texts"
)
STAGE2_REVISIONS_FETCHED = Counter(
    "worker_stage2_revisions_fetched", "Revision texts downloaded for Stage 2"
)
STAGE2_CONTENT_CACHE_HITS = Counter(
    "worker_stage2_content_cache_hits", "Revision texts served from the in-memory cache"
)
STAGE2_FETCH_SECONDS = Histogram(
    "worker_stage2_fetch_seconds",
    "Time to get the diffs of one batch's Stage 2 edits",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)
DETECTOR_RUNS = Counter("worker_detector_runs", "Detector runs", ["detector", "outcome"])
DETECTOR_DURATION = Histogram(
    "worker_detector_duration_seconds",
    "One detector run (load, detect, write, publish)",
    ["detector"],
)
# change: new|updated|cooled
DETECTIONS_PUBLISHED = Counter(
    "worker_detections_published",
    "Edit-war / spike changes produced to detections.* (a rolled-back run publishes again)",
    ["detector", "change"],
)
EDIT_WARS_ACTIVE = Gauge("worker_edit_wars_active", "ACTIVE rows in edit_wars after the last run")


class SlidingWindow:
    """Timestamped samples kept for ``window`` seconds: rate and quantiles."""

    def __init__(self, window: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.window = window
        self._clock = clock
        self._samples: deque[tuple[float, float]] = deque()
        self._started = clock()

    def add(self, value: float, count: int = 1) -> None:
        now = self._clock()
        for _ in range(count):
            self._samples.append((now, value))
        self._evict(now)

    def _evict(self, now: float) -> None:
        cutoff = now - self.window
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def rate(self) -> float:
        """Samples per second over the window (or since start, if shorter)."""
        now = self._clock()
        self._evict(now)
        span = min(self.window, now - self._started)
        return len(self._samples) / span if span > 0 else 0.0

    def quantile(self, q: float) -> float | None:
        """Nearest-rank quantile of the values in the window; None if empty."""
        self._evict(self._clock())
        if not self._samples:
            return None
        values = sorted(v for _, v in self._samples)
        rank = max(1, math.ceil(q * len(values)))
        return values[rank - 1]
