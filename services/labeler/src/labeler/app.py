"""Labelling run (SPEC §6.4): edits past the horizon -> revision tags -> auto labels.

Every ``labeler.interval_minutes``:

1. Page through edits older than ``labeler.revert_horizon_hours`` that have no
   AUTO_REVERT label yet, oldest first, ``wikimedia.api_batch_size`` (50) at a time.
2. Ask the API for their tags (one request per batch).
3. Reverted = ``mw-reverted`` tag, or a revert in our own data covers the edit
   (SPEC §8). ``revert_core.labels.auto_label`` turns that into VANDALISM / OK,
   with the same rule as the bootstrap dataset: a revert later than the horizon
   gives OK.
4. Write labels and copy edit + stored features to ``training_examples`` (one
   transaction per batch, idempotent by rev_id).

Revisions in the API's ``badrevids`` go to ``label_skips`` and are not asked
about again. Revisions missing from the response for another reason are left
for the next run (the keyset cursor moves past them, so a run cannot loop).
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from sqlalchemy.exc import SQLAlchemyError

from labeler import metrics
from labeler.store import Decision, LabelStore
from labeler.tags import MAX_REVIDS, fetch_revision_tags
from revert_core.config import Settings
from revert_core.labels import REVERTED_TAG, auto_label
from revert_core.logging import get_logger
from revert_core.mediawiki import ApiError, MediaWikiClient

log = get_logger("labeler")


@dataclass
class RunResult:
    batches: int = 0
    labels: Counter[str] = field(default_factory=Counter)
    examples: int = 0
    missing_features: int = 0
    missing_revisions: int = 0
    unresolved: int = 0
    backlog: int = 0


class Labeler:
    def __init__(
        self,
        settings: Settings,
        store: LabelStore,
        client: MediaWikiClient,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.store = store
        self.client = client
        self.clock = clock
        self.horizon = timedelta(hours=settings.labeler.revert_horizon_hours)
        self.batch_size = min(settings.wikimedia.api_batch_size, MAX_REVIDS)
        self.max_batches = settings.labeler.max_batches_per_run
        self.interval = timedelta(minutes=settings.labeler.interval_minutes)

    def run_once(self, stop: threading.Event | None = None) -> RunResult:
        now = self.clock()
        cutoff = now - self.horizon
        result = RunResult()
        after: tuple[datetime, int] | None = None
        while result.batches < self.max_batches and not (stop and stop.is_set()):
            candidates = self.store.candidates(cutoff, after, self.batch_size)
            if not candidates:
                break
            after = (candidates[-1].ts, candidates[-1].rev_id)
            requests, retries = self.client.requests, self.client.retries
            lookup = fetch_revision_tags(self.client, [c.rev_id for c in candidates])
            metrics.API_REQUESTS.inc(self.client.requests - requests)
            metrics.API_RETRIES.inc(self.client.retries - retries)

            decisions: list[Decision] = []
            for c in candidates:
                tags = lookup.tags.get(c.rev_id)
                if tags is None:
                    result.unresolved += c.rev_id not in lookup.missing
                    continue
                delay = c.reverted_at - c.ts if c.reverted_at is not None else None
                reverted = REVERTED_TAG in tags or c.reverted_at is not None
                label = auto_label(reverted, delay, now - c.ts, self.horizon)
                if label is not None:  # always set: every candidate is past the horizon
                    decisions.append(Decision(c.rev_id, c.ts, label, tags, c.reverted_at))
            missing = sorted(lookup.missing & {c.rev_id for c in candidates})
            written = self.store.write(decisions, missing)

            result.batches += 1
            result.labels.update(written.labels.values())
            result.examples += written.examples
            result.missing_features += written.without_features
            result.missing_revisions += written.skipped
            for label, n in Counter(written.labels.values()).items():
                metrics.LABELS_WRITTEN.labels(label=label).inc(n)
            metrics.EXAMPLES_WRITTEN.inc(written.examples)
            metrics.MISSING_FEATURES.inc(written.without_features)
            metrics.REVISIONS_MISSING.inc(written.skipped)
        metrics.REVISIONS_UNRESOLVED.inc(result.unresolved)
        result.backlog = self.store.backlog(cutoff)
        metrics.BACKLOG.set(result.backlog)
        return result

    def run_forever(self, stop: threading.Event) -> None:
        """Run now, then every interval, until ``stop`` is set. Failed runs are retried."""
        while not stop.is_set():
            started = time.monotonic()
            try:
                result = self.run_once(stop)
            except Exception as exc:  # keep the service alive; next run retries
                stage = (
                    "api"
                    if isinstance(exc, ApiError)
                    else "db"
                    if isinstance(exc, SQLAlchemyError)
                    else "other"
                )
                metrics.ERRORS.labels(stage=stage).inc()
                metrics.RUNS.labels(outcome="error").inc()
                log.exception("labelling run failed (%s); retrying next interval", stage)
            else:
                metrics.RUNS.labels(outcome="ok").inc()
                metrics.LAST_SUCCESS_TS.set(time.time())
                log.info(
                    "run done: %d batches, labels %s, %d training examples, "
                    "%d without features, %d missing revisions, %d unresolved, backlog %d",
                    result.batches,
                    dict(result.labels),
                    result.examples,
                    result.missing_features,
                    result.missing_revisions,
                    result.unresolved,
                    result.backlog,
                )
            finally:
                metrics.RUN_DURATION.observe(time.monotonic() - started)
            stop.wait(self.interval.total_seconds())
