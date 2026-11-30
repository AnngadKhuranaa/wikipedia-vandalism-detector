"""/health/system: aggregate the services' Prometheus endpoints (SPEC §10, screen 7).

Every service already exposes ``/metrics``; the worker computes its rate and
p95 gauges in-process, so a single scrape per service is enough and no
Prometheus server is needed. Targets are scraped concurrently with a short
timeout; a target that does not answer is reported down, never an error.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx2
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy import Engine, text

Samples = dict[str, list[tuple[dict[str, str], float]]]
Fetch = Callable[[str], Awaitable[str]]


def parse_metrics(body: str) -> Samples:
    """Sample name (as exposed, e.g. ``worker_errors_total``) -> [(labels, value)]."""
    out: Samples = {}
    for family in text_string_to_metric_families(body):
        for s in family.samples:
            out.setdefault(s.name, []).append((dict(s.labels), float(s.value)))
    return out


def value(samples: Samples, name: str) -> float | None:
    """Sum over label sets (one value for unlabelled metrics); None if absent."""
    rows = samples.get(name)
    return None if not rows else sum(v for _, v in rows)


@dataclass
class ServiceHealth:
    up: bool
    error: str | None = None
    uptime_seconds: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


# Per service: the metrics surfaced on the health page.
SERVICE_METRICS: dict[str, tuple[str, ...]] = {
    "ingestor": (
        "ingestor_stream_connected",
        "ingestor_events_out_total",
        "ingestor_last_edit_timestamp_seconds",
        "ingestor_reconnects_total",
    ),
    "worker": (
        "worker_consumed_per_second",
        "worker_consumer_lag_total",
        "worker_processing_latency_p95_seconds",
        "worker_last_commit_timestamp_seconds",
        "worker_edits_scored_total",
        "worker_flags_published_total",
        "worker_edit_wars_active",
    ),
    "labeler": (
        "labeler_backlog",
        "labeler_last_success_timestamp_seconds",
        "labeler_labels_written_total",
    ),
}
# Counters summed into "errors" per service.
ERROR_METRICS = {
    "ingestor": ("ingestor_events_invalid_total",),
    "worker": ("worker_errors_total",),
    "labeler": ("labeler_errors_total",),
}


def summarize_service(name: str, samples: Samples, now: float) -> ServiceHealth:
    metrics: dict[str, Any] = {m: value(samples, m) for m in SERVICE_METRICS.get(name, ())}
    errors = [value(samples, m) for m in ERROR_METRICS.get(name, ())]
    metrics["errors_total"] = sum(e for e in errors if e is not None)
    if name == "worker":
        versions = [
            labels.get("version") for labels, v in samples.get("worker_model_info", []) if v
        ]
        metrics["model_version"] = versions[0] if versions else None
    # process_start_time_seconds comes from the Linux process collector only.
    started = value(samples, "process_start_time_seconds")
    return ServiceHealth(
        up=True,
        uptime_seconds=None if started is None else max(0.0, now - started),
        metrics=metrics,
    )


def _ts(seconds: float | None) -> datetime | None:
    return None if not seconds else datetime.fromtimestamp(seconds, UTC)


class SystemHealth:
    def __init__(
        self,
        engine: Engine,
        targets: Mapping[str, str],
        timeout_seconds: float,
        started_at: float,
        fetch: Fetch | None = None,
    ) -> None:
        self.engine = engine
        self.targets = dict(targets)
        self.timeout = timeout_seconds
        self.started_at = started_at
        self._fetch = fetch or self._http_fetch
        self._http: httpx2.AsyncClient | None = None

    async def _http_fetch(self, url: str) -> str:
        if self._http is None:
            self._http = httpx2.AsyncClient(timeout=self.timeout)
        response = await self._http.get(url)
        response.raise_for_status()
        return response.text

    async def _scrape(self, name: str, url: str, now: float) -> ServiceHealth:
        try:
            body = await asyncio.wait_for(self._fetch(url), timeout=self.timeout)
            return summarize_service(name, parse_metrics(body), now)
        except Exception as exc:  # down, timeout, bad payload: all mean "not healthy"
            return ServiceHealth(up=False, error=f"{type(exc).__name__}: {exc}"[:200])

    def _check_db(self) -> ServiceHealth:
        started = time.monotonic()
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
        except Exception as exc:
            return ServiceHealth(up=False, error=type(exc).__name__)
        return ServiceHealth(up=True, metrics={"latency_ms": (time.monotonic() - started) * 1000})

    async def snapshot(self) -> dict[str, Any]:
        now = time.time()
        names = list(self.targets)
        scraped, db = await asyncio.gather(
            asyncio.gather(*(self._scrape(n, self.targets[n], now) for n in names)),
            asyncio.to_thread(self._check_db),
        )
        services: dict[str, ServiceHealth] = dict(zip(names, scraped, strict=True))
        services["database"] = db
        services["api"] = ServiceHealth(up=True, uptime_seconds=now - self.started_at)

        worker = services.get("worker", ServiceHealth(up=False)).metrics
        ingestor = services.get("ingestor", ServiceHealth(up=False)).metrics
        down = [n for n, s in services.items() if not s.up]
        return {
            "status": "ok" if not down else ("down" if not db.up else "degraded"),
            "checked_at": datetime.fromtimestamp(now, UTC),
            "events_per_sec": worker.get("worker_consumed_per_second"),
            "consumer_lag": worker.get("worker_consumer_lag_total"),
            "p95_latency_seconds": worker.get("worker_processing_latency_p95_seconds"),
            "errors_total": sum(s.metrics.get("errors_total", 0) or 0 for s in services.values()),
            "last_event_time": _ts(ingestor.get("ingestor_last_edit_timestamp_seconds")),
            "services_down": down,
            "services": {
                n: {
                    "up": s.up,
                    "error": s.error,
                    "uptime_seconds": s.uptime_seconds,
                    "metrics": s.metrics,
                }
                for n, s in services.items()
            },
        }

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
