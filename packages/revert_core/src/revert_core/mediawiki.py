"""MediaWiki Action API client: serial, paced, retrying (CLAUDE.md / SPEC §13 etiquette).

Every request carries the User-Agent from config and ``maxlag``; HTTP 429/5xx,
``maxlag`` / ``ratelimited`` API errors and network errors are retried with
exponential backoff, honouring ``Retry-After``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx2

from revert_core.backoff import Backoff
from revert_core.config import WikimediaSettings
from revert_core.logging import get_logger

log = get_logger("revert_core.mediawiki")

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
RETRYABLE_API_ERRORS = frozenset({"maxlag", "ratelimited", "internal_api_error_DBQueryError"})


def make_http_client(wm: WikimediaSettings) -> httpx2.Client:
    """HTTP client with the required User-Agent (raises if no contact email is set)."""
    # httpx2 logs every request URL at INFO; far too chatty for batch jobs.
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    return httpx2.Client(headers={"User-Agent": wm.user_agent}, timeout=wm.request_timeout_seconds)


class ApiError(Exception):
    """Non-retryable API failure, or retries exhausted."""


def _retry_after(response: httpx2.Response) -> float | None:
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError):
            return None


class MediaWikiClient:
    """Serial, paced Action API GETs with retries (CLAUDE.md etiquette rules)."""

    def __init__(
        self,
        http: httpx2.Client,
        wm: WikimediaSettings,
        interval_seconds: float,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.http = http
        self.wm = wm
        self.interval = interval_seconds
        self.sleep = sleep
        self.clock = clock
        self.requests = 0
        self.retries = 0
        self._last: float | None = None

    def _pace(self) -> None:
        if self._last is not None:
            wait = self.interval - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()

    def close(self) -> None:
        self.http.close()

    def query(self, params: Mapping[str, str]) -> dict[str, Any]:
        full = {"format": "json", "formatversion": "2", "maxlag": str(self.wm.maxlag_seconds)}
        full.update(params)
        backoff = Backoff(self.wm.backoff_initial_seconds, self.wm.backoff_max_seconds)
        failures = 0
        while True:
            self._pace()
            self.requests += 1
            retry_after: float | None = None
            try:
                response = self.http.get(self.wm.api_url, params=full)
            except httpx2.TransportError as exc:
                reason = f"{type(exc).__name__}: {exc}"
            else:
                if response.status_code == 200:
                    data: dict[str, Any] = response.json()
                    error = data.get("error")
                    if not error:
                        return data
                    code = error.get("code", "")
                    if code not in RETRYABLE_API_ERRORS:
                        raise ApiError(f"API error {code}: {error.get('info', '')}")
                    reason, retry_after = f"api error {code}", _retry_after(response)
                elif response.status_code in RETRYABLE_STATUS:
                    reason, retry_after = f"HTTP {response.status_code}", _retry_after(response)
                else:
                    raise ApiError(f"HTTP {response.status_code}: {response.text[:200]}")
            failures += 1
            self.retries += 1
            if failures > self.wm.max_retries:
                raise ApiError(f"giving up after {failures} attempts: {reason}")
            delay = backoff.next_delay(retry_after)
            log.warning("retrying in %.1fs (%s)", delay, reason)
            self.sleep(delay)
