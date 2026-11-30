"""Edit diffs from the MediaWiki compare API, sanitised for the dashboard.

- Wikimedia etiquette (SPEC §13): the configured User-Agent, ``maxlag``, at
  most ``diff_max_concurrency`` requests in flight, backoff on 429/5xx/maxlag
  honouring Retry-After. Retries are few: someone is waiting for the page.
- A revision pair's diff never changes, so results are cached (LRU).
- The compare API returns bare ``<tr>`` rows. They are wrapped in a
  ``<table>`` before sanitising (an HTML5 fragment parser drops table rows
  found outside a table) and cleaned with nh3 against an allow-list of the
  tags and attributes a diff table uses. No scripts, links, styles or event
  handlers survive.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from typing import Protocol

import httpx2
import nh3

from revert_core.backoff import Backoff
from revert_core.config import ApiSettings, WikimediaSettings
from revert_core.logging import get_logger
from revert_core.mediawiki import RETRYABLE_API_ERRORS, RETRYABLE_STATUS

log = get_logger(__name__)

ALLOWED_TAGS = {
    "table", "colgroup", "col", "tbody", "tr", "td", "th",
    "div", "span", "ins", "del", "br",
}  # fmt: skip
ALLOWED_ATTRIBUTES = {
    "*": {"class"},
    "td": {"class", "colspan", "data-marker"},
    "col": {"class"},
}


class DiffUnavailableError(Exception):
    """The diff could not be fetched (API error, retries exhausted, not configured)."""


class DiffSource(Protocol):
    async def diff_html(self, from_rev: int, to_rev: int) -> str: ...
    async def close(self) -> None: ...


def sanitize_diff(rows_html: str) -> str:
    """Safe ``<table class="diff">`` from the compare API's ``<tr>`` rows."""
    cleaned = nh3.clean(
        f"<table>{rows_html}</table>",
        tags=ALLOWED_TAGS,
        attributes=ALLOWED_ATTRIBUTES,
        strip_comments=True,
        link_rel=None,
    )
    return cleaned.replace("<table>", '<table class="diff">', 1)


def _retry_after(response: httpx2.Response) -> float | None:
    try:
        return max(0.0, float(response.headers.get("retry-after", "")))
    except ValueError:
        return None


class MediaWikiDiffs:
    def __init__(
        self,
        wm: WikimediaSettings,
        cfg: ApiSettings,
        http: httpx2.AsyncClient | None = None,
    ) -> None:
        self.wm = wm
        self.cfg = cfg
        self._http = http
        self._sem = asyncio.Semaphore(cfg.diff_max_concurrency)
        self._cache: OrderedDict[tuple[int, int], str] = OrderedDict()

    def _client(self) -> httpx2.AsyncClient:
        if self._http is None:
            try:
                ua = self.wm.user_agent
            except ValueError as exc:  # no contact email configured
                raise DiffUnavailableError(str(exc)) from exc
            self._http = httpx2.AsyncClient(
                headers={"User-Agent": ua}, timeout=self.cfg.diff_timeout_seconds
            )
        return self._http

    async def diff_html(self, from_rev: int, to_rev: int) -> str:
        key = (from_rev, to_rev)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        async with self._sem:
            body = await self._fetch(from_rev, to_rev)
        html = sanitize_diff(body)
        if self.cfg.diff_cache_size:
            self._cache[key] = html
            while len(self._cache) > self.cfg.diff_cache_size:
                self._cache.popitem(last=False)
        return html

    async def _fetch(self, from_rev: int, to_rev: int) -> str:
        params = {
            "action": "compare",
            "fromrev": str(from_rev),
            "torev": str(to_rev),
            "prop": "diff",
            "difftype": "table",
            "format": "json",
            "formatversion": "2",
            "maxlag": str(self.wm.maxlag_seconds),
        }
        http = self._client()
        backoff = Backoff(self.wm.backoff_initial_seconds, self.wm.backoff_max_seconds)
        for attempt in range(self.cfg.diff_max_retries + 1):
            retry_after: float | None = None
            try:
                response = await http.get(self.wm.api_url, params=params)
            except httpx2.TransportError as exc:
                reason = f"{type(exc).__name__}"
            else:
                if response.status_code == 200:
                    data = response.json()
                    error = data.get("error")
                    if not error:
                        body = data.get("compare", {}).get("body")
                        if not isinstance(body, str):
                            raise DiffUnavailableError("compare response has no diff body")
                        return body
                    code = str(error.get("code", ""))
                    if code not in RETRYABLE_API_ERRORS:
                        raise DiffUnavailableError(f"API error {code}")
                    reason, retry_after = f"api error {code}", _retry_after(response)
                elif response.status_code in RETRYABLE_STATUS:
                    reason, retry_after = f"HTTP {response.status_code}", _retry_after(response)
                else:
                    raise DiffUnavailableError(f"HTTP {response.status_code}")
            if attempt == self.cfg.diff_max_retries:
                raise DiffUnavailableError(f"giving up after {attempt + 1} attempts: {reason}")
            delay = backoff.next_delay(retry_after)
            log.warning("compare %d..%d: %s; retrying in %.1fs", from_rev, to_rev, reason, delay)
            await asyncio.sleep(delay)
        raise DiffUnavailableError("unreachable")  # pragma: no cover

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
