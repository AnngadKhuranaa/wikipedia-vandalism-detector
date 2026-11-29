"""Minimal async Server-Sent Events client on top of httpx2.

Implements the parts of the WHATWG SSE spec that EventStreams uses: ``id``,
``data`` (multi-line), ``event``, ``retry`` and ``:`` comments. Resume is done
by sending ``Last-Event-ID``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx2

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class SSEEvent:
    data: str
    id: str | None = None
    event: str = "message"


class StreamHTTPError(Exception):
    """Non-200 response when opening the stream."""

    def __init__(self, status_code: int, retry_after: float | None) -> None:
        super().__init__(f"EventStreams returned HTTP {status_code}")
        self.status_code = status_code
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.status_code in RETRYABLE_STATUS


class SSEParser:
    """Line-oriented SSE parser. Feed lines without their terminator."""

    def __init__(self, last_event_id: str | None = None) -> None:
        self.last_event_id = last_event_id
        self.retry_ms: int | None = None
        self._data: list[str] = []
        self._event = ""

    def feed(self, line: str) -> SSEEvent | None:
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return None
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._data.append(value)
        elif field == "id":
            if "\0" not in value:
                self.last_event_id = value
        elif field == "event":
            self._event = value
        elif field == "retry" and value.isdigit():
            self.retry_ms = int(value)
        return None

    def _dispatch(self) -> SSEEvent | None:
        data, event = self._data, self._event
        self._data, self._event = [], ""
        if not data:
            return None
        return SSEEvent(data="\n".join(data), id=self.last_event_id, event=event or "message")


def _retry_after(response: httpx2.Response) -> float | None:
    value = response.headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None  # HTTP-date form; fall back to our own backoff


async def iter_sse(
    client: httpx2.AsyncClient, url: str, last_event_id: str | None = None
) -> AsyncIterator[SSEEvent]:
    """Yield events until the server closes the stream.

    Raises StreamHTTPError on a non-200 response and httpx2 errors on transport
    problems (including read timeouts configured on ``client``).
    """
    headers = {"Accept": "text/event-stream", "Cache-Control": "no-cache"}
    if last_event_id:
        headers["Last-Event-ID"] = last_event_id
    async with client.stream("GET", url, headers=headers) as response:
        if response.status_code != 200:
            raise StreamHTTPError(response.status_code, _retry_after(response))
        parser = SSEParser(last_event_id)
        async for line in response.aiter_lines():
            event = parser.feed(line.rstrip("\r\n"))
            if event is not None:
                yield event
