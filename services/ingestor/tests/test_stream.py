"""SSE parsing, backoff, cursor persistence and the resume contract of Ingestor."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from aiokafka.errors import KafkaConnectionError, KafkaError

from ingestor.app import Ingestor
from ingestor.cursor import CursorStore
from ingestor.sse import SSEEvent, SSEParser, StreamHTTPError, iter_sse
from revert_core.backoff import Backoff
from revert_core.config import Settings
from revert_core.models import Edit

# ---- SSE parser -------------------------------------------------------------


def _parse(lines: list[str]) -> list[SSEEvent]:
    parser = SSEParser()
    return [e for line in lines if (e := parser.feed(line)) is not None]


def test_sse_parses_id_data_and_comments() -> None:
    events = _parse(
        [":ok", "", "event: message", 'id: [{"p":0}]', 'data: {"a":1}', "", "data: x", ""]
    )
    assert events == [
        SSEEvent(data='{"a":1}', id='[{"p":0}]'),
        SSEEvent(data="x", id='[{"p":0}]'),  # id persists until replaced (SSE spec)
    ]


def test_sse_multiline_data_and_no_space() -> None:
    assert _parse(["data:line1", "data: line2", ""]) == [SSEEvent(data="line1\nline2")]


def test_sse_retry_field() -> None:
    parser = SSEParser()
    parser.feed("retry: 2500")
    assert parser.retry_ms == 2500


@pytest.mark.anyio
async def test_iter_sse_sends_last_event_id_and_user_agent() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.update(request.headers)
        return httpx2.Response(200, text='id: abc\ndata: {"x": 1}\n\n')

    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(handler), headers={"User-Agent": "Revert/0.1 (t; e@x.org)"}
    ) as client:
        events = [e async for e in iter_sse(client, "https://stream.test/s", "prev-id")]
    assert events == [SSEEvent(data='{"x": 1}', id="abc")]
    assert seen["last-event-id"] == "prev-id"
    assert seen["user-agent"] == "Revert/0.1 (t; e@x.org)"


@pytest.mark.anyio
async def test_iter_sse_raises_with_retry_after() -> None:
    transport = httpx2.MockTransport(lambda _: httpx2.Response(429, headers={"Retry-After": "7"}))
    async with httpx2.AsyncClient(transport=transport) as client:
        with pytest.raises(StreamHTTPError) as info:
            _ = [e async for e in iter_sse(client, "https://stream.test/s")]
    assert info.value.retryable and info.value.retry_after == 7.0


# ---- backoff ----------------------------------------------------------------


def test_backoff_grows_caps_and_resets() -> None:
    b = Backoff(1.0, 8.0, rng=random.Random(0))  # noqa: S311
    delays = [b.next_delay() for _ in range(6)]
    caps = [1, 2, 4, 8, 8, 8]
    assert all(c / 2 <= d <= c for d, c in zip(delays, caps, strict=True))
    b.reset()
    assert b.next_delay() <= 1.0
    assert b.next_delay(retry_after=30) == 30


# ---- cursor -----------------------------------------------------------------


def test_cursor_roundtrip_and_bad_file(tmp_path: Path) -> None:
    store = CursorStore(tmp_path / "state" / "cursor.json")
    assert store.load() is None
    store.save('[{"topic":"t","partition":0,"timestamp":1}]')
    assert store.load() == '[{"topic":"t","partition":0,"timestamp":1}]'
    store.path.write_text("{not json")
    assert store.load() is None


# ---- Ingestor resume contract -----------------------------------------------


class FakeSink:
    def __init__(self, fail_on: int | None = None) -> None:
        self.sent: list[Edit] = []
        self.fail_on = fail_on

    async def start(self) -> None: ...
    async def stop(self) -> None: ...

    async def send(self, edit: Edit) -> None:
        if self.fail_on is not None and edit.rev_id == self.fail_on:
            raise KafkaConnectionError("broker down")
        self.sent.append(edit)


def _sse(event_id: str, payload: dict[str, Any]) -> SSEEvent:
    return SSEEvent(data=json.dumps(payload), id=event_id)


MakeEvent = Callable[..., dict[str, Any]]


def _ingestor(tmp_path: Path, sink: FakeSink) -> Ingestor:
    settings = Settings(_env_file=None)
    return Ingestor(settings, sink, CursorStore(tmp_path / "c.json"), httpx2.AsyncClient())


@pytest.mark.anyio
async def test_cursor_advances_past_produced_and_filtered(
    tmp_path: Path, make_event: MakeEvent
) -> None:
    sink = FakeSink()
    ing = _ingestor(tmp_path, sink)
    other = {**make_event(1), "wiki_id": "dewiki"}
    await ing.handle(_sse("id-1", other))
    await ing.handle(_sse("id-2", make_event(2)))
    await ing.handle(SSEEvent(data="not json", id="id-3"))
    assert [e.rev_id for e in sink.sent] == [2]
    assert ing.last_event_id == "id-3"
    ing.flush_cursor(force=True)
    assert CursorStore(tmp_path / "c.json").load() == "id-3"


@pytest.mark.anyio
async def test_cursor_not_advanced_when_broker_fails(tmp_path: Path, make_event: MakeEvent) -> None:
    sink = FakeSink(fail_on=2)
    ing = _ingestor(tmp_path, sink)
    await ing.handle(_sse("id-1", make_event(1)))
    with pytest.raises(KafkaError):
        await ing.handle(_sse("id-2", make_event(2)))
    # Reconnect will send Last-Event-ID=id-1, so rev 2 is re-read, not lost.
    assert ing.last_event_id == "id-1"


def test_resumes_from_persisted_cursor(tmp_path: Path) -> None:
    CursorStore(tmp_path / "c.json").save("saved-id")
    assert _ingestor(tmp_path, FakeSink()).last_event_id == "saved-id"
