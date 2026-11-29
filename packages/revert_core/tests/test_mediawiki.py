"""MediaWiki client: retries, backoff and pacing (mocked HTTP)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from revert_core.config import WikimediaSettings
from revert_core.mediawiki import ApiError, MediaWikiClient, make_http_client


def wm_settings(**over: Any) -> WikimediaSettings:
    return WikimediaSettings(contact_email="dev@revert.test", **over)


def make_client(
    handler: Callable[[httpx2.Request], httpx2.Response], **wm: Any
) -> tuple[MediaWikiClient, list[float]]:
    slept: list[float] = []
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return MediaWikiClient(http, wm_settings(**wm), 0.0, sleep=slept.append), slept


def test_client_retries_5xx_and_maxlag_honouring_retry_after() -> None:
    responses = iter(
        [
            httpx2.Response(503),
            httpx2.Response(200, json={"error": {"code": "maxlag"}}, headers={"Retry-After": "7"}),
            httpx2.Response(200, json={"query": {"recentchanges": []}}),
        ]
    )
    sent: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return next(responses)

    client, slept = make_client(handler)
    assert client.query({"action": "query"}) == {"query": {"recentchanges": []}}
    assert client.requests == 3 and client.retries == 2
    assert slept[-1] >= 7
    params = sent[0].url.params
    assert params["maxlag"] == "5" and params["format"] == "json"


def test_client_raises_on_non_retryable_error_and_after_max_retries() -> None:
    client, _ = make_client(lambda r: httpx2.Response(200, json={"error": {"code": "badvalue"}}))
    with pytest.raises(ApiError, match="badvalue"):
        client.query({})
    client, slept = make_client(lambda r: httpx2.Response(429), max_retries=2)
    with pytest.raises(ApiError, match="giving up"):
        client.query({})
    assert len(slept) == 2


def test_client_paces_requests() -> None:
    now = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    http = httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json={})))
    client = MediaWikiClient(http, wm_settings(), 1.0, sleep=sleep, clock=lambda: now[0])
    client.query({})
    now[0] += 0.25
    client.query({})
    assert slept == [0.75]


def test_http_client_sends_user_agent() -> None:
    with make_http_client(wm_settings()) as http:
        assert http.headers["User-Agent"].startswith("Revert/0.1 (")
        assert http.headers["User-Agent"].endswith("; dev@revert.test)")
