"""Revision tag lookups against a mocked API."""

from __future__ import annotations

from typing import Any

import httpx2
import pytest

from labeler.tags import MAX_REVIDS, fetch_revision_tags
from revert_core.config import WikimediaSettings
from revert_core.mediawiki import MediaWikiClient

from .conftest import FakeApi


def test_tags_and_missing_revisions(api: FakeApi) -> None:
    api.tags = {10: ["mw-reverted", "visualeditor"], 11: []}
    lookup = fetch_revision_tags(api.client(), [10, 11, 12])
    assert lookup.tags == {10: ["mw-reverted", "visualeditor"], 11: []}
    assert lookup.missing == {12}
    assert api.calls == [[10, 11, 12]]


def test_empty_and_oversized_batches(api: FakeApi) -> None:
    assert fetch_revision_tags(api.client(), []).tags == {}
    assert api.calls == []
    with pytest.raises(ValueError, match="at most 50"):
        fetch_revision_tags(api.client(), list(range(MAX_REVIDS + 1)))


def test_follows_continuation() -> None:
    def page(rev: int, cont: dict[str, str] | None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "query": {"pages": [{"pageid": 1, "revisions": [{"revid": rev, "tags": ["t"]}]}]}
        }
        if cont:
            body["continue"] = cont
        return body

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.params.get("rvcontinue") == "x":
            return httpx2.Response(200, json=page(2, None))
        return httpx2.Response(200, json=page(1, {"rvcontinue": "x", "continue": "||"}))

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = MediaWikiClient(http, WikimediaSettings(contact_email="dev@revert.test"), 0.0)
    assert fetch_revision_tags(client, [1, 2]).tags == {1: ["t"], 2: ["t"]}
    assert client.requests == 2
