"""Batched revision fetching: 50 ids per request, caches, missing revisions, continuation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from revert_core.mediawiki import ApiError
from revert_core.revisions import RevisionFetcher


class FakeApi:
    """prop=revisions over a dict of texts; ``hidden`` ids come back texthidden."""

    def __init__(
        self, texts: Mapping[int, str], hidden: frozenset[int] = frozenset(), page: int = 0
    ) -> None:
        self.texts = dict(texts)
        self.hidden = hidden
        self.page = page  # >0: return at most this many revisions per response
        self.calls: list[list[int]] = []
        self.fail = False

    def query(self, params: Mapping[str, str]) -> dict[str, Any]:
        if self.fail:
            raise ApiError("down")
        ids = [int(v) for v in params["revids"].split("|")]
        self.calls.append(ids)
        start = int(params.get("rvcontinue", 0))
        chunk = ids[start : start + self.page] if self.page else ids
        revs, bad = [], {}
        for r in chunk:
            if r in self.hidden:
                revs.append({"revid": r, "slots": {"main": {"texthidden": True}}})
            elif r in self.texts:
                revs.append({"revid": r, "slots": {"main": {"content": self.texts[r]}}})
            else:
                bad[str(r)] = {"revid": r, "missing": True}
        out: dict[str, Any] = {"query": {"pages": [{"pageid": 1, "revisions": revs}]}}
        if bad:
            out["query"]["badrevids"] = bad
        if self.page and start + self.page < len(ids):
            out["continue"] = {"rvcontinue": str(start + self.page), "continue": "||"}
        return out

    def close(self) -> None:
        pass


def test_batches_fifty_revisions_per_request_and_dedupes() -> None:
    texts = {i: f"text {i}" for i in range(1, 202)}
    api = FakeApi(texts)
    fetcher = RevisionFetcher(api, batch_size=50)
    # 100 edits on one page: edit i's parent is i - 1 -> 101 distinct revisions.
    diffs = fetcher.diffs([(i, i - 1) for i in range(2, 102)])
    assert [len(c) for c in api.calls] == [50, 50, 1]
    assert diffs[2] is not None and diffs[2].added == "2" and diffs[2].removed == "1"
    assert fetcher.stats.requests == 3 and fetcher.stats.revisions == 101


def test_content_cache_serves_the_next_edits_parent() -> None:
    api = FakeApi({1: "a", 2: "a b", 3: "a b c"})
    fetcher = RevisionFetcher(api)
    fetcher.diffs([(2, 1)])
    fetcher.diffs([(3, 2)])  # parent 2 was fetched as a revision before
    assert api.calls == [[2, 1], [3]]
    assert fetcher.stats.content_cache_hits == 1


def test_diff_cache_avoids_refetching_a_replayed_edit() -> None:
    api = FakeApi({1: "a", 2: "a b"})
    fetcher = RevisionFetcher(api, content_cache_chars=0)
    first = fetcher.diffs([(2, 1)])
    again = fetcher.diffs([(2, 1)])
    assert first == again and len(api.calls) == 1
    assert fetcher.stats.diff_cache_hits == 1


def test_content_cache_is_bounded_in_characters() -> None:
    api = FakeApi({1: "x" * 6, 2: "y" * 6, 3: "z" * 6})
    fetcher = RevisionFetcher(api, content_cache_chars=10, diff_cache_size=0)
    fetcher.contents([1])
    fetcher.contents([2])  # evicts 1
    fetcher.contents([1])
    assert api.calls == [[1], [2], [1]]


def test_missing_or_hidden_revisions_give_no_diff() -> None:
    api = FakeApi({1: "a", 3: "c", 4: "d"}, hidden=frozenset({4}))
    fetcher = RevisionFetcher(api)
    diffs = fetcher.diffs([(2, 1), (4, 3), (5, None)])
    assert diffs[2] is None  # revision deleted
    assert diffs[4] is None  # text hidden
    assert diffs[5] is None  # page creation, but the revision itself is missing
    assert fetcher.stats.unavailable == 3


def test_page_creation_diffs_against_empty_text() -> None:
    fetcher = RevisionFetcher(FakeApi({7: "Brand new"}))
    d = fetcher.diffs([(7, None), (7, 0)])[7]
    assert d is not None and d.added == "Brand new" and d.old_chars == 0


def test_result_size_continuation_is_followed() -> None:
    api = FakeApi({i: str(i) for i in range(1, 6)}, page=2)
    fetcher = RevisionFetcher(api)
    got = fetcher.contents(range(1, 6))
    assert got == {i: str(i) for i in range(1, 6)}
    assert fetcher.stats.requests == 3


def test_api_failure_propagates() -> None:
    api = FakeApi({1: "a"})
    api.fail = True
    with pytest.raises(ApiError):
        RevisionFetcher(api).diffs([(2, 1)])
