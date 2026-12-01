"""Batched revision text fetching + local diffs for Stage 2 (SPEC §8, §13).

The compare API returns one diff per request. Instead, revision *contents* are
fetched ``batch_size`` (50, the API maximum) revision ids per request
(``prop=revisions&revids=...&rvprop=ids|content``) and diffed locally
(``revert_core.textdiff``). An edit needs its own revision and its parent, so a
cold request covers 25 edits; usually fewer revisions are needed because:

- **Content cache** (LRU, bounded in characters): the next edit to a page has
  the previous revision as its parent, so pages under attack (several
  suspicious edits in a row) mostly hit it.
- **Diff cache** (LRU by rev_id): a replayed batch or a re-score does not
  fetch again. Unavailable revisions (deleted, text hidden) are cached too.

Requests go through ``MediaWikiClient`` (User-Agent, maxlag, pacing, backoff on
429/5xx). The result-size continuation (``continue``) is followed.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from revert_core.textdiff import TextDiff, diff_texts


class QueryClient(Protocol):
    """``MediaWikiClient`` (or a test fake)."""

    def query(self, params: Mapping[str, str]) -> dict[str, Any]: ...
    def close(self) -> None: ...


@dataclass
class FetchStats:
    """Cumulative counters (the worker exports them as metrics)."""

    requests: int = 0  # API requests (including continuations)
    revisions: int = 0  # revision texts received
    content_chars: int = 0  # characters of revision text received
    content_cache_hits: int = 0  # revisions served from the content cache
    diff_cache_hits: int = 0  # edits whose diff was cached
    unavailable: int = 0  # edits with no diff (revision deleted / hidden / missing)


class DiffSource(Protocol):
    """Diffs for ``(rev_id, parent_rev_id)`` pairs: ``RevisionFetcher`` or a test fake."""

    @property
    def stats(self) -> FetchStats: ...
    def diffs(self, edits: Sequence[tuple[int, int | None]]) -> Mapping[int, TextDiff | None]: ...


class RevisionFetcher:
    def __init__(
        self,
        client: QueryClient,
        batch_size: int = 50,
        content_cache_chars: int = 16_000_000,
        diff_cache_size: int = 5_000,
        word_diff_max_chars: int = 20_000,
        line_diff_max_cells: int = 4_000_000,
    ) -> None:
        self.client = client
        self.batch_size = batch_size
        self.content_cache_chars = content_cache_chars
        self.diff_cache_size = diff_cache_size
        self.word_diff_max_chars = word_diff_max_chars
        self.line_diff_max_cells = line_diff_max_cells
        self.stats = FetchStats()
        self._content: OrderedDict[int, str] = OrderedDict()
        self._content_size = 0
        self._diffs: OrderedDict[int, TextDiff | None] = OrderedDict()

    # ---- public -------------------------------------------------------------------

    def diffs(self, edits: Sequence[tuple[int, int | None]]) -> dict[int, TextDiff | None]:
        """``{rev_id: diff}`` for ``(rev_id, parent_rev_id)`` pairs; None = unavailable.

        A parent of None (or 0) is a page creation: everything is added.
        Raises ``revert_core.mediawiki.ApiError`` if the API keeps failing.
        """
        out: dict[int, TextDiff | None] = {}
        todo: list[tuple[int, int | None]] = []
        for rev_id, parent in edits:
            if rev_id in self._diffs:
                self._diffs.move_to_end(rev_id)
                out[rev_id] = self._diffs[rev_id]
                self.stats.diff_cache_hits += 1
            elif rev_id not in out:
                todo.append((rev_id, parent or None))
                out[rev_id] = None
        if not todo:
            return out
        needed = [rev_id for pair in todo for rev_id in pair if rev_id is not None]
        texts = self.contents(needed)
        for rev_id, parent in todo:
            new = texts.get(rev_id)
            old = "" if parent is None else texts.get(parent)
            diff = (
                None
                if new is None or old is None
                else diff_texts(old, new, self.word_diff_max_chars, self.line_diff_max_cells)
            )
            if diff is None:
                self.stats.unavailable += 1
            out[rev_id] = diff
            self._remember_diff(rev_id, diff)
        return out

    def contents(self, rev_ids: Iterable[int]) -> dict[int, str | None]:
        """Revision texts, ``batch_size`` ids per request; None = not available."""
        out: dict[int, str | None] = {}
        missing: list[int] = []
        for rev_id in dict.fromkeys(rev_ids):  # dedupe, keep order
            if rev_id in self._content:
                self._content.move_to_end(rev_id)
                out[rev_id] = self._content[rev_id]
                self.stats.content_cache_hits += 1
            else:
                missing.append(rev_id)
        for i in range(0, len(missing), self.batch_size):
            chunk = missing[i : i + self.batch_size]
            fetched = self._fetch(chunk)
            for rev_id in chunk:
                text = fetched.get(rev_id)
                out[rev_id] = text
                if text is not None:
                    self._remember_content(rev_id, text)
        return out

    def close(self) -> None:
        self.client.close()

    # ---- internals ------------------------------------------------------------------

    def _fetch(self, rev_ids: Sequence[int]) -> dict[int, str]:
        params: dict[str, str] = {
            "action": "query",
            "prop": "revisions",
            "revids": "|".join(str(r) for r in rev_ids),
            "rvprop": "ids|content",
            "rvslots": "main",
        }
        out: dict[int, str] = {}
        while True:
            data = self.client.query(params)
            self.stats.requests += 1
            for page in data.get("query", {}).get("pages", []):
                for rev in page.get("revisions", []):
                    main = rev.get("slots", {}).get("main", {})
                    content = main.get("content")
                    if isinstance(content, str) and not main.get("texthidden"):
                        out[int(rev["revid"])] = content
                        self.stats.revisions += 1
                        self.stats.content_chars += len(content)
            cont = data.get("continue")
            if not cont:
                return out
            params = {**params, **{k: str(v) for k, v in cont.items()}}

    def _remember_content(self, rev_id: int, text: str) -> None:
        if len(text) > self.content_cache_chars:
            return
        self._content[rev_id] = text
        self._content_size += len(text)
        while self._content_size > self.content_cache_chars:
            _, old = self._content.popitem(last=False)
            self._content_size -= len(old)

    def _remember_diff(self, rev_id: int, diff: TextDiff | None) -> None:
        if not self.diff_cache_size:
            return
        self._diffs[rev_id] = diff
        while len(self._diffs) > self.diff_cache_size:
            self._diffs.popitem(last=False)
