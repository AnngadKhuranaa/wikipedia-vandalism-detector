"""Fixtures shaped like real mediawiki.page_change.v1 events (2026-11-29), with
anonymised users. See docs/STREAMS.md."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import pytest


def _editor(**over: Any) -> dict[str, Any]:
    editor: dict[str, Any] = {
        "user_text": "ExampleEditor",
        "groups": ["extendedconfirmed", "*", "user", "autoconfirmed"],
        "is_temp": False,
        "wiki_id": "enwiki",
        "first_edit_dt": "2025-11-08T21:24:14Z",
        "user_id": 50634332,
        "edit_count": 16628,
        "registration_dt": "2025-11-08T21:21:56Z",
        "user_central_id": 80368990,
        "is_bot": False,
        "is_system": False,
        "edit_global_count": 16707,
    }
    editor.update(over)
    return editor


BASE_EVENT: dict[str, Any] = {
    "$schema": "/mediawiki/page/change/1.2.0",
    "meta": {
        "uri": "https://en.wikipedia.org/wiki/Paramount_leader",
        "id": "6ee7135c-1f80-43fe-8bcb-9e54aae8948a",
        "domain": "en.wikipedia.org",
        "stream": "mediawiki.page_change.v1",
        "dt": "2026-11-29T11:34:01.221Z",
        "key": {"wiki_id": "enwiki", "page_id": 262766},
    },
    "changelog_kind": "update",
    "page_change_kind": "edit",
    "dt": "2026-11-29T11:33:59Z",
    "wiki_id": "enwiki",
    "page": {
        "page_id": 262766,
        "page_title": "Paramount_leader",
        "namespace_id": 0,
        "is_redirect": False,
        "namespace_is_content": True,
    },
    "performer": _editor(),
    "revision": {
        "rev_id": 1388679453,
        "rev_dt": "2026-11-29T11:33:59Z",
        "is_minor_edit": True,
        "rev_sha1": "iiq7mdfh0qs486cuiumtnptbsyw1mcy",
        "rev_size": 41750,
        "rev_parent_id": 1388679116,
        "comment": "/* List of paramount leaders */",
        "is_content_visible": True,
        "is_editor_visible": True,
        "is_comment_visible": True,
        "editor": _editor(),
    },
    "prior_state": {
        "revision": {
            "rev_id": 1388679116,
            "rev_dt": "2026-11-29T11:29:34Z",
            "rev_size": 41485,
            "rev_parent_id": 1388679076,
            "editor": _editor(),
        }
    },
}

REVERT_BLOCK: dict[str, Any] = {
    "method": "undo",
    "is_exact": True,
    "rev_original_id": 1383059438,
    "rev_original_dt": "2026-10-31T19:41:53Z",
    "rev_reverted_oldest_id": 1388677861,
    "rev_reverted_newest_id": 1388677861,
}

TEMP_EDITOR = _editor(
    user_text="~2026-62670-50",
    groups=["*", "temp"],
    is_temp=True,
    user_id=57027548,
    edit_count=0,
    registration_dt="2026-11-29T11:36:46Z",
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def make_event() -> Callable[..., dict[str, Any]]:
    """Factory: a fresh deep copy of a plain enwiki ns0 edit, safe to mutate."""

    def make(rev_id: int | None = None) -> dict[str, Any]:
        e = copy.deepcopy(BASE_EVENT)
        if rev_id is not None:
            e["revision"]["rev_id"] = rev_id
        return e

    return make


@pytest.fixture
def event(make_event: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    return make_event()


@pytest.fixture
def revert_block() -> dict[str, Any]:
    return copy.deepcopy(REVERT_BLOCK)


@pytest.fixture
def temp_editor() -> dict[str, Any]:
    return copy.deepcopy(TEMP_EDITOR)
