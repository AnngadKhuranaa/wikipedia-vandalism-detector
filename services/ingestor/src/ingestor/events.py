"""Filter and normalise ``mediawiki.page_change.v1`` events into :class:`Edit`.

Both functions are pure (no I/O) so they are easy to unit-test against fixtures.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, get_args

from pydantic import ValidationError

from revert_core.models import Edit, RevertMethod

CANARY_DOMAIN = "canary"
REVERT_METHODS: frozenset[str] = frozenset(get_args(RevertMethod))


class NormalisationError(ValueError):
    """A wanted event that could not be turned into an Edit."""


def _get(d: Mapping[str, Any], *path: str) -> Any:
    cur: Any = d
    for key in path:
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(key)
    return cur


def is_wanted(
    event: Mapping[str, Any], *, wiki: str, namespace: int, change_kinds: Collection[str]
) -> bool:
    """True for real (non-canary) edits on ``wiki`` in ``namespace``."""
    return (
        _get(event, "meta", "domain") != CANARY_DOMAIN
        and event.get("wiki_id") == wiki
        and _get(event, "page", "namespace_id") == namespace
        and event.get("page_change_kind") in change_kinds
    )


def normalise(event: Mapping[str, Any]) -> Edit:
    """Map a page_change event to an Edit. Raises NormalisationError if malformed."""
    revision = event.get("revision")
    page = event.get("page")
    if not isinstance(revision, Mapping) or not isinstance(page, Mapping):
        raise NormalisationError("event has no revision/page object")

    # revision.editor is the author; it is omitted when the username is suppressed.
    editor = revision.get("editor") or event.get("performer") or {}
    if not revision.get("is_editor_visible", True):
        editor = {}
    groups = editor.get("groups") or []
    user_id = editor.get("user_id")
    user_name = editor.get("user_text")

    new_len = revision.get("rev_size")
    old_len = _get(event, "prior_state", "revision", "rev_size")
    # No prior revision (should not happen for kind "edit") -> treat as growth from 0.
    base = old_len if isinstance(old_len, int) else 0
    byte_delta = new_len - base if isinstance(new_len, int) else 0

    revert = revision.get("revert")
    is_revert = isinstance(revert, Mapping)
    method: str | None = None
    reverted: list[int] | None = None
    if isinstance(revert, Mapping):
        # An unknown future method must not drop the edit; keep is_revert.
        method = revert.get("method") if revert.get("method") in REVERT_METHODS else None
        ids = {revert.get("rev_reverted_oldest_id"), revert.get("rev_reverted_newest_id")}
        reverted = sorted(i for i in ids if isinstance(i, int)) or None

    title = page.get("page_title")
    comment = revision.get("comment") if revision.get("is_comment_visible", True) else None

    try:
        return Edit.model_validate(
            {
                "event_id": _get(event, "meta", "id"),
                "rev_id": revision.get("rev_id"),
                "parent_rev_id": revision.get("rev_parent_id") or None,
                "page_id": page.get("page_id"),
                "page_title": title.replace("_", " ") if isinstance(title, str) else title,
                "ts": revision.get("rev_dt"),
                "user_name": user_name,
                "user_id": user_id,
                "user_is_anon": bool(editor) and (bool(editor.get("is_temp")) or user_id is None),
                "user_is_bot": bool(editor.get("is_bot")) or "bot" in groups,
                "user_edit_count": editor.get("edit_count"),
                "user_registration_ts": editor.get("registration_dt"),
                "is_minor": bool(revision.get("is_minor_edit")),
                "comment": comment or "",
                "old_len": old_len,
                "new_len": new_len,
                "byte_delta": byte_delta,
                "is_revert": is_revert,
                "revert_method": method,
                "reverted_rev_ids": reverted,
            }
        )
    except ValidationError as exc:
        raise NormalisationError(str(exc)) from exc
