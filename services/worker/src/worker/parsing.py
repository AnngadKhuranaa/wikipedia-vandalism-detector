"""edits.raw record value -> ``Edit`` -> ``edits`` row."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from revert_core.models import Edit


class ParseError(ValueError):
    """The record is not a valid ``Edit``; it is skipped (never retried)."""


def parse_edit(value: bytes | None) -> Edit:
    """Validate one record value (JSON produced by the ingestor)."""
    if not value:
        raise ParseError("empty record value")
    try:
        return Edit.model_validate_json(value)
    except ValidationError as exc:
        # Compact reason: first error location + type, enough to find the bug.
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first["loc"]) or "<root>"
        raise ParseError(f"{exc.error_count()} error(s), first: {loc}: {first['type']}") from exc


def edit_to_row(edit: Edit) -> dict[str, Any]:
    """Columns of the ``edits`` table (``ingested_at`` is set by the database)."""
    return {
        "rev_id": edit.rev_id,
        "ts": edit.ts,
        "page_id": edit.page_id,
        "page_title": edit.page_title,
        "user_name": edit.user_name,
        "user_is_anon": edit.user_is_anon,
        "user_is_bot": edit.user_is_bot,
        "is_minor": edit.is_minor,
        "comment": edit.comment,
        "old_len": edit.old_len,
        "new_len": edit.new_len,
        "byte_delta": edit.byte_delta,
        "is_revert": edit.is_revert,
        "reverted_rev_ids": edit.reverted_rev_ids,
        "parent_rev_id": edit.parent_rev_id,
        "user_id": edit.user_id,
        "user_edit_count": edit.user_edit_count,
        "user_registration_ts": edit.user_registration_ts,
        "revert_method": edit.revert_method,
    }
