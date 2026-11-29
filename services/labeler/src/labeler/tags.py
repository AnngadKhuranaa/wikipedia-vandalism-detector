"""Revision tags from the MediaWiki API (``prop=revisions&rvprop=ids|tags``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from revert_core.mediawiki import MediaWikiClient

# Revisions per request: the API's limit for non-bot clients (SPEC §13).
MAX_REVIDS = 50


@dataclass
class TagLookup:
    tags: dict[int, list[str]] = field(default_factory=dict)  # rev_id -> its tags
    # In ``badrevids``: the revision no longer exists (page deleted) or is suppressed.
    missing: set[int] = field(default_factory=set)


def fetch_revision_tags(client: MediaWikiClient, rev_ids: Sequence[int]) -> TagLookup:
    """Tags of up to ``MAX_REVIDS`` revisions, one request (more if the API continues)."""
    if len(rev_ids) > MAX_REVIDS:
        raise ValueError(f"at most {MAX_REVIDS} revisions per request, got {len(rev_ids)}")
    result = TagLookup()
    if not rev_ids:
        return result
    params = {
        "action": "query",
        "prop": "revisions",
        "revids": "|".join(str(r) for r in rev_ids),
        "rvprop": "ids|tags",
    }
    cont: dict[str, str] = {}
    while True:
        data = client.query({**params, **cont})
        query: dict[str, Any] = data.get("query", {})
        for page in query.get("pages", []):
            for rev in page.get("revisions", []):
                result.tags[int(rev["revid"])] = list(rev.get("tags") or [])
        for bad in (query.get("badrevids") or {}).values():
            result.missing.add(int(bad["revid"]))
        if "continue" not in data:
            return result
        cont = data["continue"]
