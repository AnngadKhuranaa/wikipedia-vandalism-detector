"""Shared message models exchanged between services over Redpanda."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

RevertMethod = Literal["rollback", "undo", "manual"]


class Edit(BaseModel):
    """One enwiki article edit, as produced to ``edits.raw`` (key = page_id).

    Mirrors the ``edits`` table (SPEC §7) plus a few cheap extras from the stream
    that Stage 1 features need. Built from ``mediawiki.page_change.v1``; see
    docs/STREAMS.md for the field mapping.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    event_id: str = Field(description="EventStreams meta.id (uuid); not the SSE resume id")

    rev_id: int = Field(gt=0)
    parent_rev_id: int | None = None
    page_id: int = Field(gt=0)
    page_title: str = Field(description="Human form, spaces not underscores")
    ts: AwareDatetime = Field(description="Revision timestamp (UTC)")

    user_name: str | None = Field(default=None, description="None if hidden by admins")
    user_id: int | None = None
    user_is_anon: bool = Field(description="Temporary account or IP editor")
    user_is_bot: bool
    user_edit_count: int | None = None
    user_registration_ts: datetime | None = None

    is_minor: bool
    comment: str = ""
    old_len: int | None = Field(default=None, ge=0)
    new_len: int = Field(ge=0)
    byte_delta: int

    is_revert: bool = False
    revert_method: RevertMethod | None = None
    # Endpoints of the reverted range (oldest, newest), deduplicated. When they
    # differ, revisions in between are NOT included; the labeler resolves those.
    reverted_rev_ids: list[int] | None = None
