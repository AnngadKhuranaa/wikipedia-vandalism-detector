"""Labeler fixtures: a fake MediaWiki API and helpers to seed edits / scores."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx2
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.dialects.postgresql import insert

from revert_core.config import Settings, WikimediaSettings
from revert_core.mediawiki import MediaWikiClient
from revert_core.tables import EditRow, ScoreRow

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


@dataclass
class FakeApi:
    """``prop=revisions`` responses from scripted tags; unknown ids are ``badrevids``."""

    tags: dict[int, list[str]] = field(default_factory=dict)
    # Returned in neither ``pages`` nor ``badrevids`` (should not happen; tests the guard).
    dropped: set[int] = field(default_factory=set)
    calls: list[list[int]] = field(default_factory=list)

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        params = request.url.params
        assert params["action"] == "query" and params["prop"] == "revisions"
        assert params["rvprop"] == "ids|tags" and params["maxlag"] == "5"
        ids = [int(x) for x in params["revids"].split("|")]
        self.calls.append(ids)
        found = [i for i in ids if i in self.tags and i not in self.dropped]
        bad = [i for i in ids if i not in self.tags and i not in self.dropped]
        query: dict[str, Any] = {
            "pages": [
                {"pageid": 1, "ns": 0, "title": "P", "revisions": [{"revid": i, "tags": t}]}
                for i in found
                for t in [self.tags[i]]
            ]
        }
        if bad:
            query["badrevids"] = {str(i): {"revid": i, "missing": True} for i in bad}
        return httpx2.Response(200, json={"batchcomplete": True, "query": query})

    def client(self) -> MediaWikiClient:
        http = httpx2.Client(transport=httpx2.MockTransport(self.handler))
        return MediaWikiClient(http, settings().wikimedia, 0.0, sleep=lambda _: None)


@pytest.fixture
def api() -> FakeApi:
    return FakeApi()


def settings(**labeler: Any) -> Settings:
    s = Settings(_env_file=None, wikimedia=WikimediaSettings(contact_email="dev@revert.test"))
    return s.model_copy(update={"labeler": s.labeler.model_copy(update=labeler)})


@pytest.fixture
def db(db_engine: Engine) -> Engine:
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE edits, scores, labels, training_examples, label_skips"))
    return db_engine


def edit_row(rev_id: int, ts: datetime, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "rev_id": rev_id,
        "ts": ts,
        "page_id": 1,
        "page_title": "Some page",
        "user_name": "Alice",
        "user_is_anon": False,
        "user_is_bot": False,
        "is_minor": False,
        "comment": "fix",
        "old_len": 100,
        "new_len": 120,
        "byte_delta": 20,
        "is_revert": False,
        "reverted_rev_ids": None,
        "parent_rev_id": rev_id - 1,
        "revert_method": None,
    }
    row.update(over)
    return row


SeedFn = Callable[..., None]


@pytest.fixture
def seed(db: Engine) -> SeedFn:
    """seed(edits, scored=True): insert edits and (optionally) a score with features each."""

    def run(edits: list[dict[str, Any]], scored: bool = True) -> None:
        with db.begin() as conn:
            conn.execute(insert(EditRow).values(edits))
            if scored:
                conn.execute(
                    insert(ScoreRow).values(
                        [
                            {
                                "rev_id": e["rev_id"],
                                "model_version": "rules-v0",
                                "ts": e["ts"],
                                "stage1_score": 0.1,
                                "final_score": 0.1,
                                "flagged": False,
                                "top_features": [],
                                "features": {"byte_delta": e["byte_delta"], "user_is_anon": False},
                            }
                            for e in edits
                        ]
                    )
                )

    return run


def minutes(m: float) -> datetime:
    return T0 + timedelta(minutes=m)
