"""Scoring store: features + rule score written idempotently; stored flags returned."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine, func, select, text

from revert_core.config import RuleScoreSettings, Settings
from revert_core.features import FEATURE_NAMES
from revert_core.models import Edit
from revert_core.tables import ScoreRow
from worker.scoring import RuleScoreStore
from worker.store import EditStore

MakeEdit = Callable[..., Edit]
T0 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def vandalism(make_edit: MakeEdit, rev_id: int = 501, **over: object) -> Edit:
    return make_edit(
        rev_id=rev_id,
        user_name="~2026-1-1",
        user_is_anon=True,
        comment="",
        old_len=5000,
        new_len=100,
        byte_delta=-4900,
        **over,
    )


def score_count(engine: Engine) -> int:
    with engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(ScoreRow)).scalar_one())


def stored(db: Engine, edits: list[Edit]) -> list[Edit]:
    EditStore(db).upsert_edits(edits)
    return edits


def test_scores_written_with_features_and_explanation(db: Engine, make_edit: MakeEdit) -> None:
    edits = stored(db, [make_edit(rev_id=500), vandalism(make_edit)])
    result = RuleScoreStore(db, Settings()).score_edits(edits)

    assert (result.scored, result.inserted) == (2, 2)
    assert [f.rev_id for f in result.flagged] == [501]
    with db.connect() as conn:
        rows = {r.rev_id: r for r in conn.execute(text("SELECT * FROM scores")).mappings()}
    ok, bad = rows[500], rows[501]
    assert ok["model_version"] == "rules-v0" and not ok["flagged"]
    assert bad["flagged"] and bad["final_score"] == bad["stage1_score"] == pytest.approx(0.95)
    assert bad["stage2_score"] is None
    assert bad["ts"] == edits[1].ts
    assert set(bad["features"]) == set(FEATURE_NAMES)  # jsonb does not keep key order
    assert bad["features"]["relative_change"] == -0.98
    assert {c["feature"] for c in bad["top_features"]} >= {"user_is_anon", "relative_change"}


def test_flag_message_carries_edit_and_score(db: Engine, make_edit: MakeEdit) -> None:
    edit = vandalism(make_edit)
    [flag] = RuleScoreStore(db, Settings()).score_edits(stored(db, [edit])).flagged
    assert (flag.rev_id, flag.page_id, flag.page_title) == (
        edit.rev_id,
        edit.page_id,
        edit.page_title,
    )
    assert flag.user_is_anon and flag.final_score == pytest.approx(0.95)
    assert flag.top_features[0].reason


def test_rescoring_is_idempotent_and_republishes_stored_flags(
    db: Engine, make_edit: MakeEdit
) -> None:
    edits = stored(db, [vandalism(make_edit)])
    first = RuleScoreStore(db, Settings()).score_edits(edits)
    # A replay after a config change would compute a different verdict ...
    lenient = Settings(rules=RuleScoreSettings(flag_threshold=1.0, anon_weight=0.0))
    again = RuleScoreStore(db, lenient).score_edits(edits)

    assert (again.scored, again.inserted) == (1, 0)
    assert score_count(db) == 1
    # ... but the stored score wins, and that is what is published again.
    assert again.flagged == first.flagged


def test_rolling_features_see_earlier_edits_of_the_same_batch(
    db: Engine, make_edit: MakeEdit
) -> None:
    burst = [
        make_edit(rev_id=600 + i, ts=T0 + timedelta(seconds=i), user_name="Fast") for i in range(3)
    ]
    RuleScoreStore(db, Settings()).score_edits(stored(db, burst))
    with db.connect() as conn:
        counts = (
            conn.execute(
                text("SELECT (features->>'user_edits_recent')::int FROM scores ORDER BY rev_id")
            )
            .scalars()
            .all()
        )
    assert counts == [0, 1, 2]


def test_previously_reverted_user_is_flagged(db: Engine, make_edit: MakeEdit) -> None:
    earlier = make_edit(
        rev_id=700, ts=T0 - timedelta(minutes=30), user_name="~2026-9-9", user_is_anon=True
    )
    revert = make_edit(
        rev_id=701,
        ts=T0 - timedelta(minutes=20),
        user_name="Patroller",
        is_revert=True,
        reverted_rev_ids=[700],
    )
    now = make_edit(rev_id=702, ts=T0, page_id=999, user_name="~2026-9-9", user_is_anon=True)
    result = RuleScoreStore(db, Settings()).score_edits(stored(db, [earlier, revert, now]))
    assert [f.rev_id for f in result.flagged] == [702]


def test_empty_batch(db: Engine) -> None:
    assert RuleScoreStore(db, Settings()).score_edits([]).scored == 0
