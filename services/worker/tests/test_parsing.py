from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from revert_core.models import Edit
from revert_core.tables import EditRow
from worker.parsing import ParseError, edit_to_row, parse_edit


def test_parse_roundtrips_ingestor_output(make_edit: Callable[..., Edit]) -> None:
    edit = make_edit(is_revert=True, revert_method="undo", reverted_rev_ids=[1, 2])
    # Exactly what ingestor.producer.message_value() puts on the topic.
    assert parse_edit(edit.model_dump_json().encode()) == edit


def test_parse_accepts_nullable_fields(make_edit: Callable[..., Edit]) -> None:
    edit = make_edit(user_name=None, user_id=None, old_len=None, parent_rev_id=None)
    parsed = parse_edit(edit.model_dump_json().encode())
    assert parsed.user_name is None
    assert parsed.old_len is None


@pytest.mark.parametrize("value", [None, b""])
def test_parse_rejects_empty(value: bytes | None) -> None:
    with pytest.raises(ParseError, match="empty"):
        parse_edit(value)


def test_parse_rejects_invalid_json() -> None:
    with pytest.raises(ParseError):
        parse_edit(b"{not json")


def _payload(make_edit: Callable[..., Edit]) -> dict[str, object]:
    data: dict[str, object] = json.loads(make_edit().model_dump_json())
    return data


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rev_id", 0),  # must be > 0
        ("rev_id", "abc"),
        ("ts", "2026-11-29T11:33:59"),  # naive timestamp: timezone required
        ("schema_version", 2),  # unknown future schema
        ("revert_method", "nuke"),
    ],
)
def test_parse_rejects_bad_fields(
    make_edit: Callable[..., Edit], field: str, value: object
) -> None:
    data = _payload(make_edit)
    data[field] = value
    with pytest.raises(ParseError, match=field):
        parse_edit(json.dumps(data).encode())


def test_parse_rejects_missing_and_unknown_fields(make_edit: Callable[..., Edit]) -> None:
    data = _payload(make_edit)
    del data["page_id"]
    with pytest.raises(ParseError, match="page_id"):
        parse_edit(json.dumps(data).encode())

    data = _payload(make_edit)
    data["surprise"] = 1
    with pytest.raises(ParseError, match="surprise"):
        parse_edit(json.dumps(data).encode())


def test_edit_to_row_maps_every_column(make_edit: Callable[..., Edit]) -> None:
    edit = make_edit(is_revert=True, revert_method="rollback", reverted_rev_ids=[7])
    row = edit_to_row(edit)
    db_columns = {c.name for c in EditRow.__table__.columns} - {"ingested_at"}
    assert set(row) == db_columns
    assert row["ts"] == datetime(2026, 11, 29, 11, 33, 59, tzinfo=UTC)
    assert row["reverted_rev_ids"] == [7]
    assert row["revert_method"] == "rollback"
    assert row["byte_delta"] == 265
