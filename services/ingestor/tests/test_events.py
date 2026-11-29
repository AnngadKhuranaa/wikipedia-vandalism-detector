from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from ingestor.events import NormalisationError, is_wanted, normalise
from ingestor.producer import message_key, message_value
from revert_core.models import Edit


def wanted(event: dict[str, Any]) -> bool:
    return is_wanted(event, wiki="enwiki", namespace=0, change_kinds=["edit"])


# ---- filter -----------------------------------------------------------------


def test_filter_keeps_enwiki_article_edit(event: dict[str, Any]) -> None:
    assert wanted(event)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("wiki_id",), "dewiki"),
        (("wiki_id",), "wikidatawiki"),
        (("page", "namespace_id"), 1),  # Talk:
        (("page", "namespace_id"), 2),  # User:
        (("page_change_kind",), "create"),
        (("page_change_kind",), "delete"),
        (("page_change_kind",), "move"),
        (("meta", "domain"), "canary"),
    ],
)
def test_filter_drops(event: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    target = event
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert not wanted(event)


def test_filter_tolerates_missing_fields() -> None:
    assert not wanted({})
    assert not wanted({"wiki_id": "enwiki", "page": None})


def test_filter_kinds_from_config(event: dict[str, Any]) -> None:
    event["page_change_kind"] = "create"
    assert is_wanted(event, wiki="enwiki", namespace=0, change_kinds=["edit", "create"])


# ---- normalisation ----------------------------------------------------------


def test_normalise_plain_edit(event: dict[str, Any]) -> None:
    edit = normalise(event)
    assert edit == Edit(
        event_id="6ee7135c-1f80-43fe-8bcb-9e54aae8948a",
        rev_id=1388679453,
        parent_rev_id=1388679116,
        page_id=262766,
        page_title="Paramount leader",
        ts=datetime(2026, 11, 29, 11, 33, 59, tzinfo=UTC),
        user_name="ExampleEditor",
        user_id=50634332,
        user_is_anon=False,
        user_is_bot=False,
        user_edit_count=16628,
        user_registration_ts=datetime(2025, 11, 8, 21, 21, 56, tzinfo=UTC),
        is_minor=True,
        comment="/* List of paramount leaders */",
        old_len=41485,
        new_len=41750,
        byte_delta=265,
        is_revert=False,
        revert_method=None,
        reverted_rev_ids=None,
    )


def test_normalise_revert(event: dict[str, Any], revert_block: dict[str, Any]) -> None:
    event["revision"]["revert"] = revert_block
    edit = normalise(event)
    assert edit.is_revert
    assert edit.revert_method == "undo"
    assert edit.reverted_rev_ids == [1388677861]  # oldest == newest -> one id


def test_normalise_multi_revision_revert_keeps_range_endpoints(
    event: dict[str, Any], revert_block: dict[str, Any]
) -> None:
    event["revision"]["revert"] = {
        **revert_block,
        "method": "rollback",
        "rev_reverted_oldest_id": 100,
        "rev_reverted_newest_id": 105,
    }
    assert normalise(event).reverted_rev_ids == [100, 105]


def test_normalise_unknown_revert_method_is_still_a_revert(
    event: dict[str, Any], revert_block: dict[str, Any]
) -> None:
    event["revision"]["revert"] = {**revert_block, "method": "future-method"}
    edit = normalise(event)
    assert edit.is_revert and edit.revert_method is None


def test_normalise_temp_account_is_anon(event: dict[str, Any], temp_editor: dict[str, Any]) -> None:
    event["revision"]["editor"] = temp_editor
    edit = normalise(event)
    assert edit.user_is_anon
    assert edit.user_name == "~2026-62670-50"


def test_normalise_ip_editor_without_user_id_is_anon(event: dict[str, Any]) -> None:
    event["revision"]["editor"] = {"user_text": "192.0.2.7", "groups": ["*"], "is_bot": False}
    assert normalise(event).user_is_anon


def test_normalise_bot_by_flag_or_group(event: dict[str, Any]) -> None:
    event["revision"]["editor"]["is_bot"] = True
    assert normalise(event).user_is_bot
    event["revision"]["editor"]["is_bot"] = False
    event["revision"]["editor"]["groups"].append("bot")
    assert normalise(event).user_is_bot


def test_normalise_falls_back_to_performer(event: dict[str, Any]) -> None:
    del event["revision"]["editor"]
    assert normalise(event).user_name == "ExampleEditor"


def test_normalise_hidden_user_and_comment(event: dict[str, Any]) -> None:
    event["revision"]["is_editor_visible"] = False
    event["revision"]["is_comment_visible"] = False
    edit = normalise(event)
    assert edit.user_name is None and edit.user_id is None
    assert not edit.user_is_anon  # unknown, not anonymous
    assert edit.comment == ""


def test_normalise_negative_delta_and_missing_prior(event: dict[str, Any]) -> None:
    event["revision"]["rev_size"] = 100
    assert normalise(event).byte_delta == 100 - 41485
    del event["prior_state"]
    edit = normalise(event)
    assert edit.old_len is None and edit.byte_delta == 100


def test_normalise_empty_comment(event: dict[str, Any]) -> None:
    del event["revision"]["comment"]
    assert normalise(event).comment == ""


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e.pop("revision"),
        lambda e: e.pop("page"),
        lambda e: e["revision"].pop("rev_id"),
        lambda e: e["revision"].update(rev_dt="not a date"),
        lambda e: e["revision"].update(rev_dt="2026-11-29T11:33:59"),  # naive
        lambda e: e["page"].update(page_id=None),
    ],
)
def test_normalise_rejects_malformed(event: dict[str, Any], mutate: Any) -> None:
    mutate(event)
    with pytest.raises(NormalisationError):
        normalise(event)


def test_message_key_and_value_roundtrip(event: dict[str, Any]) -> None:
    edit = normalise(event)
    assert message_key(edit) == b"262766"
    assert Edit.model_validate_json(message_value(edit)) == edit
