"""Stage 1 static feature functions and the full feature vector."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest

from revert_core.features import (
    FEATURE_NAMES,
    RollingCounts,
    Stage1Features,
    abs_delta,
    comment_empty,
    comment_length,
    extract_stage1,
    hour_of_day,
    is_new_page,
    relative_change,
    summary_text,
)
from revert_core.models import Edit


def make_edit(**over: Any) -> Edit:
    base: dict[str, Any] = {
        "event_id": "e",
        "rev_id": 10,
        "parent_rev_id": 9,
        "page_id": 1,
        "page_title": "Example",
        "ts": datetime(2026, 11, 29, 14, 5, tzinfo=UTC),
        "user_name": "Someone",
        "user_is_anon": False,
        "user_is_bot": False,
        "is_minor": False,
        "comment": "fix typo",
        "old_len": 1000,
        "new_len": 900,
        "byte_delta": -100,
    }
    base.update(over)
    return Edit(**base)


@pytest.mark.parametrize(("delta", "expected"), [(-250, 250), (0, 0), (42, 42)])
def test_abs_delta(delta: int, expected: int) -> None:
    assert abs_delta(delta) == expected


@pytest.mark.parametrize(
    ("delta", "old_len", "expected"),
    [
        (-1000, 1000, -1.0),  # blanked
        (-250, 1000, -0.25),
        (500, 500, 1.0),  # doubled
        (0, 1000, 0.0),
        (300, None, 1.0),  # new page with text
        (300, 0, 1.0),  # previously empty page
        (0, 0, 0.0),  # no division by zero
        (0, None, 0.0),
    ],
)
def test_relative_change(delta: int, old_len: int | None, expected: float) -> None:
    assert relative_change(delta, old_len) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("comment", "text"),
    [
        ("", ""),
        ("   ", ""),
        ("/* Early life */", ""),
        ("/* Early life */ ", ""),
        ("/* Early life */ added birth date", "added birth date"),
        ("fixed /* not a section */ typo", "fixed  typo"),
        ("/* A */ /* B */", ""),
        ("plain summary", "plain summary"),
    ],
)
def test_summary_text_strips_section_prefix(comment: str, text: str) -> None:
    assert summary_text(comment) == text


@pytest.mark.parametrize(
    ("comment", "empty"),
    [("", True), ("  ", True), ("/* History */", True), ("/* History */ ce", False), ("x", False)],
)
def test_comment_empty(comment: str, empty: bool) -> None:
    assert comment_empty(comment) is empty


@pytest.mark.parametrize(
    ("comment", "length"),
    [("", 0), ("/* History */", 0), ("/* History */ copyedit", 8), ("rv vandalism", 12)],
)
def test_comment_length_counts_only_editor_text(comment: str, length: int) -> None:
    assert comment_length(comment) == length


def test_hour_of_day_is_utc() -> None:
    assert hour_of_day(datetime(2026, 11, 29, 23, 59, tzinfo=UTC)) == 23
    ist = timezone(timedelta(hours=5, minutes=30))
    assert hour_of_day(datetime(2026, 11, 30, 4, 0, tzinfo=ist)) == 22  # 22:30 UTC
    assert hour_of_day(datetime(2026, 11, 29, 7, 0)) == 7  # naive = already UTC


@pytest.mark.parametrize(
    ("old_len", "parent", "new"),
    [(1000, 9, False), (None, None, True), (None, 9, True), (0, None, True), (0, 9, False)],
)
def test_is_new_page(old_len: int | None, parent: int | None, new: bool) -> None:
    assert is_new_page(old_len, parent) is new


def test_extract_stage1_combines_static_and_rolling() -> None:
    edit = make_edit(comment="/* Plot */", user_is_anon=True, is_minor=True)
    rolling = RollingCounts(
        page_edits_short=2, page_edits_long=7, user_edits_recent=3, user_previously_reverted=True
    )
    f = extract_stage1(edit, rolling)
    assert f == Stage1Features(
        byte_delta=-100,
        abs_delta=100,
        relative_change=-0.1,
        user_is_anon=True,
        user_is_bot=False,
        is_minor=True,
        comment_empty=True,
        comment_length=0,
        hour_of_day=14,
        page_edits_short=2,
        page_edits_long=7,
        user_edits_recent=3,
        user_previously_reverted=True,
        is_new_page=False,
    )


def test_feature_vector_order_and_json() -> None:
    f = extract_stage1(make_edit(), RollingCounts())
    assert list(f.as_dict()) == list(FEATURE_NAMES)
    assert len(f.as_vector()) == len(FEATURE_NAMES)
    assert f.as_vector()[FEATURE_NAMES.index("abs_delta")] == 100.0
    assert f.as_vector()[FEATURE_NAMES.index("user_is_anon")] == 0.0


def test_default_rolling_counts_are_zero() -> None:
    f = extract_stage1(make_edit(), RollingCounts())
    assert (f.page_edits_short, f.page_edits_long, f.user_edits_recent) == (0, 0, 0)
    assert f.user_previously_reverted is False
