"""Auto label rule shared by the labeler and the bootstrap dataset."""

from __future__ import annotations

from datetime import timedelta

import pytest

from revert_core.labels import auto_label, revert_method


def test_revert_method_from_tags() -> None:
    assert revert_method(["mw-undo", "mw-reverted"]) == "undo"
    assert revert_method(["mw-manual-revert", "mw-rollback"]) == "rollback"
    assert revert_method(["visualeditor"]) is None


H48 = timedelta(hours=48)


@pytest.mark.parametrize(
    ("reverted", "delay", "age", "expected"),
    [
        (True, timedelta(minutes=5), timedelta(days=3), "VANDALISM"),
        (True, None, timedelta(hours=1), "VANDALISM"),  # revert not in our data
        (True, timedelta(days=3), timedelta(days=5), "OK"),  # after the horizon
        (False, None, timedelta(days=3), "OK"),
        (False, None, timedelta(hours=47), None),  # pending
    ],
)
def test_auto_label(
    reverted: bool, delay: timedelta | None, age: timedelta, expected: str | None
) -> None:
    assert auto_label(reverted, delay, age, H48) == expected
