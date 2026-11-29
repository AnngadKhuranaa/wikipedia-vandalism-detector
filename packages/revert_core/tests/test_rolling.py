"""Rolling-window semantics, via the in-memory backend (SQL parity: worker tests)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from revert_core.config import ScoringSettings
from revert_core.features import RollingCounts
from revert_core.rolling import HistoryIndex, RollingWindows

T0 = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
WINDOWS = RollingWindows.from_settings(ScoringSettings())


@dataclass(frozen=True)
class H:
    rev_id: int
    ts: datetime
    page_id: int = 1
    user_name: str | None = "Alice"
    is_revert: bool = False
    reverted_rev_ids: list[int] | None = None


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def counts(history: list[H], target: H) -> RollingCounts:
    return HistoryIndex(history, WINDOWS).counts_for(target)


def test_windows_from_settings() -> None:
    assert (
        RollingWindows(
            page_short=timedelta(minutes=15),
            page_long=timedelta(hours=24),
            user_recent=timedelta(hours=1),
            user_reverted_lookback=timedelta(days=14),
        )
        == WINDOWS
    )


def test_empty_history() -> None:
    assert counts([], H(10, at(0))) == RollingCounts()


def test_page_short_and_long_windows() -> None:
    history = [
        H(1, at(-25 * 60), user_name="X"),  # outside 24 h
        H(2, at(-23 * 60), user_name="X"),  # inside 24 h only
        H(3, at(-20), user_name="X"),  # inside 24 h only
        H(4, at(-15), user_name="X"),  # exactly 15 min: inclusive
        H(5, at(-1), user_name="X"),
        H(6, at(-1), page_id=2, user_name="X"),  # other page
    ]
    c = counts(history, H(10, at(0), user_name="Y"))
    assert (c.page_edits_short, c.page_edits_long) == (2, 4)


def test_user_window_counts_all_pages() -> None:
    history = [
        H(1, at(-61)),  # outside 1 h
        H(2, at(-60), page_id=7),  # boundary: inclusive
        H(3, at(-5), page_id=8),
        H(4, at(-5), user_name="Bob"),
    ]
    assert counts(history, H(10, at(0))).user_edits_recent == 2


def test_target_itself_and_later_edits_are_excluded() -> None:
    target = H(10, at(0))
    history = [target, H(11, at(0)), H(12, at(5)), H(9, at(-1))]
    c = counts(history, target)
    assert (c.page_edits_short, c.user_edits_recent) == (1, 1)


def test_same_second_tie_broken_by_rev_id() -> None:
    history = [H(9, at(0)), H(10, at(0)), H(11, at(0))]
    assert counts(history, H(10, at(0))).page_edits_short == 1


def test_hidden_user_has_no_user_features() -> None:
    history = [H(1, at(-1), user_name=None), H(2, at(-2), user_name=None)]
    c = counts(history, H(10, at(0), user_name=None))
    assert c.user_edits_recent == 0
    assert c.page_edits_short == 2  # page features still count hidden users


def test_previously_reverted_single_revision() -> None:
    history = [
        H(1, at(-30)),
        H(2, at(-20), user_name="Patroller", is_revert=True, reverted_rev_ids=[1]),
    ]
    assert counts(history, H(10, at(0), page_id=5)).user_previously_reverted is True


def test_previously_reverted_inside_a_range() -> None:
    # Revert of revisions 1..3 by several users stores only the endpoints [1, 3].
    history = [
        H(1, at(-30), user_name="Bob"),
        H(2, at(-29)),  # Alice, in the middle of the range
        H(3, at(-28), user_name="Bob"),
        H(4, at(-20), user_name="Patroller", is_revert=True, reverted_rev_ids=[1, 3]),
    ]
    assert counts(history, H(10, at(0))).user_previously_reverted is True


def test_revert_on_another_page_does_not_count() -> None:
    history = [
        H(1, at(-30), page_id=1),
        H(2, at(-20), page_id=2, user_name="P", is_revert=True, reverted_rev_ids=[1]),
    ]
    assert counts(history, H(10, at(0))).user_previously_reverted is False


def test_revert_after_target_does_not_count() -> None:
    """No leakage: a revert saved after the target edit is in its future."""
    history = [
        H(1, at(-30)),
        H(11, at(5), user_name="P", is_revert=True, reverted_rev_ids=[1]),
    ]
    assert counts(history, H(10, at(0))).user_previously_reverted is False


def test_target_being_reverted_later_does_not_count() -> None:
    target = H(10, at(0))
    history = [target, H(12, at(3), user_name="P", is_revert=True, reverted_rev_ids=[10])]
    assert counts(history, target).user_previously_reverted is False


def test_previously_reverted_respects_lookback() -> None:
    old = at(-15 * 24 * 60)  # 15 days ago, lookback is 14
    history = [
        H(1, old),
        H(2, old + timedelta(minutes=5), user_name="P", is_revert=True, reverted_rev_ids=[1]),
    ]
    assert counts(history, H(10, at(0))).user_previously_reverted is False


def test_other_users_reverted_edit_does_not_count() -> None:
    history = [
        H(1, at(-30), user_name="Bob"),
        H(2, at(-20), user_name="P", is_revert=True, reverted_rev_ids=[1]),
        H(3, at(-10)),  # Alice edited the page, but was not reverted
    ]
    assert counts(history, H(10, at(0))).user_previously_reverted is False


def test_counts_when_rev_order_disagrees_with_ts() -> None:
    """Fast path (rev ids ascend with ts) and fallback (they don't) count the same."""
    target = H(10, at(0))
    in_order = [H(5, at(-10)), H(6, at(-5)), H(12, at(-1)), target]  # 12: saved after target
    out_of_order = [H(5, at(-5)), H(6, at(-10)), H(12, at(-1)), target]  # 6 before 5 in ts
    for history in (in_order, out_of_order):
        c = counts(history, target)
        assert (c.page_edits_short, c.page_edits_long, c.user_edits_recent) == (2, 2, 2)
