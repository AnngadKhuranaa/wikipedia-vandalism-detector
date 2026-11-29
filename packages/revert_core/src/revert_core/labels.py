"""Automatic revert labels (SPEC §8), shared by the labeler and ml/bootstrap_dataset.py.

An edit is a VANDALISM-proxy when it was reverted within the horizon
(``labeler.revert_horizon_hours``), otherwise OK. Reverts include good-faith
mistakes, so these labels are noisy; reviewer labels override them.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from typing import Literal

AutoLabel = Literal["VANDALISM", "OK"]

# MediaWiki change tags (software-defined names, not tunables).
REVERTED_TAG = "mw-reverted"
REVERT_TAGS = {"mw-rollback": "rollback", "mw-undo": "undo", "mw-manual-revert": "manual"}


def revert_method(tags: Sequence[str]) -> str | None:
    """Revert method from the edit's own tags (first match in REVERT_TAGS order)."""
    for tag, method in REVERT_TAGS.items():
        if tag in tags:
            return method
    return None


def auto_label(
    is_reverted: bool,
    revert_delay: timedelta | None,
    age_at_fetch: timedelta,
    horizon: timedelta,
) -> AutoLabel | None:
    """Reverted within the horizon -> VANDALISM; not reverted by then -> OK.

    ``revert_delay`` is revert time minus edit time, None when the revert is not
    in our data (only the ``mw-reverted`` tag says so). A revert later than the
    horizon gives OK: an edit that stood for longer was not caught as vandalism.
    ``age_at_fetch`` is how old the edit was when its tags were read; under the
    horizon it may still be reverted, so there is no label yet (None).
    """
    if is_reverted and (revert_delay is None or revert_delay <= horizon):
        return "VANDALISM"
    if age_at_fetch < horizon:
        return None  # could still be reverted within the horizon
    return "OK"
