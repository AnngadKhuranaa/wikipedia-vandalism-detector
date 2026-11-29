"""Exponential backoff with jitter."""

from __future__ import annotations

import random


class Backoff:
    """Delay doubles per attempt up to ``maximum``; "equal jitter" keeps it >= half.

    ``next_delay(retry_after)`` never returns less than a server's Retry-After.
    """

    def __init__(self, initial: float, maximum: float, rng: random.Random | None = None) -> None:
        self.initial = initial
        self.maximum = maximum
        self.attempt = 0
        # Jitter only spreads reconnects; it is not security-sensitive.
        self._rng = rng or random.Random()  # noqa: S311

    def next_delay(self, retry_after: float | None = None) -> float:
        cap = min(self.maximum, self.initial * 2.0**self.attempt)
        self.attempt += 1
        delay = cap / 2 + self._rng.uniform(0, cap / 2)
        return max(delay, retry_after or 0.0)

    def reset(self) -> None:
        self.attempt = 0
