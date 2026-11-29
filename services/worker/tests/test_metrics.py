from __future__ import annotations

from worker.metrics import SlidingWindow


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_rate_over_window() -> None:
    clock = Clock()
    w = SlidingWindow(10, clock=clock)
    clock.now += 10
    w.add(1.0, count=50)
    assert w.rate() == 5.0  # 50 records / 10 s
    clock.now += 11
    assert w.rate() == 0.0  # evicted


def test_rate_before_window_filled_uses_elapsed_time() -> None:
    clock = Clock()
    w = SlidingWindow(60, clock=clock)
    clock.now += 2
    w.add(1.0, count=10)
    assert w.rate() == 5.0


def test_p95_nearest_rank() -> None:
    clock = Clock()
    w = SlidingWindow(60, clock=clock)
    assert w.quantile(0.95) is None
    for v in range(1, 101):
        w.add(float(v))
    assert w.quantile(0.95) == 95.0
    assert w.quantile(0.5) == 50.0
