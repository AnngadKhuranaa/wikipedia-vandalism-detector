"""Detector timer loop and the thread -> event loop publish bridge."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pytest
from aiokafka.errors import KafkaConnectionError
from sqlalchemy.exc import OperationalError

from worker import metrics
from worker.detectors import DetectorLoop, sync_publisher

pytestmark = pytest.mark.anyio


@dataclass(frozen=True)
class Change:
    change: str


@dataclass
class ScriptedDetector:
    """Returns or raises the scripted results in order, then returns nothing."""

    script: list[list[Change] | Exception] = field(default_factory=list)
    name: str = "test"
    runs: int = 0
    on_run: Callable[[int], None] | None = None

    def run_once(self) -> Sequence[Change]:
        self.runs += 1
        if self.on_run is not None:
            self.on_run(self.runs)
        step = self.script.pop(0) if self.script else []
        if isinstance(step, Exception):
            raise step
        return step


def runs(outcome: str) -> float:
    return float(metrics.DETECTOR_RUNS.labels("test", outcome)._value.get())


async def test_tick_outcomes_are_counted_and_never_raise() -> None:
    det = ScriptedDetector(
        [
            [Change("new"), Change("updated")],
            OperationalError("SELECT 1", {}, Exception("down")),
            KafkaConnectionError(),
            TimeoutError(),
            RuntimeError("bug"),
        ]
    )
    loop = DetectorLoop(det, interval_seconds=1)
    before = {o: runs(o) for o in ("ok", "db_unavailable", "publish_failed", "error")}
    new_before = metrics.DETECTIONS_PUBLISHED.labels("test", "new")._value.get()

    outcomes = [await loop.tick() for _ in range(5)]

    assert outcomes == ["ok", "db_unavailable", "publish_failed", "publish_failed", "error"]
    assert runs("ok") - before["ok"] == 1
    assert runs("publish_failed") - before["publish_failed"] == 2
    assert metrics.DETECTIONS_PUBLISHED.labels("test", "new")._value.get() - new_before == 1


async def test_loop_keeps_running_after_errors_and_stops_on_request() -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def stop_on_third(run: int) -> None:  # called in the worker thread
        if run == 3:
            loop.call_soon_threadsafe(stop.set)

    det = ScriptedDetector([RuntimeError("bug")], on_run=stop_on_third)
    await asyncio.wait_for(DetectorLoop(det, interval_seconds=0.01).run(stop), timeout=2)
    assert det.runs == 3


async def test_sync_publisher_runs_on_the_event_loop_from_a_thread() -> None:
    got: list[int] = []
    loop_thread: list[bool] = []

    async def publish(events: Sequence[int]) -> None:
        loop_thread.append(asyncio.get_running_loop() is main_loop)
        got.extend(events)

    main_loop = asyncio.get_running_loop()
    bridge = sync_publisher(main_loop, publish, timeout_seconds=1)
    await asyncio.to_thread(bridge, [1, 2])
    assert got == [1, 2]
    assert loop_thread == [True]


async def test_sync_publisher_raises_publish_errors_in_the_thread() -> None:
    async def publish(events: Sequence[int]) -> None:
        raise KafkaConnectionError()

    bridge = sync_publisher(asyncio.get_running_loop(), publish, timeout_seconds=1)
    with pytest.raises(KafkaConnectionError):
        await asyncio.to_thread(bridge, [1])


async def test_sync_publisher_times_out() -> None:
    async def publish(events: Sequence[int]) -> None:
        await asyncio.sleep(10)

    bridge = sync_publisher(asyncio.get_running_loop(), publish, timeout_seconds=0.05)
    with pytest.raises(TimeoutError):
        await asyncio.to_thread(bridge, [1])
