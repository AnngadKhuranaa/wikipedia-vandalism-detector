"""/health/system, the live hub, /ws/live, the Kafka feed mapping, CORS, /metrics."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest
from starlette.websockets import WebSocketDisconnect

from api.live import LiveFeed, LiveHub, parse_channels, run_health_ticker
from api.testing import TARGETS, FakeMetrics
from revert_core.config import Settings


def exposition(**gauges: float) -> str:
    """Prometheus text for gauges (``name=value``); ``*_total`` names become counters."""
    registry = CollectorRegistry()
    for name, v in gauges.items():
        if name.endswith("_total"):
            Counter(name.removesuffix("_total"), "test", registry=registry).inc(v)
        else:
            Gauge(name, "test", registry=registry).set(v)
    return generate_latest(registry).decode()


WORKER = exposition(
    worker_consumed_per_second=12.5,
    worker_consumer_lag_total=40,
    worker_processing_latency_p95_seconds=0.8,
    worker_errors_total=3,
    process_start_time_seconds=1_000.0,
)
INGESTOR = exposition(
    ingestor_last_edit_timestamp_seconds=1_764_460_800,  # 2025-11-30T00:00:00Z
    ingestor_events_invalid_total=2,
    ingestor_stream_connected=1,
)


# ---- health ---------------------------------------------------------------------------


def test_health_all_up(client: TestClient, fake_metrics: FakeMetrics) -> None:
    fake_metrics.bodies.update(
        {TARGETS["worker"]: WORKER, TARGETS["ingestor"]: INGESTOR, TARGETS["labeler"]: ""}
    )
    body = client.get("/api/health/system").json()
    assert body["status"] == "ok"
    assert body["events_per_sec"] == 12.5
    assert body["consumer_lag"] == 40
    assert body["p95_latency_seconds"] == 0.8
    assert body["errors_total"] == 5
    assert body["last_event_time"].startswith("2025-11-30T00:00:00")
    assert body["services"]["worker"]["uptime_seconds"] > 0
    assert body["services"]["database"]["up"] is True
    assert body["services"]["api"]["up"] is True


def test_health_degraded_when_a_service_is_down(
    client: TestClient, fake_metrics: FakeMetrics
) -> None:
    fake_metrics.bodies.update({TARGETS["worker"]: WORKER, TARGETS["ingestor"]: INGESTOR})
    body = client.get("/api/health/system").json()  # labeler unreachable
    assert body["status"] == "degraded"
    assert body["services_down"] == ["labeler"]
    assert "ConnectionError" in body["services"]["labeler"]["error"]
    assert body["events_per_sec"] == 12.5


def test_health_garbage_metrics_counts_as_down(
    client: TestClient, fake_metrics: FakeMetrics
) -> None:
    fake_metrics.bodies[TARGETS["worker"]] = "this is { not prometheus"
    body = client.get("/api/health/system").json()
    assert body["services"]["worker"]["up"] is False
    assert body["events_per_sec"] is None


# ---- hub ------------------------------------------------------------------------------


def test_hub_routes_by_channel_and_dedupes() -> None:
    async def scenario() -> None:
        hub = LiveHub(queue_size=10, dedupe_size=100)
        flags = hub.subscribe({"flagged"})
        everything = hub.subscribe({"flagged", "spikes"})
        assert hub.publish("flagged", {"rev_id": 1}) == 2
        assert hub.publish("spikes", {"id": 9}) == 1
        assert hub.publish("flagged", {"rev_id": 1}) == 0  # redelivery: not sent again
        assert flags.queue.qsize() == 1 and everything.queue.qsize() == 2
        assert (await everything.queue.get()) == {"channel": "flagged", "data": {"rev_id": 1}}
        hub.unsubscribe(flags)
        assert hub.publish("flagged", {"rev_id": 2}) == 1

    asyncio.run(scenario())


def test_slow_client_drops_oldest() -> None:
    async def scenario() -> None:
        hub = LiveHub(queue_size=2, dedupe_size=0)
        sub = hub.subscribe({"flagged"})
        for i in range(5):
            hub.publish("flagged", {"rev_id": i})
        got = [(await sub.queue.get())["data"]["rev_id"] for _ in range(2)]
        assert got == [3, 4] and sub.dropped == 3

    asyncio.run(scenario())


def test_parse_channels() -> None:
    assert parse_channels(None) == frozenset({"flagged", "edit_wars", "spikes", "health"})
    assert parse_channels("flagged, spikes") == frozenset({"flagged", "spikes"})
    assert parse_channels("flagged,nope") is None


def test_feed_maps_topics_to_channels_and_skips_bad_messages() -> None:
    async def scenario() -> None:
        hub = LiveHub(queue_size=10, dedupe_size=100)
        sub = hub.subscribe({"flagged", "edit_wars", "spikes"})
        feed = LiveFeed(Settings(), hub)
        feed.handle("detections.edit_wars", b'{"id": 1, "change": "new"}')
        feed.handle("edits.flagged", b"not json")
        feed.handle("edits.flagged", b"[1, 2]")
        feed.handle("other.topic", b"{}")
        feed.handle("detections.spikes", None)
        assert sub.queue.qsize() == 1
        assert (await sub.queue.get())["channel"] == "edit_wars"

    asyncio.run(scenario())


def test_health_ticker_only_runs_with_listeners() -> None:
    async def scenario() -> None:
        hub = LiveHub(queue_size=10, dedupe_size=100)
        calls = 0

        async def snapshot() -> dict[str, object]:
            nonlocal calls
            calls += 1
            return {"status": "ok"}

        stop = asyncio.Event()
        task = asyncio.create_task(run_health_ticker(hub, snapshot, 0.01, stop))
        await asyncio.sleep(0.05)
        assert calls == 0
        sub = hub.subscribe({"health"})
        msg = await asyncio.wait_for(sub.queue.get(), timeout=1)
        assert msg == {"channel": "health", "data": {"status": "ok"}}
        stop.set()
        await task

    asyncio.run(scenario())


# ---- websocket ------------------------------------------------------------------------


def test_ws_live_receives_subscribed_channels(app: FastAPI, client: TestClient) -> None:
    hub: LiveHub = app.state.revert.hub
    with client.websocket_connect("/api/ws/live?channels=flagged,spikes") as ws:
        assert ws.receive_json() == {
            "channel": "hello",
            "data": {"channels": ["flagged", "spikes"]},
        }
        # Publish from the app's event loop, as the Kafka feed does.
        client.portal.call(hub.publish, "edit_wars", {"id": 1})  # type: ignore[union-attr]
        client.portal.call(hub.publish, "flagged", {"rev_id": 42})  # type: ignore[union-attr]
        assert ws.receive_json() == {"channel": "flagged", "data": {"rev_id": 42}}
    # Disconnect unsubscribes.
    for _ in range(50):
        if not hub.subscribers:
            break
        client.portal.call(asyncio.sleep, 0.01)  # type: ignore[union-attr]
    assert hub.subscribers == set()


def test_ws_live_rejects_unknown_channel(client: TestClient) -> None:
    with (
        pytest.raises(WebSocketDisconnect) as exc,
        client.websocket_connect("/api/ws/live?channels=gossip") as ws,
    ):
        ws.receive_json()
    assert exc.value.code == 1008


# ---- CORS, metrics, liveness ----------------------------------------------------------


def test_cors_allows_only_configured_origins(client: TestClient) -> None:
    def preflight(origin: str) -> str | None:
        r = client.options(
            "/api/flags",
            headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
        )
        return r.headers.get("access-control-allow-origin")

    assert preflight("https://revert.example.app") == "https://revert.example.app"
    assert preflight("https://evil.example") is None


def test_metrics_and_healthz(client: TestClient) -> None:
    assert client.get("/healthz").json()["status"] == "ok"
    metrics = client.get("/metrics/").text
    assert "api_ws_clients" in metrics
