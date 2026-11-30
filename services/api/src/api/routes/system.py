"""GET /health/system and WebSocket /ws/live."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Annotated, Any

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from api.deps import AppState, State
from api.live import CHANNELS, parse_channels

router = APIRouter(tags=["system"])


@router.get("/health/system")
async def health_system(state: State) -> dict[str, Any]:
    """Events/sec, consumer lag, p95 latency, errors, last event time, per-service status."""
    return await state.health.snapshot()


@router.websocket("/ws/live")
async def ws_live(
    websocket: WebSocket,
    channels: Annotated[
        str | None, Query(description=f"comma-separated: {', '.join(CHANNELS)}")
    ] = None,
) -> None:
    """Push messages ``{"channel": ..., "data": ...}``. Default: every channel."""
    state: AppState = websocket.app.state.revert
    wanted = parse_channels(channels)
    if wanted is None:
        await websocket.close(code=1008, reason=f"channels must be among {', '.join(CHANNELS)}")
        return
    await websocket.accept()
    sub = state.hub.subscribe(wanted)

    async def send() -> None:
        while True:
            await websocket.send_json(await sub.queue.get())

    async def receive() -> None:  # only to notice the client going away
        while True:
            await websocket.receive_text()

    tasks = [asyncio.create_task(send()), asyncio.create_task(receive())]
    try:
        await websocket.send_json({"channel": "hello", "data": {"channels": sorted(wanted)}})
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    except WebSocketDisconnect:
        pass
    finally:
        state.hub.unsubscribe(sub)
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                await t
