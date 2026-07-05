"""
APEX WebSocket manager — real-time push to dashboard.

Channels:
  /ws/portfolio   → NAV + positions updates (every 15 min during market hours)
  /ws/trades      → Trade execution stream (on each fill)
  /ws/scores      → Score updates (after each cycle)
  /ws/alerts      → Risk alerts + system events

The manager broadcasts events published on the EventBus to all connected WebSocket clients.
"""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from datetime import datetime
from typing import Any

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.websockets import WebSocketState

log = structlog.get_logger(__name__)

router = APIRouter()


class WebSocketManager:
    """Manages WebSocket connections per channel."""

    def __init__(self) -> None:
        self._connections: dict[str, list[WebSocket]] = defaultdict(list)

    async def connect(self, channel: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections[channel].append(websocket)
        log.info("ws.connected", channel=channel, total=len(self._connections[channel]))

    def disconnect(self, channel: str, websocket: WebSocket) -> None:
        conns = self._connections.get(channel, [])
        if websocket in conns:
            conns.remove(websocket)
        log.info("ws.disconnected", channel=channel, total=len(conns))

    async def broadcast(self, channel: str, data: dict[str, Any]) -> None:
        """Broadcast a message to all connected clients on a channel."""
        message = json.dumps({**data, "timestamp": datetime.utcnow().isoformat()})
        dead: list[WebSocket] = []

        for ws in list(self._connections.get(channel, [])):
            try:
                if ws.client_state == WebSocketState.CONNECTED:
                    await ws.send_text(message)
            except Exception:
                dead.append(ws)

        for ws in dead:
            self.disconnect(channel, ws)

    async def broadcast_all(self, data: dict[str, Any]) -> None:
        """Broadcast to all channels (e.g., halt event)."""
        for channel in list(self._connections.keys()):
            await self.broadcast(channel, data)

    def connection_count(self) -> dict[str, int]:
        return {ch: len(conns) for ch, conns in self._connections.items() if conns}


# Global manager singleton
manager = WebSocketManager()


@router.websocket("/portfolio")
async def portfolio_ws(websocket: WebSocket) -> None:
    await manager.connect("portfolio", websocket)
    try:
        # Send initial state immediately
        await websocket.send_text(json.dumps({
            "type": "connected",
            "channel": "portfolio",
            "message": "Connected to APEX portfolio stream",
        }))
        # Keep connection alive
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                if data == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except asyncio.TimeoutError:
                # Send heartbeat
                await websocket.send_text(json.dumps({"type": "heartbeat"}))
    except WebSocketDisconnect:
        manager.disconnect("portfolio", websocket)


@router.websocket("/trades")
async def trades_ws(websocket: WebSocket) -> None:
    await manager.connect("trades", websocket)
    try:
        await websocket.send_text(json.dumps({
            "type": "connected",
            "channel": "trades",
        }))
        while True:
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"type": "heartbeat"}))
    except WebSocketDisconnect:
        manager.disconnect("trades", websocket)


@router.websocket("/scores")
async def scores_ws(websocket: WebSocket) -> None:
    await manager.connect("scores", websocket)
    try:
        await websocket.send_text(json.dumps({"type": "connected", "channel": "scores"}))
        while True:
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"type": "heartbeat"}))
    except WebSocketDisconnect:
        manager.disconnect("scores", websocket)


@router.websocket("/alerts")
async def alerts_ws(websocket: WebSocket) -> None:
    await manager.connect("alerts", websocket)
    try:
        await websocket.send_text(json.dumps({"type": "connected", "channel": "alerts"}))
        while True:
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"type": "heartbeat"}))
    except WebSocketDisconnect:
        manager.disconnect("alerts", websocket)
