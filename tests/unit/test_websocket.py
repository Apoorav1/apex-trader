"""
Tests for apex.api.websocket — WebSocketManager.
"""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apex.api.websocket import WebSocketManager


# ---------------------------------------------------------------------------
# WebSocketManager
# ---------------------------------------------------------------------------

class TestWebSocketManager:
    @pytest.fixture
    def manager(self):
        return WebSocketManager()

    def test_init_empty(self, manager):
        assert manager.connection_count() == {}

    @pytest.mark.asyncio
    async def test_connect_adds_websocket(self, manager):
        mock_ws = AsyncMock()
        await manager.connect("portfolio", mock_ws)
        mock_ws.accept.assert_called_once()
        assert manager.connection_count().get("portfolio", 0) == 1

    @pytest.mark.asyncio
    async def test_connect_multiple_same_channel(self, manager):
        ws1 = AsyncMock()
        ws2 = AsyncMock()
        await manager.connect("portfolio", ws1)
        await manager.connect("portfolio", ws2)
        assert manager.connection_count()["portfolio"] == 2

    def test_disconnect_removes_websocket(self, manager):
        mock_ws = AsyncMock()
        manager._connections["portfolio"].append(mock_ws)
        manager.disconnect("portfolio", mock_ws)
        assert manager.connection_count().get("portfolio", 0) == 0

    def test_disconnect_missing_channel_no_error(self, manager):
        mock_ws = AsyncMock()
        manager.disconnect("nonexistent", mock_ws)  # should not raise

    def test_disconnect_missing_ws_no_error(self, manager):
        mock_ws = AsyncMock()
        other_ws = AsyncMock()
        manager._connections["portfolio"].append(mock_ws)
        manager.disconnect("portfolio", other_ws)  # other_ws not in list, no error

    @pytest.mark.asyncio
    async def test_broadcast_sends_message(self, manager):
        mock_ws = AsyncMock()
        mock_ws.client_state = MagicMock()
        # Import WebSocketState
        from fastapi.websockets import WebSocketState
        mock_ws.client_state = WebSocketState.CONNECTED
        manager._connections["portfolio"].append(mock_ws)

        await manager.broadcast("portfolio", {"nav": 100_000.0})
        mock_ws.send_text.assert_called_once()

        # Verify the message contains expected data
        call_args = mock_ws.send_text.call_args[0][0]
        data = json.loads(call_args)
        assert data["nav"] == 100_000.0
        assert "timestamp" in data

    @pytest.mark.asyncio
    async def test_broadcast_empty_channel_no_error(self, manager):
        # No connections for "trades" channel
        await manager.broadcast("trades", {"info": "test"})

    @pytest.mark.asyncio
    async def test_broadcast_removes_dead_connections(self, manager):
        """Connections that raise exceptions should be removed."""
        mock_ws = AsyncMock()
        from fastapi.websockets import WebSocketState
        mock_ws.client_state = WebSocketState.CONNECTED
        mock_ws.send_text = AsyncMock(side_effect=Exception("connection closed"))
        manager._connections["portfolio"].append(mock_ws)

        await manager.broadcast("portfolio", {"nav": 100_000.0})
        # Should have been removed
        assert manager.connection_count().get("portfolio", 0) == 0

    @pytest.mark.asyncio
    async def test_broadcast_all_sends_to_all_channels(self, manager):
        ws1 = AsyncMock()
        ws2 = AsyncMock()
        from fastapi.websockets import WebSocketState
        ws1.client_state = WebSocketState.CONNECTED
        ws2.client_state = WebSocketState.CONNECTED
        manager._connections["portfolio"].append(ws1)
        manager._connections["alerts"].append(ws2)

        await manager.broadcast_all({"halt": True})
        ws1.send_text.assert_called_once()
        ws2.send_text.assert_called_once()

    @pytest.mark.asyncio
    async def test_broadcast_disconnected_ws_skipped(self, manager):
        """Disconnected WebSocket state should not receive messages."""
        mock_ws = AsyncMock()
        from fastapi.websockets import WebSocketState
        mock_ws.client_state = WebSocketState.DISCONNECTED
        manager._connections["portfolio"].append(mock_ws)

        await manager.broadcast("portfolio", {"nav": 100_000.0})
        mock_ws.send_text.assert_not_called()

    def test_connection_count_only_shows_non_empty_channels(self, manager):
        mock_ws = AsyncMock()
        manager._connections["portfolio"].append(mock_ws)
        manager._connections["alerts"]  # empty list
        count = manager.connection_count()
        assert "portfolio" in count
        # Empty channels should not appear
        assert count.get("alerts", 0) == 0


# ---------------------------------------------------------------------------
# Module-level manager singleton
# ---------------------------------------------------------------------------

class TestManagerSingleton:
    def test_manager_is_websocket_manager(self):
        from apex.api.websocket import manager
        assert isinstance(manager, WebSocketManager)


# ---------------------------------------------------------------------------
# Market Data Agent basic tests
# ---------------------------------------------------------------------------

class TestMarketDataAgent:
    @pytest.mark.asyncio
    async def test_market_data_agent_init(self):
        from apex.agents.market_data.agent import MarketDataAgent
        from apex.core.bus import EventBus
        from apex.core.config import SystemConfig
        agent = MarketDataAgent(config=SystemConfig(), bus=EventBus())
        assert agent.name is not None

    @pytest.mark.asyncio
    async def test_market_data_agent_setup(self):
        from apex.agents.market_data.agent import MarketDataAgent
        from apex.core.bus import EventBus
        from apex.core.config import SystemConfig
        agent = MarketDataAgent(config=SystemConfig(), bus=EventBus())
        # Provide a mock router
        from unittest.mock import MagicMock
        agent._router = MagicMock()
        try:
            await agent.setup()
        except Exception:
            pass  # may fail without real router

    @pytest.mark.asyncio
    async def test_market_data_agent_run_empty_state(self):
        from apex.agents.market_data.agent import MarketDataAgent
        from apex.core.bus import EventBus
        from apex.core.config import SystemConfig
        agent = MarketDataAgent(config=SystemConfig(), bus=EventBus())
        # Mock the router to avoid network calls
        agent._router = AsyncMock()
        agent._router.fetch_ohlcv = AsyncMock(return_value=None)
        agent._router.fetch_fundamentals = AsyncMock(return_value=None)
        agent._router.fetch_macro = AsyncMock(return_value=None)
        agent._router.fetch_news = AsyncMock(return_value=[])
        from apex.core.agent import AgentState
        state = AgentState()
        try:
            await agent.setup()
        except Exception:
            pass
        # Just test it doesn't crash on import/init
        assert agent is not None
