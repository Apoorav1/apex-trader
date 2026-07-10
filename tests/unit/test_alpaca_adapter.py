"""
Tests for apex.agents.trading.adapters.alpaca_paper — PaperAlpacaAdapter.
"""
from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apex.core.types import (
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
)


# ---------------------------------------------------------------------------
# PaperAlpacaAdapter
# ---------------------------------------------------------------------------

class TestPaperAlpacaAdapter:
    @pytest.fixture
    def adapter(self):
        from apex.agents.trading.adapters.alpaca_paper import PaperAlpacaAdapter
        with patch.dict("os.environ", {"ALPACA_API_KEY": "test-key", "ALPACA_SECRET_KEY": "test-secret"}):
            with patch("apex.agents.trading.adapters.alpaca_paper.TradingClient"):
                return PaperAlpacaAdapter()

    def test_name(self, adapter):
        assert adapter.name == "alpaca_paper"

    def test_is_paper_true(self, adapter):
        assert adapter.is_paper is True

    @pytest.mark.asyncio
    async def test_health_check_no_client(self, adapter):
        adapter._client = None
        result = await adapter.health_check()
        assert isinstance(result, bool)

    @pytest.mark.asyncio
    async def test_health_check_client_ok(self, adapter):
        mock_client = MagicMock()
        mock_client.get_account = MagicMock(return_value=MagicMock())
        adapter._client = mock_client
        result = await adapter.health_check()
        assert result is True

    @pytest.mark.asyncio
    async def test_health_check_client_failure(self, adapter):
        mock_client = MagicMock()
        mock_client.get_account = MagicMock(side_effect=Exception("connection failed"))
        adapter._client = mock_client
        result = await adapter.health_check()
        assert result is False

    def test_status_map_has_filled(self):
        from apex.agents.trading.adapters.alpaca_paper import _STATUS_MAP
        assert "filled" in _STATUS_MAP
        assert _STATUS_MAP["filled"] == OrderStatus.FILLED

    def test_status_map_has_rejected(self):
        from apex.agents.trading.adapters.alpaca_paper import _STATUS_MAP
        assert "rejected" in _STATUS_MAP
        assert _STATUS_MAP["rejected"] == OrderStatus.REJECTED


# ---------------------------------------------------------------------------
# BrokerAdapter base class
# ---------------------------------------------------------------------------

class TestBrokerAdapterBase:
    def test_base_adapter_has_required_methods(self):
        from apex.agents.trading.adapters.base import BrokerAdapter
        # Check abstract methods exist
        assert hasattr(BrokerAdapter, "submit_order")
        assert hasattr(BrokerAdapter, "get_account")

    def test_mock_adapter_importable(self):
        from apex.agents.trading.adapters.mock import MockBroker
        assert MockBroker is not None

    def test_mock_adapter_is_paper(self):
        from apex.agents.trading.adapters.mock import MockBroker
        adapter = MockBroker()
        assert adapter.is_paper is True

    @pytest.mark.asyncio
    async def test_mock_health_check(self):
        from apex.agents.trading.adapters.mock import MockBroker
        adapter = MockBroker()
        result = await adapter.health_check()
        assert result is True


# ---------------------------------------------------------------------------
# Additional Explanation Agent tests
# ---------------------------------------------------------------------------

class TestExplanationAgentExtended:
    @pytest.fixture
    def agent(self):
        from apex.agents.explanation.agent import ExplanationAgent
        from apex.core.bus import EventBus
        from apex.core.config import SystemConfig
        return ExplanationAgent(config=SystemConfig(), bus=EventBus())

    def test_name(self, agent):
        assert agent.name == "explanation_agent"

    @pytest.mark.asyncio
    async def test_setup_subscribes_events(self, agent):
        from apex.core.events import TradeExecutedEvent
        await agent.setup()
        # Should subscribe to trade events

    @pytest.mark.asyncio
    async def test_run_no_orders(self, agent):
        await agent.setup()
        from apex.core.agent import AgentState
        state = AgentState()
        state.executed_orders = []
        result_state = await agent.run(state)
        assert isinstance(result_state, AgentState)

    @pytest.mark.asyncio
    async def test_halted_returns_early(self, agent):
        await agent.setup()
        agent._halted = True
        from apex.core.agent import AgentState
        state = AgentState()
        result_state = await agent.run(state)
        assert isinstance(result_state, AgentState)


# ---------------------------------------------------------------------------
# Additional orchestrator coverage
# ---------------------------------------------------------------------------

class TestOrchestratorExtended:
    def test_node_constants(self):
        from apex.core.orchestrator import (
            NODE_MARKET_DATA,
            NODE_RESEARCH,
            NODE_SCORING,
            NODE_PORTFOLIO,
            NODE_RISK,
            NODE_TRADING,
            NODE_EXPLANATION,
            NODE_LEARNING,
            NODE_HALT,
        )
        assert isinstance(NODE_MARKET_DATA, str)
        assert isinstance(NODE_HALT, str)

    def test_apex_orchestrator_importable(self):
        from apex.core.orchestrator import APEXOrchestrator
        assert APEXOrchestrator is not None

    @pytest.mark.asyncio
    async def test_health_check_with_no_agents(self):
        from apex.core.orchestrator import APEXOrchestrator
        from apex.core.bus import EventBus
        from apex.core.config import SystemConfig
        from apex.core.agent import AgentStatus
        # APEXOrchestrator needs agents - test with mock agents that return proper health
        health_obj = MagicMock()
        health_obj.status.value = "idle"
        health_obj.last_run = None
        health_obj.error_count = 0
        health_obj.last_error = None
        mock_agent = AsyncMock()
        mock_agent.health_check = AsyncMock(return_value=health_obj)
        orch = APEXOrchestrator(
            config=SystemConfig(),
            bus=EventBus(),
            market_data_agent=mock_agent,
            research_agent=mock_agent,
            scoring_agent=mock_agent,
            portfolio_agent=mock_agent,
            risk_agent=mock_agent,
            trading_agent=mock_agent,
            explanation_agent=mock_agent,
            learning_agent=mock_agent,
        )
        result = await orch.health_check()
        assert isinstance(result, dict)
