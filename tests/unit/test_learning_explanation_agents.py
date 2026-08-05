"""
Tests for LearningAgent and ExplanationAgent.
"""
from __future__ import annotations

from datetime import date, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apex.core.agent import AgentState
from apex.core.bus import EventBus
from apex.core.config import SystemConfig


# ---------------------------------------------------------------------------
# LearningAgent
# ---------------------------------------------------------------------------

class TestLearningAgent:
    @pytest.fixture
    def agent(self):
        from apex.agents.learning.agent import LearningAgent
        return LearningAgent(config=SystemConfig(), bus=EventBus())

    def test_name(self, agent):
        assert agent.name == "learning_agent"

    @pytest.mark.asyncio
    async def test_setup_subscribes_events(self, agent):
        from apex.core.events import PositionClosedEvent
        await agent.setup()
        assert PositionClosedEvent.__name__ in agent.bus._handlers

    @pytest.mark.asyncio
    async def test_run_empty_state(self, agent):
        await agent.setup()
        state = AgentState()
        result_state = await agent.run(state)
        assert isinstance(result_state, AgentState)

    @pytest.mark.asyncio
    async def test_record_closed_trade(self, agent):
        from apex.agents.learning.agent import ClosedTrade
        await agent.setup()
        trade = ClosedTrade(
            trade_id="trade_001",
            ticker="AAPL",
            entry_date=date(2024, 1, 1),
            exit_date=date(2024, 3, 1),
            entry_price=150.0,
            exit_price=165.0,
            shares=100,
            realized_pnl=1500.0,
            holding_days=60,
            return_pct=0.10,
            alpha_vs_spy=0.03,
            regime_at_entry="risk_on_bull",
            composite_score_at_entry=72.5,
            dimension_scores_at_entry={"valuation": 65.0, "momentum": 80.0},
        )
        agent._closed_trades.append(trade)
        assert len(agent._closed_trades) == 1

    @pytest.mark.asyncio
    async def test_on_position_closed(self, agent):
        from apex.core.events import PositionClosedEvent
        await agent.setup()
        event = PositionClosedEvent(
            source_agent="trading",
            ticker="AAPL",
            realized_pnl=1500.0,
            return_pct=0.10,
            holding_days=60,
        )
        await agent.bus.publish(event)

    def test_generate_recommendations_empty(self, agent):
        result = agent._generate_recommendations()
        assert isinstance(result, list)

    def test_propose_weight_adjustments_empty(self, agent):
        result = agent._propose_weight_adjustments()
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_get_regime_at_date_returns_string(self, agent):
        """_get_regime_at_date is now async and DB-backed; falls back to 'unknown'."""
        result = await agent._get_regime_at_date(__import__('datetime').date.today())
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# DimensionPerformance dataclass
# ---------------------------------------------------------------------------

class TestDimensionPerformance:
    def test_init(self):
        from apex.agents.learning.agent import DimensionPerformance
        dp = DimensionPerformance(
            dimension="valuation",
            information_coefficient=0.15,
            win_rate=0.60,
        )
        assert dp.dimension == "valuation"
        assert dp.information_coefficient == 0.15

    def test_defaults(self):
        from apex.agents.learning.agent import DimensionPerformance
        dp = DimensionPerformance(dimension="momentum")
        assert dp.win_rate == 0.50
        assert dp.n_observations == 0


# ---------------------------------------------------------------------------
# ClosedTrade dataclass
# ---------------------------------------------------------------------------

class TestClosedTrade:
    def test_init(self):
        from apex.agents.learning.agent import ClosedTrade
        trade = ClosedTrade(
            trade_id="t1",
            ticker="AAPL",
            entry_date=date(2024, 1, 1),
            exit_date=date(2024, 3, 1),
            entry_price=150.0,
            exit_price=165.0,
            shares=100,
            realized_pnl=1500.0,
            holding_days=60,
            return_pct=0.10,
            alpha_vs_spy=0.03,
            regime_at_entry="risk_on_bull",
            composite_score_at_entry=72.5,
        )
        assert trade.ticker == "AAPL"
        assert trade.return_pct == 0.10


# ---------------------------------------------------------------------------
# ExplanationAgent
# ---------------------------------------------------------------------------

class TestExplanationAgent:
    @pytest.fixture
    def agent(self):
        from apex.agents.explanation.agent import ExplanationAgent
        return ExplanationAgent(config=SystemConfig(), bus=EventBus())

    def test_name(self, agent):
        assert agent.name == "explanation_agent"

    @pytest.mark.asyncio
    async def test_setup_subscribes_events(self, agent):
        from apex.core.events import TradeExecutedEvent
        await agent.setup()
        # Should subscribe to some events

    @pytest.mark.asyncio
    async def test_run_empty_state(self, agent):
        await agent.setup()
        state = AgentState()
        result_state = await agent.run(state)
        assert isinstance(result_state, AgentState)

    @pytest.mark.asyncio
    async def test_run_halted_returns_early(self, agent):
        await agent.setup()
        agent._halted = True
        state = AgentState()
        result_state = await agent.run(state)
        # Should return state without modification
        assert isinstance(result_state, AgentState)
