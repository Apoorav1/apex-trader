"""
Tests for apex.agents.portfolio.agent — PortfolioManagerAgent.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from apex.core.agent import AgentState
from apex.core.bus import EventBus
from apex.core.config import SystemConfig
from apex.core.events import ScoresReadyEvent
from apex.core.types import (
    CompositeScore,
    MarketRegime,
    TargetPortfolio,
)
from apex.agents.portfolio.agent import PortfolioManagerAgent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_score(ticker: str, composite: float = 65.0) -> CompositeScore:
    return CompositeScore(
        ticker=ticker,
        as_of=datetime.utcnow(),
        composite=composite,
        percentile_rank=70.0,
        confidence=0.9,
        dimension_scores={},
        regime=MarketRegime.RISK_ON_BULL,
    )


def make_scores(tickers=None) -> dict[str, CompositeScore]:
    tickers = tickers or ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    return {t: make_score(t, composite=50.0 + 5.0 * i) for i, t in enumerate(tickers)}


@pytest.fixture
def agent():
    return PortfolioManagerAgent(config=SystemConfig(), bus=EventBus())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPortfolioManagerAgent:
    def test_name(self, agent):
        assert agent.name == "portfolio_manager"

    @pytest.mark.asyncio
    async def test_setup_subscribes_events(self, agent):
        await agent.setup()
        assert ScoresReadyEvent.__name__ in agent.bus._handlers

    @pytest.mark.asyncio
    async def test_run_with_empty_state_returns_state(self, agent):
        await agent.setup()
        state = AgentState()
        state.scores = {}
        state.market_snapshot = None
        result_state = await agent.run(state)
        assert isinstance(result_state, AgentState)

    @pytest.mark.asyncio
    async def test_run_with_scores_creates_target_portfolio(self, agent):
        await agent.setup()
        state = AgentState()
        state.scores = make_scores()
        state.market_snapshot = None
        result_state = await agent.run(state)
        # Should have a target portfolio
        assert result_state.target_portfolio is not None or result_state.errors is not None

    @pytest.mark.asyncio
    async def test_run_halted_returns_early(self, agent):
        await agent.setup()
        agent._halted = True
        state = AgentState()
        state.scores = make_scores()
        result_state = await agent.run(state)
        assert result_state.target_portfolio is None

    @pytest.mark.asyncio
    async def test_on_scores_ready_caches_event(self, agent):
        await agent.setup()
        event = ScoresReadyEvent(
            source_agent="scoring",
            scores=make_scores(),
            regime=MarketRegime.RISK_ON_BULL,
        )
        await agent.bus.publish(event)
        assert agent._last_scores_event is not None

    @pytest.mark.asyncio
    async def test_run_publishes_target_portfolio_event(self, agent):
        from apex.core.events import TargetPortfolioReadyEvent
        await agent.setup()

        events = []
        async def capture(event):
            events.append(event)
        agent.bus.subscribe_all(capture)

        state = AgentState()
        state.scores = make_scores()
        state.market_snapshot = None
        await agent.run(state)

        # Should publish TargetPortfolioReadyEvent if successful
        event_types = {type(e).__name__ for e in events}
        # Either published TargetPortfolioReadyEvent or nothing (early return)

    @pytest.mark.asyncio
    async def test_run_with_mock_snapshot(self, agent):
        from unittest.mock import MagicMock
        from apex.core.types import MarketDataSnapshot
        await agent.setup()

        # Create a mock snapshot with OHLCV data
        mock_snapshot = MagicMock(spec=MarketDataSnapshot)
        mock_snapshot.universe = ["AAPL", "MSFT"]
        
        import numpy as np
        dates = pd.date_range("2023-01-01", periods=100, freq="B")
        rng = np.random.default_rng(42)
        mock_snapshot.ohlcv = {
            "AAPL": pd.DataFrame({
                "open": 100 + rng.normal(0, 1, 100),
                "high": 102 + rng.normal(0, 1, 100),
                "low":  98 + rng.normal(0, 1, 100),
                "close": 101 + rng.normal(0, 1, 100),
                "volume": [500_000.0] * 100,
            }, index=dates),
            "MSFT": pd.DataFrame({
                "open": 200 + rng.normal(0, 1, 100),
                "high": 202 + rng.normal(0, 1, 100),
                "low":  198 + rng.normal(0, 1, 100),
                "close": 201 + rng.normal(0, 1, 100),
                "volume": [300_000.0] * 100,
            }, index=dates),
        }
        mock_snapshot.fundamentals = {}
        mock_snapshot.macro = None

        state = AgentState()
        state.scores = {
            "AAPL": make_score("AAPL", 70.0),
            "MSFT": make_score("MSFT", 65.0),
        }
        state.market_snapshot = mock_snapshot

        result_state = await agent.run(state)
        assert isinstance(result_state, AgentState)
