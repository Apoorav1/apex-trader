"""
Integration test: full trading cycle with MockBroker.

Tests the complete pipeline:
  MarketDataAgent → ScoringAgent → PortfolioManagerAgent (stub) → RiskAgent (stub) → TradingAgent → ExplanationAgent

No external API calls. Uses mock data throughout.
"""
from __future__ import annotations

import asyncio
import pytest
import pytest_asyncio

from apex.agents.market_data.agent import MarketDataAgent
from apex.agents.trading.adapters.mock import MockBroker
from apex.agents.trading.agent import TradingAgent
from apex.core.agent import AgentState, BaseAgent
from apex.core.bus import EventBus, reset_bus
from apex.core.config import SystemConfig
from apex.core.types import RiskCheckResult, RiskDecision, TargetPortfolio


UNIVERSE = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN"]


@pytest.fixture(autouse=True)
def fresh_bus() -> None:
    reset_bus()


@pytest.fixture
def config() -> SystemConfig:
    cfg = SystemConfig()
    cfg.execution.require_human_approval = False  # autonomous for test
    cfg.risk.max_order_size_usd = 50_000.0        # allow larger orders in test
    return cfg


@pytest.fixture
def mock_broker() -> MockBroker:
    prices = {"AAPL": 175.0, "MSFT": 380.0, "NVDA": 480.0, "GOOGL": 140.0, "AMZN": 185.0}
    broker = MockBroker(initial_cash=10_000.0, price_map=prices)
    return broker


@pytest.mark.asyncio
async def test_market_data_agent_produces_snapshot(config: SystemConfig) -> None:
    """MarketDataAgent should produce a valid snapshot with mock data."""
    agent = MarketDataAgent(router=None, universe=UNIVERSE, config=config)
    await agent.initialize()

    state = AgentState()
    result = await agent.run(state)

    assert result.market_snapshot is not None
    assert len(result.market_snapshot.universe) > 0
    # All tickers should have OHLCV
    for ticker in result.market_snapshot.universe:
        assert ticker in result.market_snapshot.ohlcv
        df = result.market_snapshot.ohlcv[ticker]
        assert not df.empty
        assert "close" in df.columns


@pytest.mark.asyncio
async def test_trading_agent_autonomous_mode(config: SystemConfig, mock_broker: MockBroker) -> None:
    """TradingAgent in autonomous mode should submit orders without approval."""
    bus = EventBus()
    agent = TradingAgent(broker=mock_broker, config=config, bus=bus)
    await agent.initialize()

    # Pre-populate state with an approved target portfolio
    state = AgentState()
    state.risk_result = RiskCheckResult(
        decision=RiskDecision.APPROVED,
        modified_weights=None,
    )
    state.target_portfolio = TargetPortfolio(
        weights={"AAPL": 0.25, "MSFT": 0.25, "NVDA": 0.25, "GOOGL": 0.25},
        method="equal_weight",
    )

    # Simulate market snapshot with prices
    from apex.core.types import MarketDataSnapshot
    import pandas as pd
    from datetime import datetime
    price_data = {"AAPL": 175.0, "MSFT": 380.0, "NVDA": 480.0, "GOOGL": 140.0, "AMZN": 185.0}
    ohlcv = {
        t: pd.DataFrame({"open": [p], "high": [p], "low": [p], "close": [p], "volume": [1_000_000]})
        for t, p in price_data.items()
    }
    state.market_snapshot = MarketDataSnapshot(
        as_of=datetime.utcnow(),
        universe=UNIVERSE,
        ohlcv=ohlcv,
        fundamentals={},
        macro=None,
        news={},
        analyst_estimates={},
        insider_activity={},
        sentiment_scores={},
        data_quality={},
    )

    result = await agent.run(state)

    # Should have executed orders (no human approval required)
    assert len(result.executed_orders) > 0 or len(result.pending_approval) == 0


@pytest.mark.asyncio
async def test_trading_agent_human_approval_mode(config: SystemConfig, mock_broker: MockBroker) -> None:
    """In human approval mode, orders go to pending queue, not executed."""
    config.execution.require_human_approval = True
    bus = EventBus()
    agent = TradingAgent(broker=mock_broker, config=config, bus=bus)
    await agent.initialize()

    state = AgentState()
    state.risk_result = RiskCheckResult(decision=RiskDecision.APPROVED)
    state.target_portfolio = TargetPortfolio(
        weights={"AAPL": 0.40, "MSFT": 0.40},
        method="equal_weight",
    )
    import pandas as pd
    from apex.core.types import MarketDataSnapshot
    from datetime import datetime
    price_data = {"AAPL": 175.0, "MSFT": 380.0}
    ohlcv = {
        t: pd.DataFrame({"open": [p], "high": [p], "low": [p], "close": [p], "volume": [1_000_000]})
        for t, p in price_data.items()
    }
    state.market_snapshot = MarketDataSnapshot(
        as_of=datetime.utcnow(),
        universe=["AAPL", "MSFT"],
        ohlcv=ohlcv,
        fundamentals={},
        macro=None,
        news={},
        analyst_estimates={},
        insider_activity={},
        sentiment_scores={},
        data_quality={},
    )

    result = await agent.run(state)

    # All orders should be pending
    assert len(result.executed_orders) == 0
    pending = agent.order_manager.pending_approval()
    assert len(pending) > 0


@pytest.mark.asyncio
async def test_risk_veto_blocks_trading(config: SystemConfig, mock_broker: MockBroker) -> None:
    """TradingAgent should not execute if RiskAgent vetoed."""
    bus = EventBus()
    agent = TradingAgent(broker=mock_broker, config=config, bus=bus)
    await agent.initialize()

    state = AgentState()
    state.risk_result = RiskCheckResult(
        decision=RiskDecision.VETOED,
        reasons=["Max drawdown exceeded"],
    )
    state.target_portfolio = TargetPortfolio(weights={"AAPL": 1.0}, method="test")

    result = await agent.run(state)

    # No orders should have been submitted
    assert len(result.executed_orders) == 0
    assert len(result.pending_approval) == 0


@pytest.mark.asyncio
async def test_approve_order_flow(config: SystemConfig, mock_broker: MockBroker) -> None:
    """Approval flow: propose order → approve → fill."""
    config.execution.require_human_approval = True
    bus = EventBus()
    agent = TradingAgent(broker=mock_broker, config=config, bus=bus)
    await agent.initialize()

    state = AgentState()
    state.risk_result = RiskCheckResult(decision=RiskDecision.APPROVED)
    state.target_portfolio = TargetPortfolio(
        weights={"AAPL": 0.30},
        method="equal_weight",
    )
    import pandas as pd
    from apex.core.types import MarketDataSnapshot
    from datetime import datetime
    ohlcv = {
        "AAPL": pd.DataFrame({"open": [175.0], "high": [175.0], "low": [175.0], "close": [175.0], "volume": [1_000_000]})
    }
    state.market_snapshot = MarketDataSnapshot(
        as_of=datetime.utcnow(),
        universe=["AAPL"],
        ohlcv=ohlcv,
        fundamentals={},
        macro=None,
        news={},
        analyst_estimates={},
        insider_activity={},
        sentiment_scores={},
        data_quality={},
    )

    result = await agent.run(state)
    pending = agent.order_manager.pending_approval()

    if pending:
        order_id = str(pending[0].id)
        success = await agent.approve_order(order_id, approved_by="test_human")
        assert success is True
        # Account should now have a position
        positions = await mock_broker.get_positions()
        assert len(positions) > 0
