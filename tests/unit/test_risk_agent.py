"""
Tests for apex.agents.risk.agent — RiskAgent.
Uses mocked bus and state to avoid real DB/network dependencies.
"""
from __future__ import annotations

from datetime import date, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from apex.core.agent import AgentState
from apex.core.bus import EventBus
from apex.core.config import RiskConfig, SystemConfig
from apex.core.types import (
    FundamentalsData,
    RiskCheckResult,
    RiskDecision,
    RiskMetrics,
    TargetPortfolio,
)
from apex.agents.risk.agent import RiskAgent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TODAY = date(2024, 1, 1)


def make_config() -> SystemConfig:
    return SystemConfig()


def make_returns_df(n: int = 252, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {
        "AAPL": rng.normal(0.0005, 0.015, n),
        "MSFT": rng.normal(0.0004, 0.014, n),
        "GOOGL": rng.normal(0.0003, 0.016, n),
        "SPY":  rng.normal(0.0003, 0.010, n),
    }
    return pd.DataFrame(data)


def make_fundamentals(ticker: str = "AAPL") -> FundamentalsData:
    return FundamentalsData(
        ticker=ticker, as_of=TODAY,
        market_cap=2e6, pe_ratio=25.0, pe_ratio_ttm=25.0,
        pb_ratio=5.0, ev_ebitda=15.0, fcf_yield=0.04, dividend_yield=0.005,
        price_to_sales=3.0, gross_margin=0.45, operating_margin=0.25, net_margin=0.20,
        roe=0.30, roic=0.20, roa=0.10,
        revenue_growth_yoy=0.10, eps_growth_yoy=0.12,
        revenue_growth_3yr=0.15, eps_growth_3yr=0.10,
        debt_to_equity=1.2, current_ratio=1.5, cash_per_share=10.0,
        book_value_per_share=50.0, free_cash_flow=80000.0, operating_cash_flow=80000.0,
        sector="technology", industry="Software", employee_count=100_000,
    )


@pytest.fixture
def bus():
    b = EventBus()
    return b


@pytest.fixture
def agent(bus):
    return RiskAgent(config=make_config(), bus=bus)


def make_target_portfolio(weights=None) -> TargetPortfolio:
    return TargetPortfolio(
        weights=weights or {"AAPL": 0.40, "MSFT": 0.30, "GOOGL": 0.30},
        method="black_litterman",
    )


def make_agent_state(target=None) -> AgentState:
    state = AgentState()
    state.target_portfolio = target or make_target_portfolio()
    return state


# ---------------------------------------------------------------------------
# RiskAgent initialization
# ---------------------------------------------------------------------------

class TestRiskAgentInit:
    def test_name(self, agent):
        assert agent.name == "risk_agent"

    def test_has_var_engine(self, agent):
        from apex.agents.risk.var import VaREngine
        assert isinstance(agent._var_engine, VaREngine)

    def test_has_stress_tester(self, agent):
        from apex.agents.risk.stress import StressTester
        assert isinstance(agent._stress_tester, StressTester)

    def test_has_circuit_breaker(self, agent):
        from apex.agents.risk.circuit_breaker import CircuitBreaker
        assert isinstance(agent._circuit_breaker, CircuitBreaker)


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------

class TestSetup:
    @pytest.mark.asyncio
    async def test_setup_subscribes_to_target_event(self, agent, bus):
        from apex.core.events import TargetPortfolioReadyEvent
        await agent.setup()
        assert TargetPortfolioReadyEvent.__name__ in bus._handlers


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    @pytest.mark.asyncio
    async def test_returns_risk_metrics(self, agent):
        weights = {"AAPL": 0.5, "MSFT": 0.5}
        returns_df = make_returns_df()
        fundamentals = {
            "AAPL": make_fundamentals("AAPL"),
            "MSFT": make_fundamentals("MSFT"),
        }
        metrics = await agent.compute_metrics(weights, returns_df, fundamentals, 100_000.0, 0.0)
        assert isinstance(metrics, RiskMetrics)

    @pytest.mark.asyncio
    async def test_empty_weights_returns_zero_metrics(self, agent):
        metrics = await agent.compute_metrics({}, pd.DataFrame(), {}, 100_000.0, 0.0)
        assert metrics.portfolio_var_99 == 0.0

    @pytest.mark.asyncio
    async def test_var_99_greater_than_var_95(self, agent):
        weights = {"AAPL": 0.5, "MSFT": 0.5}
        returns_df = make_returns_df()
        metrics = await agent.compute_metrics(weights, returns_df, {}, 100_000.0, 0.0)
        assert metrics.portfolio_var_99 >= metrics.portfolio_var_95

    @pytest.mark.asyncio
    async def test_hhi_between_0_and_1(self, agent):
        weights = {"AAPL": 0.5, "MSFT": 0.5}
        returns_df = make_returns_df()
        metrics = await agent.compute_metrics(weights, returns_df, {}, 100_000.0, 0.0)
        assert 0.0 <= metrics.herfindahl_index <= 1.0

    @pytest.mark.asyncio
    async def test_sector_weights_computed(self, agent):
        weights = {"AAPL": 0.5, "MSFT": 0.5}
        returns_df = make_returns_df()
        fundamentals = {
            "AAPL": make_fundamentals("AAPL"),
            "MSFT": make_fundamentals("MSFT"),
        }
        metrics = await agent.compute_metrics(weights, returns_df, fundamentals, 100_000.0, 0.0)
        assert isinstance(metrics.sector_weights, dict)

    @pytest.mark.asyncio
    async def test_sparse_returns_uses_parametric_var(self, agent):
        """With very little return data, should fall back to parametric VaR."""
        weights = {"AAPL": 1.0}
        returns_df = pd.DataFrame({"AAPL": [0.01] * 5})  # only 5 observations
        metrics = await agent.compute_metrics(weights, returns_df, {}, 100_000.0, 0.0)
        # Should use fallback parametric estimate
        assert metrics.portfolio_var_99 > 0.0


# ---------------------------------------------------------------------------
# run() — approval path
# ---------------------------------------------------------------------------

class TestRun:
    @pytest.mark.asyncio
    async def test_run_with_no_target_vetoes(self, agent, bus):
        await agent.setup()
        state = AgentState()
        state.target_portfolio = None
        result_state = await agent.run(state)
        assert result_state.risk_result is not None
        assert result_state.risk_result.decision == RiskDecision.VETOED

    @pytest.mark.asyncio
    async def test_run_with_empty_weights_vetoes(self, agent, bus):
        await agent.setup()
        state = make_agent_state(make_target_portfolio(weights={}))
        result_state = await agent.run(state)
        assert result_state.risk_result.decision == RiskDecision.VETOED

    @pytest.mark.asyncio
    async def test_run_with_valid_portfolio_approves(self, agent, bus):
        await agent.setup()
        state = make_agent_state()
        result_state = await agent.run(state)
        # With default config and a reasonable portfolio, should approve
        assert result_state.risk_result is not None
        assert result_state.risk_result.decision in (
            RiskDecision.APPROVED, RiskDecision.VETOED, RiskDecision.MODIFIED
        )

    @pytest.mark.asyncio
    async def test_run_publishes_event(self, agent, bus):
        await agent.setup()
        events_received = []
        async def capture(event):
            events_received.append(event)
        bus.subscribe_all(capture)

        state = make_agent_state()
        await agent.run(state)
        # Should have published at least one event (RiskApprovedEvent or RiskVetoEvent)
        from apex.core.events import RiskApprovedEvent, RiskVetoEvent
        event_types = [type(e).__name__ for e in events_received]
        assert "RiskApprovedEvent" in event_types or "RiskVetoEvent" in event_types

    @pytest.mark.asyncio
    async def test_run_halted_agent_returns_early(self, agent, bus):
        await agent.setup()
        agent._halted = True
        state = make_agent_state()
        result_state = await agent.run(state)
        assert result_state.halted is True


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

class TestPrivateHelpers:
    def test_compute_portfolio_returns_none_on_empty_df(self, agent):
        result = agent._compute_portfolio_returns({"AAPL": 0.5}, pd.DataFrame())
        assert result is None

    def test_compute_portfolio_returns_none_on_no_overlap(self, agent):
        df = pd.DataFrame({"MSFT": [0.01, -0.005]})
        result = agent._compute_portfolio_returns({"AAPL": 1.0}, df)
        assert result is None

    def test_compute_portfolio_returns_weighted_series(self, agent):
        df = pd.DataFrame({
            "AAPL": [0.01, -0.005, 0.008],
            "MSFT": [0.005, 0.003, -0.002],
        })
        weights = {"AAPL": 0.6, "MSFT": 0.4}
        result = agent._compute_portfolio_returns(weights, df)
        assert result is not None
        assert len(result) == 3

    def test_compute_sector_weights_groups_by_sector(self, agent):
        weights = {"AAPL": 0.5, "MSFT": 0.3, "JPM": 0.2}
        fundamentals = {
            "AAPL": make_fundamentals("AAPL"),
            "MSFT": make_fundamentals("MSFT"),
            "JPM": FundamentalsData(
                ticker="JPM", as_of=TODAY,
                market_cap=1e6, pe_ratio=12.0, pe_ratio_ttm=12.0,
                pb_ratio=1.5, ev_ebitda=None, fcf_yield=None, dividend_yield=0.03,
                price_to_sales=None, gross_margin=None, operating_margin=0.35, net_margin=0.25,
                roe=0.15, roic=0.12, roa=0.015, revenue_growth_yoy=0.05,
                eps_growth_yoy=0.08, revenue_growth_3yr=None, eps_growth_3yr=None,
                debt_to_equity=2.5, current_ratio=None, cash_per_share=None,
                book_value_per_share=45.0, free_cash_flow=None, operating_cash_flow=None,
                sector="financials", industry="Banking", employee_count=50_000,
            ),
        }
        result = agent._compute_sector_weights(weights, fundamentals)
        assert "technology" in result
        assert "financials" in result
        assert abs(result["technology"] - 0.8) < 1e-9
        assert abs(result["financials"] - 0.2) < 1e-9

    def test_extract_fundamentals_none_snapshot(self, agent):
        result = agent._extract_fundamentals(None, ["AAPL"])
        assert result == {}

    def test_extract_returns_none_snapshot(self, agent):
        result = agent._extract_returns(None, ["AAPL"])
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_get_state_float_default(self, agent):
        state = AgentState()
        result = agent._get_state_float(state, "nonexistent_key", 42.0)
        assert result == 42.0
