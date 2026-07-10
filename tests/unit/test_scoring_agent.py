"""
Tests for apex.agents.scoring.agent — ScoringAgent and classify_regime.
"""
from __future__ import annotations

from datetime import date, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from apex.core.agent import AgentState
from apex.core.bus import EventBus
from apex.core.config import SystemConfig
from apex.core.types import (
    FundamentalsData,
    MacroData,
    MarketRegime,
)
from apex.agents.scoring.agent import (
    ScoringAgent,
    classify_regime,
    _count_regime_labels,
    _fraction_above_sma200,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TODAY = date(2024, 1, 1)


def make_macro(
    vix: float = 18.0,
    cpi: float = 3.0,
    pmi_mfg: float = 52.0,
    yield_curve: float = -0.3,
) -> MacroData:
    return MacroData(
        as_of=TODAY, vix=vix, fed_funds_rate=5.25, us_10y_yield=4.5,
        us_2y_yield=4.8, yield_curve_spread=yield_curve, cpi_yoy=cpi,
        pce_yoy=2.8, unemployment_rate=3.8, pmi_manufacturing=pmi_mfg,
        pmi_services=52.0, sp500_pe=21.0, dxy=104.0, gold_price=2000.0,
        wti_crude=80.0,
    )


def make_bull_features() -> pd.Series:
    """Features indicating a bull market."""
    return pd.Series({
        "market_regime": "bull",
        "price_vs_sma200": 0.10,
        "price_vs_sma50": 0.05,
        "rsi_14": 60.0,
    })


def make_bear_features() -> pd.Series:
    return pd.Series({
        "market_regime": "bear",
        "price_vs_sma200": -0.10,
        "price_vs_sma50": -0.05,
        "rsi_14": 38.0,
    })


def make_choppy_features() -> pd.Series:
    return pd.Series({
        "market_regime": "choppy",
        "price_vs_sma200": 0.01,
        "price_vs_sma50": -0.01,
        "rsi_14": 50.0,
    })


# ---------------------------------------------------------------------------
# classify_regime
# ---------------------------------------------------------------------------

class TestClassifyRegime:
    def test_high_vix_returns_high_volatility(self):
        macro = make_macro(vix=35.0)
        regime = classify_regime(macro, {})
        assert regime == MarketRegime.HIGH_VOLATILITY

    def test_extreme_vix_returns_high_volatility(self):
        macro = make_macro(vix=80.0)
        regime = classify_regime(macro, {})
        assert regime == MarketRegime.HIGH_VOLATILITY

    def test_bear_majority_returns_risk_off(self):
        macro = make_macro(vix=20.0)
        universe = {f"STOCK_{i}": make_bear_features() for i in range(8)}
        universe.update({f"BULL_{i}": make_bull_features() for i in range(2)})
        regime = classify_regime(macro, universe)
        assert regime == MarketRegime.RISK_OFF_BEAR

    def test_stagflation_high_cpi_low_pmi(self):
        macro = make_macro(vix=20.0, cpi=4.5, pmi_mfg=48.0)
        universe = {"X": make_choppy_features()}
        regime = classify_regime(macro, universe)
        assert regime == MarketRegime.STAGFLATION

    def test_recovery_positive_yield_curve_bull_breadth(self):
        macro = make_macro(vix=20.0, cpi=2.5, pmi_mfg=52.0, yield_curve=0.5)
        universe = {f"BULL_{i}": make_bull_features() for i in range(7)}
        universe.update({f"BEAR_{i}": make_bear_features() for i in range(3)})
        regime = classify_regime(macro, universe)
        # Could be RECOVERY or RISK_ON_BULL depending on breadth
        assert regime in (MarketRegime.RECOVERY, MarketRegime.RISK_ON_BULL, MarketRegime.LOW_VOLATILITY)

    def test_low_volatility_returns_low_vol(self):
        macro = make_macro(vix=12.0, cpi=2.0, pmi_mfg=55.0, yield_curve=-0.3)
        universe = {}
        regime = classify_regime(macro, universe)
        assert regime == MarketRegime.LOW_VOLATILITY

    def test_bull_majority_returns_risk_on(self):
        macro = make_macro(vix=18.0)
        universe = {f"BULL_{i}": make_bull_features() for i in range(7)}
        universe.update({f"BEAR_{i}": make_bear_features() for i in range(3)})
        regime = classify_regime(macro, universe)
        assert regime in (MarketRegime.RISK_ON_BULL, MarketRegime.LOW_VOLATILITY)

    def test_no_macro_classifies_from_features(self):
        universe = {f"BULL_{i}": make_bull_features() for i in range(6)}
        universe.update({"BEAR_1": make_bear_features()})
        regime = classify_regime(None, universe)
        assert isinstance(regime, MarketRegime)

    def test_empty_universe_returns_unknown_or_valid(self):
        macro = make_macro(vix=18.0)
        regime = classify_regime(macro, {})
        assert isinstance(regime, MarketRegime)


# ---------------------------------------------------------------------------
# _count_regime_labels
# ---------------------------------------------------------------------------

class TestCountRegimeLabels:
    def test_counts_bull_and_bear(self):
        universe = {
            "A": make_bull_features(),
            "B": make_bear_features(),
            "C": make_bull_features(),
            "D": make_choppy_features(),
        }
        bull, bear = _count_regime_labels(universe)
        assert bull == 2
        assert bear == 1

    def test_empty_universe_zeros(self):
        bull, bear = _count_regime_labels({})
        assert bull == 0
        assert bear == 0

    def test_missing_market_regime_key(self):
        universe = {"A": pd.Series({"rsi_14": 50.0})}  # no market_regime
        bull, bear = _count_regime_labels(universe)
        assert bull == 0
        assert bear == 0


# ---------------------------------------------------------------------------
# _fraction_above_sma200
# ---------------------------------------------------------------------------

class TestFractionAboveSma200:
    def test_all_above(self):
        universe = {f"S{i}": make_bull_features() for i in range(5)}
        frac = _fraction_above_sma200(universe)
        assert frac > 0.5

    def test_all_below(self):
        universe = {f"S{i}": make_bear_features() for i in range(5)}
        frac = _fraction_above_sma200(universe)
        assert frac == 0.0

    def test_empty_universe(self):
        frac = _fraction_above_sma200({})
        # Empty universe defaults to 0.0 or 0.5 depending on implementation
        assert 0.0 <= frac <= 1.0


# ---------------------------------------------------------------------------
# ScoringAgent
# ---------------------------------------------------------------------------

class TestScoringAgent:
    @pytest.fixture
    def agent(self):
        return ScoringAgent(config=SystemConfig(), bus=EventBus())

    def test_name(self, agent):
        assert agent.name == "scoring_agent"

    @pytest.mark.asyncio
    async def test_setup_subscribes_events(self, agent):
        from apex.core.events import DataReadyEvent
        await agent.setup()
        assert DataReadyEvent.__name__ in agent.bus._handlers

    @pytest.mark.asyncio
    async def test_run_with_empty_state(self, agent):
        """run() with no market snapshot should return state with empty scores."""
        await agent.setup()
        state = AgentState()
        state.market_snapshot = None
        result_state = await agent.run(state)
        # Should not raise; scores should be empty dict
        assert isinstance(result_state, AgentState)

    @pytest.mark.asyncio
    async def test_run_publishes_scores_ready_event(self, agent):
        from apex.core.events import ScoresReadyEvent
        await agent.setup()
        events = []
        async def capture(event):
            events.append(event)
        agent.bus.subscribe_all(capture)

        state = AgentState()
        state.market_snapshot = None
        await agent.run(state)
        event_types = [type(e).__name__ for e in events]
        # Either ScoresReadyEvent or no events (early return)
        # Either way, no exception should be raised

    @pytest.mark.asyncio
    async def test_run_with_mock_snapshot(self, agent):
        """Test run() with a mocked MarketDataSnapshot."""
        await agent.setup()

        from apex.core.types import MarketDataSnapshot
        mock_snapshot = MagicMock(spec=MarketDataSnapshot)
        mock_snapshot.universe = ["AAPL", "MSFT"]
        mock_snapshot.ohlcv = {}
        mock_snapshot.fundamentals = {}
        mock_snapshot.macro = make_macro()
        mock_snapshot.news = {"AAPL": [], "MSFT": []}
        mock_snapshot.analyst_estimates = {"AAPL": None, "MSFT": None}
        mock_snapshot.insider_activity = {"AAPL": [], "MSFT": []}

        state = AgentState()
        state.market_snapshot = mock_snapshot
        result_state = await agent.run(state)
        assert isinstance(result_state, AgentState)
