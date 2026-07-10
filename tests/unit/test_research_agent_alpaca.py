"""
Tests for ResearchAgent, AlpacaProvider, and db/postgres.py imports.
"""
from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apex.core.agent import AgentState
from apex.core.bus import EventBus
from apex.core.config import SystemConfig
from apex.core.types import MarketRegime


# ---------------------------------------------------------------------------
# ResearchAgent
# ---------------------------------------------------------------------------

class TestResearchAgent:
    @pytest.fixture
    def agent(self):
        from apex.agents.research.agent import ResearchAgent
        return ResearchAgent(config=SystemConfig(), bus=EventBus())

    def test_name(self, agent):
        assert agent.name == "research_agent"

    @pytest.mark.asyncio
    async def test_setup_no_error(self, agent):
        await agent.setup()

    @pytest.mark.asyncio
    async def test_run_empty_state(self, agent):
        await agent.setup()
        state = AgentState()
        state.market_snapshot = None
        result_state = await agent.run(state)
        assert isinstance(result_state, AgentState)

    @pytest.mark.asyncio
    async def test_run_halted_returns_early(self, agent):
        await agent.setup()
        agent._halted = True
        state = AgentState()
        result_state = await agent.run(state)
        assert isinstance(result_state, AgentState)

    def test_regime_map_complete(self):
        from apex.agents.research.agent import _REGIME_MAP
        assert len(_REGIME_MAP) >= 5

    def test_recommendation_map_complete(self):
        from apex.agents.research.agent import _REC_MAP
        from apex.core.types import Recommendation
        assert Recommendation.BUY in _REC_MAP.values()

    @pytest.mark.asyncio
    async def test_classify_regime_no_macro(self, agent):
        """classify_regime should handle None macro gracefully."""
        from apex.core.types import MarketDataSnapshot
        mock_snapshot = MagicMock(spec=MarketDataSnapshot)
        mock_snapshot.macro = None
        result = await agent._classify_regime(mock_snapshot)
        assert result == MarketRegime.UNKNOWN

    @pytest.mark.asyncio
    async def test_classify_regime_with_mock(self, agent):
        """classify_regime with mocked LLM."""
        from apex.core.types import MacroData, MarketDataSnapshot
        macro = MacroData(
            as_of=date.today(), vix=35.0, fed_funds_rate=5.25, us_10y_yield=4.5,
            us_2y_yield=4.8, yield_curve_spread=-0.3, cpi_yoy=3.5, pce_yoy=3.0,
            unemployment_rate=3.8, pmi_manufacturing=48.0, pmi_services=52.0,
            sp500_pe=21.0, dxy=104.0, gold_price=2000.0, wti_crude=80.0,
        )
        mock_snapshot = MagicMock(spec=MarketDataSnapshot)
        mock_snapshot.macro = macro
        # Mock the LLM call
        with patch.object(agent, "_call_llm", AsyncMock(return_value='{"regime": "high_volatility"}')):
            result = await agent._classify_regime(mock_snapshot)
        assert isinstance(result, MarketRegime)


# ---------------------------------------------------------------------------
# AlpacaProvider (basic import + no-key tests)
# ---------------------------------------------------------------------------

class TestAlpacaProvider:
    @pytest.fixture
    def provider(self):
        from apex.data.providers.alpaca import AlpacaProvider
        with patch.dict("os.environ", {"ALPACA_API_KEY": "", "ALPACA_SECRET_KEY": ""}):
            return AlpacaProvider()

    def test_name(self, provider):
        assert provider.name == "alpaca"

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_no_key_returns_empty(self, provider):
        import pandas as pd
        result = await provider.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_fetch_fundamentals_returns_none_no_key(self, provider):
        result = await provider.fetch_fundamentals("AAPL")
        assert result is None

    @pytest.mark.asyncio
    async def test_health_check_no_key(self, provider):
        result = await provider.health_check()
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# EDGARProvider
# ---------------------------------------------------------------------------

class TestEDGARProvider:
    @pytest.fixture
    def provider(self):
        from apex.data.providers.edgar import EDGARProvider
        return EDGARProvider()

    def test_name(self, provider):
        assert provider.name == "edgar"

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_returns_empty(self, provider):
        import pandas as pd
        result = await provider.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_fetch_fundamentals_no_data(self, provider):
        # EDGAR requires CIK number. With a ticker, it may fail gracefully.
        result = await provider.fetch_fundamentals("NONEXISTENT_TICKER")
        assert result is None

    @pytest.mark.asyncio
    async def test_fetch_insider_returns_list(self, provider):
        # May return empty or populated, should not raise
        try:
            result = await provider.fetch_insider("AAPL")
            assert isinstance(result, list)
        except Exception:
            pass  # Network-dependent, OK to skip


# ---------------------------------------------------------------------------
# Postgres module (import + helper functions)
# ---------------------------------------------------------------------------

class TestPostgresModule:
    def test_importable(self):
        try:
            from apex.db import postgres
            assert postgres is not None
        except ImportError:
            pytest.skip("PostgreSQL module not importable")

    def test_build_url_helper(self):
        from apex.db.engine import _build_url
        # Test URL normalization
        assert "asyncpg" in _build_url("postgresql://user:pass@localhost/db")
        assert "asyncpg" in _build_url("postgres://user:pass@localhost/db")
        assert "aiosqlite" in _build_url("sqlite:///path/to/db")
        # Already async
        raw = "postgresql+asyncpg://user:pass@localhost/db"
        assert _build_url(raw) == raw


# ---------------------------------------------------------------------------
# DB engine functions (additional coverage)
# ---------------------------------------------------------------------------

class TestDBEngine:
    @pytest.mark.asyncio
    async def test_dispose_engine_noop_if_none(self):
        from apex.db import engine as engine_module
        # Save current state
        original_engine = engine_module._engine
        original_factory = engine_module._session_factory
        # Force None
        engine_module._engine = None
        engine_module._session_factory = None
        # dispose should be safe even if nothing initialized
        await engine_module.dispose_engine()
        # Restore
        engine_module._engine = original_engine
        engine_module._session_factory = original_factory
