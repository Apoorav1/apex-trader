"""
Tests for apex.data.universe — UniverseManager.
"""
from __future__ import annotations

from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from apex.data.universe import UniverseManager, _SP500_TOP100


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def manager():
    return UniverseManager(min_price=5.0, min_adv_usd=1_000_000.0, max_tickers=100)


def make_ohlcv(close: float = 50.0, volume: float = 500_000.0, n: int = 25) -> pd.DataFrame:
    """Create a minimal OHLCV DataFrame."""
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "close": [close] * n,
        "volume": [volume] * n,
        "open": [close] * n,
        "high": [close * 1.01] * n,
        "low": [close * 0.99] * n,
    }, index=dates)


# ---------------------------------------------------------------------------
# SP500_TOP100 constant
# ---------------------------------------------------------------------------

class TestSP500Top100:
    def test_no_duplicates(self):
        assert len(_SP500_TOP100) == len(set(_SP500_TOP100))

    def test_contains_mega_caps(self):
        expected = {"AAPL", "MSFT", "NVDA", "GOOGL", "AMZN"}
        assert expected.issubset(set(_SP500_TOP100))

    def test_reasonable_count(self):
        # Should have ~100 tickers
        assert 80 <= len(_SP500_TOP100) <= 120

    def test_all_strings(self):
        for ticker in _SP500_TOP100:
            assert isinstance(ticker, str)
            assert len(ticker) > 0


# ---------------------------------------------------------------------------
# get_universe
# ---------------------------------------------------------------------------

class TestGetUniverse:
    def test_sp500_type_returns_list(self, manager):
        result = manager.get_universe("sp500_top100")
        assert isinstance(result, list)
        assert len(result) > 0

    def test_returns_copy(self, manager):
        """Modifying result should not affect class variable."""
        result = manager.get_universe()
        result.append("FAKE")
        assert "FAKE" not in manager.SP500_TOP100

    def test_default_is_sp500(self, manager):
        result_default = manager.get_universe()
        result_explicit = manager.get_universe("sp500_top100")
        assert result_default == result_explicit

    def test_unknown_type_raises(self, manager):
        with pytest.raises(ValueError, match="Unknown universe_type"):
            manager.get_universe("nasdaq100")

    def test_contains_known_tickers(self, manager):
        result = manager.get_universe()
        assert "AAPL" in result
        assert "MSFT" in result


# ---------------------------------------------------------------------------
# _check_liquidity
# ---------------------------------------------------------------------------

class TestCheckLiquidity:
    def test_passes_qualifying_stock(self, manager):
        df = make_ohlcv(close=100.0, volume=100_000.0, n=25)
        # ADV = 100 * 100_000 = 10M > 1M, price = 100 > 5
        assert manager._check_liquidity("AAPL", df) is True

    def test_fails_low_price(self, manager):
        df = make_ohlcv(close=2.0, volume=1_000_000.0, n=25)
        assert manager._check_liquidity("PENNY", df) is False

    def test_fails_low_adv(self, manager):
        df = make_ohlcv(close=50.0, volume=100.0, n=25)
        # ADV = 50 * 100 = 5000 < 1_000_000
        assert manager._check_liquidity("ILLIQUID", df) is False

    def test_fails_empty_dataframe(self, manager):
        df = pd.DataFrame()
        assert manager._check_liquidity("EMPTY", df) is False

    def test_fails_none_input(self, manager):
        assert manager._check_liquidity("NONE", None) is False

    def test_price_at_minimum(self, manager):
        df = make_ohlcv(close=5.0, volume=1_000_000.0, n=25)
        # ADV = 5*1M = 5M > 1M, price=5.0 == min_price
        assert manager._check_liquidity("BORDERLINE", df) is True

    def test_uses_only_last_n_rows(self, manager):
        """Should use only the most recent liquidity_lookback_days rows."""
        n = 50
        # First 30 rows: bad price, last 20: good price
        closes = [1.0] * 30 + [100.0] * 20
        volumes = [100.0] * 30 + [100_000.0] * 20
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        df = pd.DataFrame({"close": closes, "volume": volumes,
                           "open": closes, "high": closes, "low": closes}, index=dates)
        # liquidity_lookback_days=20, so last 20 rows are used
        assert manager._check_liquidity("RECENT_GOOD", df) is True

    def test_custom_parameters(self):
        """UniverseManager with higher thresholds should be stricter."""
        strict = UniverseManager(min_price=50.0, min_adv_usd=100_000_000.0)
        df = make_ohlcv(close=30.0, volume=1_000_000.0, n=25)
        # 30 < 50 min_price
        assert strict._check_liquidity("CHEAP", df) is False


# ---------------------------------------------------------------------------
# filter_by_liquidity
# ---------------------------------------------------------------------------

class TestFilterByLiquidity:
    @pytest.mark.asyncio
    async def test_passes_liquid_tickers(self, manager):
        good_df = make_ohlcv(close=100.0, volume=100_000.0, n=25)
        mock_router = MagicMock()
        mock_router.fetch_ohlcv = AsyncMock(return_value=good_df)
        result = await manager.filter_by_liquidity(["AAPL", "MSFT"], mock_router)
        assert "AAPL" in result
        assert "MSFT" in result

    @pytest.mark.asyncio
    async def test_filters_out_illiquid(self, manager):
        bad_df = make_ohlcv(close=1.0, volume=100.0, n=25)
        mock_router = MagicMock()
        mock_router.fetch_ohlcv = AsyncMock(return_value=bad_df)
        result = await manager.filter_by_liquidity(["PENNY1", "PENNY2"], mock_router)
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_handles_router_exceptions(self, manager):
        """Tickers that fail to fetch should be excluded (not raise)."""
        mock_router = MagicMock()
        mock_router.fetch_ohlcv = AsyncMock(side_effect=Exception("network error"))
        result = await manager.filter_by_liquidity(["FAIL1", "FAIL2"], mock_router)
        assert len(result) == 0

    @pytest.mark.asyncio
    async def test_respects_max_tickers(self):
        manager_small = UniverseManager(min_price=1.0, min_adv_usd=0.0, max_tickers=3)
        good_df = make_ohlcv(close=100.0, volume=100_000.0, n=25)
        mock_router = MagicMock()
        mock_router.fetch_ohlcv = AsyncMock(return_value=good_df)
        tickers = [f"STOCK_{i}" for i in range(10)]
        result = await manager_small.filter_by_liquidity(tickers, mock_router)
        assert len(result) <= 3

    @pytest.mark.asyncio
    async def test_empty_list(self, manager):
        mock_router = MagicMock()
        result = await manager.filter_by_liquidity([], mock_router)
        assert result == []

    @pytest.mark.asyncio
    async def test_get_investable_universe_returns_list(self, manager):
        good_df = make_ohlcv(close=100.0, volume=100_000.0, n=25)
        mock_router = MagicMock()
        mock_router.fetch_ohlcv = AsyncMock(return_value=good_df)
        result = await manager.get_investable_universe(mock_router, "sp500_top100")
        assert isinstance(result, list)
        assert len(result) > 0
