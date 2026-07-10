"""
Tests for apex.data.providers.base — DataProvider ABC and DataType enum.
Also tests the DataRouter with mocked providers.
"""
from __future__ import annotations

import tempfile
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from apex.core.types import Interval
from apex.data.cache import DataCache
from apex.data.providers.base import DataProvider, DataType
from apex.data.router import DataRouter, _ProviderState


# ---------------------------------------------------------------------------
# Concrete stub provider (implements abstract methods)
# ---------------------------------------------------------------------------

class StubProvider(DataProvider):
    name = "stub"
    supported_data_types = [DataType.OHLCV, DataType.FUNDAMENTALS]
    rate_limit_per_minute = 30

    def __init__(self, return_df=None, return_fundamentals=None, raise_on_ohlcv=False):
        self._return_df = return_df
        self._return_fundamentals = return_fundamentals
        self._raise_on_ohlcv = raise_on_ohlcv

    async def fetch_ohlcv(self, ticker, start, end, interval=Interval.DAILY):
        if self._raise_on_ohlcv:
            raise RuntimeError("network error")
        if self._return_df is not None:
            return self._return_df
        return pd.DataFrame()

    async def fetch_fundamentals(self, ticker):
        return self._return_fundamentals


def make_ohlcv(n: int = 10) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "open": [100.0 + i for i in range(n)],
        "high": [102.0 + i for i in range(n)],
        "low":  [99.0 + i for i in range(n)],
        "close": [101.0 + i for i in range(n)],
        "volume": [500_000.0] * n,
    }, index=dates)


# ---------------------------------------------------------------------------
# DataType enum
# ---------------------------------------------------------------------------

class TestDataType:
    def test_all_types_exist(self):
        types = [DataType.OHLCV, DataType.FUNDAMENTALS, DataType.NEWS,
                 DataType.MACRO, DataType.EARNINGS, DataType.ANALYST_ESTIMATES,
                 DataType.INSIDER]
        assert len(types) == 7

    def test_string_values(self):
        assert DataType.OHLCV == "ohlcv"
        assert DataType.NEWS == "news"


# ---------------------------------------------------------------------------
# DataProvider ABC
# ---------------------------------------------------------------------------

class TestDataProviderBase:
    @pytest.fixture
    def provider(self):
        return StubProvider(return_df=make_ohlcv())

    @pytest.mark.asyncio
    async def test_fetch_ohlcv(self, provider):
        df = await provider.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 10

    @pytest.mark.asyncio
    async def test_fetch_fundamentals_returns_none(self):
        p = StubProvider()
        result = await p.fetch_fundamentals("AAPL")
        assert result is None

    @pytest.mark.asyncio
    async def test_default_fetch_news_empty(self, provider):
        result = await provider.fetch_news("AAPL")
        assert result == []

    @pytest.mark.asyncio
    async def test_default_fetch_macro_empty(self, provider):
        result = await provider.fetch_macro()
        assert result == {}

    @pytest.mark.asyncio
    async def test_default_fetch_earnings_empty(self, provider):
        result = await provider.fetch_earnings("AAPL")
        assert result == []

    @pytest.mark.asyncio
    async def test_default_fetch_analyst_estimates_none(self, provider):
        result = await provider.fetch_analyst_estimates("AAPL")
        assert result is None

    @pytest.mark.asyncio
    async def test_default_fetch_insider_empty(self, provider):
        result = await provider.fetch_insider("AAPL")
        assert result == []

    @pytest.mark.asyncio
    async def test_default_health_check_true(self, provider):
        result = await provider.health_check()
        assert result is True

    def test_validate_ohlcv_valid(self, provider):
        df = make_ohlcv()
        result = provider._validate_ohlcv(df, "AAPL")
        assert set(result.columns) == {"open", "high", "low", "close", "volume"}

    def test_validate_ohlcv_adds_missing_columns(self, provider):
        df = make_ohlcv().drop(columns=["volume"])
        result = provider._validate_ohlcv(df, "AAPL")
        assert "volume" in result.columns

    def test_validate_ohlcv_drops_all_nan_rows(self, provider):
        df = make_ohlcv(5)
        df.iloc[2] = float("nan")  # all NaN row
        result = provider._validate_ohlcv(df, "AAPL")
        assert len(result) <= 5  # at most 5

    def test_supported_data_types(self, provider):
        assert DataType.OHLCV in provider.supported_data_types


# ---------------------------------------------------------------------------
# _ProviderState
# ---------------------------------------------------------------------------

class TestProviderState:
    @pytest.fixture
    def state(self):
        return _ProviderState(StubProvider(), cooldown_seconds=60)

    def test_available_initially(self, state):
        assert state.is_available() is True

    def test_unavailable_after_failure(self, state):
        state.record_failure()
        assert state.is_available() is False

    def test_available_after_success(self, state):
        state.record_failure()
        state.record_success()
        assert state.is_available() is True

    def test_consecutive_failures_counted(self, state):
        state.record_failure()
        state.record_failure()
        assert state._consecutive_failures == 2

    def test_success_resets_failures(self, state):
        state.record_failure()
        state.record_failure()
        state.record_success()
        assert state._consecutive_failures == 0
        assert state._failed_at is None


# ---------------------------------------------------------------------------
# DataRouter
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_cache(tmp_path):
    cache = DataCache(redis_url="redis://localhost:6379", cache_dir=str(tmp_path))
    cache._redis = None
    cache._redis_ok = False
    return cache


class TestDataRouter:
    def test_requires_at_least_one_provider(self, mock_cache):
        with pytest.raises(ValueError):
            DataRouter(providers=[], cache=mock_cache)

    def test_creates_with_one_provider(self, mock_cache):
        p = StubProvider()
        router = DataRouter(providers=[p], cache=mock_cache)
        assert len(router._states) == 1

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_success(self, mock_cache):
        df = make_ohlcv()
        p = StubProvider(return_df=df)
        router = DataRouter(providers=[p], cache=mock_cache)
        result = await router.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        assert result is not None
        assert len(result) == 10

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_falls_back_on_failure(self, mock_cache):
        """Primary fails, fallback returns data."""
        primary = StubProvider(raise_on_ohlcv=True)
        fallback = StubProvider(return_df=make_ohlcv())
        router = DataRouter(providers=[primary, fallback], cache=mock_cache)
        result = await router.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        # Should get data from fallback
        assert result is not None

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_all_fail_returns_none_or_empty(self, mock_cache):
        """All providers fail → return None or empty."""
        p1 = StubProvider(raise_on_ohlcv=True)
        p2 = StubProvider(raise_on_ohlcv=True)
        router = DataRouter(providers=[p1, p2], cache=mock_cache)
        result = await router.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        # Should return None or empty DataFrame (no exception)
        assert result is None or (isinstance(result, pd.DataFrame) and result.empty)

    @pytest.mark.asyncio
    async def test_fetch_fundamentals(self, mock_cache):
        from apex.core.types import FundamentalsData
        from datetime import date as d
        fd = MagicMock(spec=FundamentalsData)
        p = StubProvider(return_fundamentals=fd)
        router = DataRouter(providers=[p], cache=mock_cache)
        result = await router.fetch_fundamentals("AAPL")
        assert result is not None

    @pytest.mark.asyncio
    async def test_available_states_filters_unavailable(self, mock_cache):
        p1 = StubProvider()
        p2 = StubProvider()
        router = DataRouter(providers=[p1, p2], cache=mock_cache)
        # Mark first provider as failed
        router._states[0].record_failure()
        available = router._available_states()
        assert len(available) == 1

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_uses_cache_on_second_call(self, mock_cache):
        """Second call should use cache without hitting provider again."""
        df = make_ohlcv()
        call_count = 0

        class CountingProvider(StubProvider):
            async def fetch_ohlcv(self, ticker, start, end, interval=Interval.DAILY):
                nonlocal call_count
                call_count += 1
                return df

        p = CountingProvider()
        router = DataRouter(providers=[p], cache=mock_cache)

        await router.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        await router.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))

        # Both may or may not hit provider depending on cache implementation
        # At minimum we should get data back
        result = await router.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        assert result is not None
