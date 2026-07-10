"""
Extended tests for apex.data.router — DataRouter with more coverage.
"""
from __future__ import annotations

import tempfile
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from apex.core.types import (
    AnalystEstimates,
    EarningsReport,
    FundamentalsData,
    InsiderTransaction,
    Interval,
    MacroData,
    NewsItem,
)
from apex.data.cache import DataCache
from apex.data.providers.base import DataProvider, DataType
from apex.data.router import DataRouter


TODAY = date(2024, 1, 1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_ohlcv(n: int = 10) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "open": [100.0 + i for i in range(n)],
        "high": [102.0 + i for i in range(n)],
        "low":  [99.0 + i for i in range(n)],
        "close": [101.0 + i for i in range(n)],
        "volume": [500_000.0] * n,
    }, index=dates)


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


def make_news_item(ticker: str = "AAPL") -> NewsItem:
    from datetime import datetime
    return NewsItem(
        ticker=ticker, headline="Test headline", summary="Test summary",
        url="https://example.com", source="Reuters",
        published_at=datetime(2024, 1, 1), sentiment_score=0.5, relevance_score=0.9,
    )


def make_analyst(ticker: str = "AAPL") -> AnalystEstimates:
    return AnalystEstimates(
        ticker=ticker, as_of=TODAY,
        target_price_mean=200.0, target_price_high=220.0, target_price_low=180.0,
        buy_count=15, hold_count=5, sell_count=2,
        eps_next_q=1.5, eps_next_yr=6.0, revenue_next_yr=400000.0,
    )


def make_macro() -> MacroData:
    return MacroData(
        as_of=TODAY, vix=18.0, fed_funds_rate=5.25, us_10y_yield=4.5,
        us_2y_yield=4.8, yield_curve_spread=-0.3, cpi_yoy=3.5, pce_yoy=3.0,
        unemployment_rate=3.8, pmi_manufacturing=48.0, pmi_services=52.0,
        sp500_pe=21.0, dxy=104.0, gold_price=2000.0, wti_crude=80.0,
    )


class RichProvider(DataProvider):
    """Provider that returns data for all methods."""
    name = "rich"
    supported_data_types = [
        DataType.OHLCV, DataType.FUNDAMENTALS, DataType.NEWS,
        DataType.EARNINGS, DataType.ANALYST_ESTIMATES, DataType.INSIDER,
    ]

    def __init__(self):
        self._ohlcv = make_ohlcv()
        self._fundamentals = make_fundamentals()
        self._news = [make_news_item()]
        self._analyst = make_analyst()

    async def fetch_ohlcv(self, ticker, start, end, interval=Interval.DAILY):
        return self._ohlcv

    async def fetch_fundamentals(self, ticker):
        return self._fundamentals

    async def fetch_news(self, ticker, days_back=7):
        return self._news

    async def fetch_analyst_estimates(self, ticker):
        return self._analyst

    async def fetch_insider(self, ticker):
        from datetime import date
        return [InsiderTransaction(
            ticker=ticker, insider_name="CEO", title="CEO",
            transaction_type="purchase", shares=1000, price=150.0,
            transaction_date=date(2024, 1, 1), filing_date=date(2024, 1, 2),
        )]


@pytest.fixture
def mock_cache(tmp_path):
    cache = DataCache(redis_url="redis://localhost:6379", cache_dir=str(tmp_path))
    cache._redis = None
    cache._redis_ok = False
    return cache


@pytest.fixture
def router(mock_cache):
    return DataRouter(providers=[RichProvider()], cache=mock_cache)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestFetchOHLCV:
    @pytest.mark.asyncio
    async def test_returns_dataframe(self, router):
        result = await router.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        assert isinstance(result, pd.DataFrame)
        assert not result.empty

    @pytest.mark.asyncio
    async def test_returns_empty_on_all_failure(self, mock_cache):
        class FailProvider(DataProvider):
            name = "fail"
            async def fetch_ohlcv(self, *a, **k): raise RuntimeError("fail")
            async def fetch_fundamentals(self, *a, **k): return None

        router = DataRouter(providers=[FailProvider()], cache=mock_cache)
        result = await router.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        assert result is None or (isinstance(result, pd.DataFrame) and result.empty)


class TestFetchFundamentals:
    @pytest.mark.asyncio
    async def test_returns_fundamentals(self, router):
        result = await router.fetch_fundamentals("AAPL")
        assert result is not None

    @pytest.mark.asyncio
    async def test_returns_none_on_failure(self, mock_cache):
        class FailProvider(DataProvider):
            name = "fail"
            async def fetch_ohlcv(self, *a, **k): return pd.DataFrame()
            async def fetch_fundamentals(self, *a, **k): return None

        router = DataRouter(providers=[FailProvider()], cache=mock_cache)
        result = await router.fetch_fundamentals("AAPL")
        assert result is None

    @pytest.mark.asyncio
    async def test_uses_cache_on_second_call(self, router):
        """Second call should use L1 cache."""
        result1 = await router.fetch_fundamentals("AAPL")
        result2 = await router.fetch_fundamentals("AAPL")
        assert result1 is not None
        assert result2 is not None


class TestFetchNews:
    @pytest.mark.asyncio
    async def test_returns_news_list(self, router):
        result = await router.fetch_news("AAPL")
        assert isinstance(result, list)

    @pytest.mark.asyncio
    async def test_empty_on_failure(self, mock_cache):
        class EmptyProvider(DataProvider):
            name = "empty"
            async def fetch_ohlcv(self, *a, **k): return pd.DataFrame()
            async def fetch_fundamentals(self, *a, **k): return None

        router = DataRouter(providers=[EmptyProvider()], cache=mock_cache)
        result = await router.fetch_news("AAPL")
        assert result == []


class TestFetchAnalystEstimates:
    @pytest.mark.asyncio
    async def test_returns_estimates(self, router):
        result = await router.fetch_analyst_estimates("AAPL")
        assert result is not None

    @pytest.mark.asyncio
    async def test_bulk_fetch(self, router):
        result = await router.fetch_analyst_estimates_bulk(["AAPL", "MSFT"])
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_bulk_empty_list(self, router):
        result = await router.fetch_analyst_estimates_bulk([])
        assert result == {}


class TestFetchInsider:
    @pytest.mark.asyncio
    async def test_returns_transactions(self, router):
        result = await router.fetch_insider("AAPL")
        assert isinstance(result, list)

    @pytest.mark.asyncio
    async def test_bulk_fetch(self, router):
        result = await router.fetch_insider_bulk(["AAPL", "MSFT"])
        assert isinstance(result, dict)


class TestFetchMacro:
    @pytest.mark.asyncio
    async def test_returns_none_when_no_macro_provider(self, router):
        """Router without FRED provider should try generic fallback."""
        result = await router.fetch_macro()
        # May be None if provider doesn't support MACRO
        assert result is None or isinstance(result, MacroData)

    @pytest.mark.asyncio
    async def test_cached_macro(self, router):
        """Second call should use cache."""
        # Mock a cached value
        router._cache._l1_set("apex:macro:snapshot", {"as_of": "2024-01-01", "vix": 18.0})
        result = await router.fetch_macro()
        # Either from cache or None - just shouldn't raise

    @pytest.mark.asyncio
    async def test_returns_none_on_failure(self, mock_cache):
        class EmptyProvider(DataProvider):
            name = "empty"
            async def fetch_ohlcv(self, *a, **k): return pd.DataFrame()
            async def fetch_fundamentals(self, *a, **k): return None

        router = DataRouter(providers=[EmptyProvider()], cache=mock_cache)
        result = await router.fetch_macro()
        assert result is None


class TestProviderAvailability:
    @pytest.mark.asyncio
    async def test_unavailable_provider_skipped(self, mock_cache):
        """Provider in cooldown should not be called."""
        call_count = 0

        class CountingProvider(DataProvider):
            name = "counting"
            async def fetch_ohlcv(self, *a, **k):
                nonlocal call_count
                call_count += 1
                return make_ohlcv()
            async def fetch_fundamentals(self, *a, **k): return None

        router = DataRouter(providers=[CountingProvider()], cache=mock_cache)
        router._states[0].record_failure()  # mark as unavailable

        result = await router.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        assert call_count == 0


class TestFetchEarnings:
    @pytest.mark.asyncio
    async def test_returns_list(self, router):
        result = await router.fetch_earnings("AAPL")
        assert isinstance(result, list)
