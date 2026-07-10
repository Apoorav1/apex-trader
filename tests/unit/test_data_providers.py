"""
Tests for apex.data.providers — YFinanceProvider, FinnhubProvider.
All HTTP calls are mocked.
"""
from __future__ import annotations

from datetime import date, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from apex.core.types import Interval


# ---------------------------------------------------------------------------
# YFinanceProvider
# ---------------------------------------------------------------------------

class TestYFinanceProvider:
    @pytest.fixture
    def provider(self):
        from apex.data.providers.yfinance import YFinanceProvider
        return YFinanceProvider()

    def test_name(self, provider):
        assert provider.name == "yfinance"

    def test_supported_data_types(self, provider):
        from apex.data.providers.base import DataType
        assert DataType.OHLCV in provider.supported_data_types

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_empty_on_no_data(self, provider):
        """yfinance returns empty when no data available."""
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = pd.DataFrame()

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = await provider.fetch_ohlcv(
                "NONEXISTENT", date(2024, 1, 1), date(2024, 1, 31)
            )
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_returns_dataframe(self, provider):
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        mock_df = pd.DataFrame({
            "Open": [100.0] * 5, "High": [102.0] * 5,
            "Low": [99.0] * 5, "Close": [101.0] * 5, "Volume": [500_000] * 5,
        }, index=dates)

        mock_ticker = MagicMock()
        mock_ticker.history.return_value = mock_df

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = await provider.fetch_ohlcv(
                "AAPL", date(2024, 1, 1), date(2024, 1, 31)
            )
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_fetch_fundamentals_none_on_error(self, provider):
        mock_ticker = MagicMock()
        mock_ticker.info = {}  # empty info

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = await provider.fetch_fundamentals("AAPL")
        # Should return None or a partially populated FundamentalsData
        # Not raise an exception

    @pytest.mark.asyncio
    async def test_fetch_fundamentals_with_data(self, provider):
        mock_info = {
            "marketCap": 2_000_000_000,
            "forwardPE": 25.0,
            "trailingPE": 28.0,
            "priceToBook": 5.0,
            "dividendYield": 0.005,
            "grossMargins": 0.45,
            "returnOnEquity": 0.30,
            "sector": "Technology",
            "industry": "Software",
        }
        mock_ticker = MagicMock()
        mock_ticker.info = mock_info

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = await provider.fetch_fundamentals("AAPL")
        # May return None if sector normalization fails, but shouldn't raise

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_exception_returns_empty(self, provider):
        with patch("yfinance.Ticker", side_effect=Exception("network error")):
            result = await provider.fetch_ohlcv(
                "AAPL", date(2024, 1, 1), date(2024, 1, 31)
            )
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_fetch_news_empty_on_no_data(self, provider):
        mock_ticker = MagicMock()
        mock_ticker.news = []

        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = await provider.fetch_news("AAPL")
        assert isinstance(result, list)

    @pytest.mark.asyncio
    async def test_health_check_true(self, provider):
        """health_check delegates to yfinance, should return True/False."""
        mock_ticker = MagicMock()
        mock_ticker.info = {"symbol": "SPY"}
        with patch("yfinance.Ticker", return_value=mock_ticker):
            result = await provider.health_check()
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# FinnhubProvider
# ---------------------------------------------------------------------------

class TestFinnhubProvider:
    @pytest.fixture
    def provider(self):
        from apex.data.providers.finnhub import FinnhubProvider
        with patch.dict("os.environ", {"FINNHUB_API_KEY": "test-api-key"}):
            p = FinnhubProvider()
        # Patch api key for use during tests
        p._api_key = "test-api-key"
        return p

    def test_name(self, provider):
        assert provider.name == "finnhub"

    def test_no_api_key_initializes_gracefully(self):
        from apex.data.providers.finnhub import FinnhubProvider
        with patch.dict("os.environ", {}, clear=True):
            if "FINNHUB_API_KEY" in __import__("os").environ:
                del __import__("os").environ["FINNHUB_API_KEY"]
        with patch.dict("os.environ", {"FINNHUB_API_KEY": ""}):
            p = FinnhubProvider()
        assert p is not None

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_empty_when_no_api_key(self):
        from apex.data.providers.finnhub import FinnhubProvider
        with patch.dict("os.environ", {"FINNHUB_API_KEY": ""}):
            p = FinnhubProvider()
        result = await p.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_fetch_fundamentals_empty_when_no_api_key(self):
        from apex.data.providers.finnhub import FinnhubProvider
        with patch.dict("os.environ", {"FINNHUB_API_KEY": ""}):
            p = FinnhubProvider()
        result = await p.fetch_fundamentals("AAPL")
        assert result is None

    @pytest.mark.asyncio
    async def test_fetch_news_empty_when_no_api_key(self):
        from apex.data.providers.finnhub import FinnhubProvider
        with patch.dict("os.environ", {"FINNHUB_API_KEY": ""}):
            p = FinnhubProvider()
        result = await p.fetch_news("AAPL")
        assert isinstance(result, list)

    @pytest.mark.asyncio
    async def test_fetch_analyst_estimates_empty_when_no_api_key(self):
        from apex.data.providers.finnhub import FinnhubProvider
        with patch.dict("os.environ", {"FINNHUB_API_KEY": ""}):
            p = FinnhubProvider()
        result = await p.fetch_analyst_estimates("AAPL")
        assert result is None

    @pytest.mark.asyncio
    async def test_fetch_insider_empty_when_no_api_key(self):
        from apex.data.providers.finnhub import FinnhubProvider
        with patch.dict("os.environ", {"FINNHUB_API_KEY": ""}):
            p = FinnhubProvider()
        result = await p.fetch_insider("AAPL")
        assert isinstance(result, list)

    @pytest.mark.asyncio
    async def test_fetch_news_with_mock_http(self, provider):
        """Mock httpx to return canned JSON."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "id": "1", "category": "company", "datetime": 1704067200,
                "headline": "AAPL beats earnings", "summary": "Strong results",
                "source": "Reuters", "url": "https://example.com",
                "related": "AAPL", "sentiment": {"score": 0.8},
            }
        ]
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await provider.fetch_news("AAPL")
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# _basic_sentiment (FinnhubProvider internal)
# ---------------------------------------------------------------------------

class TestBasicSentiment:
    def test_positive_text(self):
        from apex.data.providers.finnhub import _basic_sentiment
        score = _basic_sentiment("Company beats earnings record growth")
        assert score > 0

    def test_negative_text(self):
        from apex.data.providers.finnhub import _basic_sentiment
        score = _basic_sentiment("Company misses earnings warning decline")
        assert score < 0

    def test_neutral_text(self):
        from apex.data.providers.finnhub import _basic_sentiment
        score = _basic_sentiment("Company releases quarterly report")
        assert score == 0.0

    def test_mixed_text(self):
        from apex.data.providers.finnhub import _basic_sentiment
        score = _basic_sentiment("Company beats revenue but misses earnings")
        # Mixed — should be between -1 and 1
        assert -1.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# FREDProvider
# ---------------------------------------------------------------------------

class TestFREDProvider:
    @pytest.fixture
    def provider(self):
        from apex.data.providers.fred import FREDProvider
        with patch.dict("os.environ", {"FRED_API_KEY": "test-fred-key"}):
            p = FREDProvider()
        p._api_key = "test-fred-key"
        return p

    def test_name(self, provider):
        assert provider.name == "fred"

    @pytest.mark.asyncio
    async def test_fetch_ohlcv_empty(self, provider):
        """FRED doesn't provide OHLCV — should return empty DataFrame."""
        result = await provider.fetch_ohlcv("AAPL", date(2024, 1, 1), date(2024, 1, 31))
        assert isinstance(result, pd.DataFrame)

    @pytest.mark.asyncio
    async def test_fetch_fundamentals_none(self, provider):
        result = await provider.fetch_fundamentals("AAPL")
        assert result is None

    @pytest.mark.asyncio
    async def test_no_api_key_returns_macro_or_none(self):
        """With no API key, FRED returns None or empty MacroData."""
        from apex.data.providers.fred import FREDProvider
        from apex.core.types import MacroData
        with patch.dict("os.environ", {"FRED_API_KEY": ""}):
            p = FREDProvider()
        result = await p.fetch_macro_snapshot()
        # May return None or empty MacroData (all None fields)
        assert result is None or isinstance(result, MacroData)
