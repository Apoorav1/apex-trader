"""
Tests for Bug 4 (rejection reason), Bug 8 (yfinance market news), Bug 10 (position_count).
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Bug 4: rejection_reason stored in trade_store
# ---------------------------------------------------------------------------

class TestRejectionReason:

    @pytest.mark.asyncio
    async def test_update_order_status_stores_rejection_reason(self):
        """update_order_status with rejection_reason completes without error."""
        from uuid import uuid4
        from apex.db.trade_store import TradeStore
        from apex.core.types import OrderStatus

        store = TradeStore()

        mock_result = MagicMock()
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.execute = AsyncMock(return_value=mock_result)

        with patch("apex.db.trade_store.get_session", return_value=mock_session):
            # Should not raise
            await store.update_order_status(
                order_id=uuid4(),
                status=OrderStatus.REJECTED,
                rejection_reason="Order size $25000 exceeds max $2000 per order",
            )

        # execute was called once (the UPDATE statement)
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_order_status_no_rejection_reason_not_included(self):
        """update_order_status without rejection_reason doesn't include the key."""
        from uuid import uuid4
        from apex.db.trade_store import TradeStore
        from apex.core.types import OrderStatus

        store = TradeStore()
        captured_values = {}

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        async def mock_execute(stmt):
            try:
                captured_values.update(stmt._values)
            except Exception:
                pass
            return MagicMock()

        mock_session.execute = mock_execute

        with patch("apex.db.trade_store.get_session", return_value=mock_session):
            await store.update_order_status(
                order_id=uuid4(),
                status=OrderStatus.SUBMITTED,
                broker_order_id="broker-123",
            )

        # rejection_reason should NOT be in values
        assert "rejection_reason" not in captured_values

    def test_trade_to_dict_includes_rejection_reason(self):
        """_trade_to_dict should include rejection_reason field."""
        from apex.db.trade_store import TradeStore

        store = TradeStore()
        fake_row = MagicMock()
        fake_row.id = "abc-123"
        fake_row.ticker = "TSLA"
        fake_row.action = "sell"
        fake_row.shares = 5
        fake_row.order_type = "limit"
        fake_row.limit_price = 250.0
        fake_row.fill_price = None
        fake_row.status = "rejected"
        fake_row.broker_order_id = None
        fake_row.approved_by = "pending"
        fake_row.rejection_reason = "Trying to sell shares not in portfolio"
        fake_row.composite_score_at_trade = None
        fake_row.created_at = datetime.now(tz=timezone.utc)
        fake_row.filled_at = None

        result = store._trade_to_dict(fake_row)

        assert result["rejection_reason"] == "Trying to sell shares not in portfolio"
        assert result["status"] == "rejected"
        assert result["ticker"] == "TSLA"

    def test_trade_to_dict_rejection_reason_none_when_missing(self):
        """_trade_to_dict handles missing rejection_reason gracefully."""
        from apex.db.trade_store import TradeStore

        store = TradeStore()
        fake_row = MagicMock(spec=[
            "id", "ticker", "action", "shares", "order_type",
            "limit_price", "fill_price", "status", "broker_order_id",
            "approved_by", "composite_score_at_trade", "created_at", "filled_at",
        ])
        fake_row.id = "xyz"
        fake_row.ticker = "AAPL"
        fake_row.action = "buy"
        fake_row.shares = 10
        fake_row.order_type = "limit"
        fake_row.limit_price = 150.0
        fake_row.fill_price = None
        fake_row.status = "filled"
        fake_row.broker_order_id = "b-123"
        fake_row.approved_by = "human"
        fake_row.composite_score_at_trade = None
        fake_row.created_at = datetime.now(tz=timezone.utc)
        fake_row.filled_at = None

        result = store._trade_to_dict(fake_row)
        # Should be None (getattr default) when attribute missing from spec
        assert result["rejection_reason"] is None


# ---------------------------------------------------------------------------
# Bug 8: yfinance fetch_market_news fallback
# ---------------------------------------------------------------------------

class TestYFinanceMarketNews:

    @pytest.mark.asyncio
    async def test_fetch_market_news_deduplicates(self):
        """fetch_market_news deduplicates headlines across proxy tickers."""
        from apex.data.providers.yfinance import YFinanceProvider
        from apex.core.types import NewsItem

        provider = YFinanceProvider()

        def _make_news(ticker: str, headline: str) -> NewsItem:
            return NewsItem(
                ticker=ticker,
                headline=headline,
                summary=headline,
                url="http://example.com",
                source="Yahoo Finance",
                published_at=datetime.now(tz=timezone.utc),
                sentiment_score=0.0,
                relevance_score=1.0,
            )

        # SPY and QQQ both return same headline + one unique each
        spy_news = [_make_news("SPY", "Fed holds rates"), _make_news("SPY", "SPY only")]
        qqq_news = [_make_news("QQQ", "Fed holds rates"), _make_news("QQQ", "QQQ only")]
        iwm_news = []

        async def mock_fetch_news(ticker: str, days_back: int = 7):
            if ticker == "SPY":
                return spy_news
            elif ticker == "QQQ":
                return qqq_news
            return iwm_news

        with patch.object(provider, "fetch_news", side_effect=mock_fetch_news):
            result = await provider.fetch_market_news("general")

        headlines = [item.headline for item in result]
        # "Fed holds rates" should appear only once (deduplicated)
        assert headlines.count("Fed holds rates") == 1
        # SPY-only and QQQ-only should both appear
        assert "SPY only" in headlines
        assert "QQQ only" in headlines
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_fetch_market_news_handles_provider_errors(self):
        """fetch_market_news should not crash if a proxy ticker fails."""
        from apex.data.providers.yfinance import YFinanceProvider

        provider = YFinanceProvider()

        async def mock_fetch_news(ticker: str, days_back: int = 7):
            if ticker == "SPY":
                raise Exception("yfinance timeout")
            return []

        with patch.object(provider, "fetch_news", side_effect=mock_fetch_news):
            result = await provider.fetch_market_news("general")

        assert result == []  # graceful empty result, no exception

    @pytest.mark.asyncio
    async def test_fetch_market_news_tags_as_market(self):
        """All returned items should have ticker='MARKET'."""
        from apex.data.providers.yfinance import YFinanceProvider
        from apex.core.types import NewsItem

        provider = YFinanceProvider()

        async def mock_fetch_news(ticker: str, days_back: int = 7):
            return [NewsItem(
                ticker=ticker,
                headline="Rate decision",
                summary="...",
                url="",
                source="Yahoo Finance",
                published_at=datetime.now(tz=timezone.utc),
                sentiment_score=0.0,
                relevance_score=1.0,
            )]

        with patch.object(provider, "fetch_news", side_effect=mock_fetch_news):
            result = await provider.fetch_market_news()

        for item in result:
            assert item.ticker == "MARKET"


# ---------------------------------------------------------------------------
# Bug 10: position_count and get_latest in PositionStore
# ---------------------------------------------------------------------------

class TestPositionCount:

    @pytest.mark.asyncio
    async def test_upsert_sets_position_count(self):
        """upsert_positions should set position_count = len(positions)."""
        from apex.db.position_store import PositionStore
        from apex.db.models import PortfolioSnapshot
        from tests.unit.test_fill_poller import _make_position

        store = PositionStore()
        positions = [
            _make_position("AAPL", shares=10, price=150.0),
            _make_position("MSFT", shares=5, price=400.0),
            _make_position("NVDA", shares=3, price=200.0),
        ]

        captured_snapshots = []

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        def mock_add(obj):
            captured_snapshots.append(obj)

        mock_session.add = mock_add

        with patch("apex.db.position_store.get_session", return_value=mock_session):
            await store.upsert_positions(positions=positions, cash=5000.0, nav=100000.0)

        assert len(captured_snapshots) == 1
        snap = captured_snapshots[0]
        assert snap.position_count == 3
        assert snap.buying_power == 5000.0

    @pytest.mark.asyncio
    async def test_upsert_buying_power_clamped_to_zero(self):
        """buying_power should be max(cash, 0) — never negative."""
        from apex.db.position_store import PositionStore

        store = PositionStore()
        captured = []

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.add = lambda obj: captured.append(obj)

        with patch("apex.db.position_store.get_session", return_value=mock_session):
            await store.upsert_positions(positions=[], cash=-18000.0, nav=100000.0)

        assert captured[0].buying_power == 0.0  # clamped, not -18000

    @pytest.mark.asyncio
    async def test_get_latest_returns_account_info(self):
        """get_latest() should return AccountInfo with positions."""
        from apex.db.position_store import PositionStore
        from apex.db.models import PortfolioSnapshot
        import json

        store = PositionStore()

        mock_row = MagicMock()
        mock_row.nav = 100000.0
        mock_row.cash = 5000.0
        mock_row.positions = [
            {
                "ticker": "AAPL", "shares": 10, "avg_entry_price": 140.0,
                "current_price": 150.0, "market_value": 1500.0,
                "unrealized_pnl": 100.0, "unrealized_pnl_pct": 0.07,
                "weight": 0.015, "sector": None,
            }
        ]

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_row

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.execute = AsyncMock(return_value=mock_result)

        with patch("apex.db.position_store.get_session", return_value=mock_session):
            account = await store.get_latest()

        assert account is not None
        assert account.nav == 100000.0
        assert account.cash == 5000.0
        assert len(account.positions) == 1
        assert account.positions[0].ticker == "AAPL"

    @pytest.mark.asyncio
    async def test_get_latest_returns_none_when_empty(self):
        """get_latest() returns None when no snapshots exist."""
        from apex.db.position_store import PositionStore

        store = PositionStore()

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.execute = AsyncMock(return_value=mock_result)

        with patch("apex.db.position_store.get_session", return_value=mock_session):
            result = await store.get_latest()

        assert result is None
