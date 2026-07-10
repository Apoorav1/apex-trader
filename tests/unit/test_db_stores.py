"""
Tests for apex.db.trade_store, position_store, nav_tracker.
Uses an in-memory SQLite database to avoid real database dependencies.
"""
from __future__ import annotations

import os
import uuid
from datetime import date, datetime
from unittest.mock import patch, AsyncMock, MagicMock

import pytest
import pytest_asyncio

# We'll patch the get_session to use in-memory SQLite
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from apex.db.models import Base
from apex.core.types import (
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    TradeExplanation,
)


# ---------------------------------------------------------------------------
# In-memory SQLite setup
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture(scope="function")
async def db_session_factory():
    """Create a fresh in-memory SQLite database for each test."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    yield factory

    await engine.dispose()


@asynccontextmanager
async def _make_get_session(factory):
    """Context manager that yields a session from the given factory."""
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ---------------------------------------------------------------------------
# TradeStore tests — mock-based to avoid model field constraints
# ---------------------------------------------------------------------------

class TestTradeStore:
    """Test TradeStore logic with mocked DB sessions."""

    def make_order(self) -> Order:
        return Order(
            ticker="AAPL",
            side=OrderSide.BUY,
            shares=100,
            order_type=OrderType.LIMIT,
            limit_price=150.0,
            status=OrderStatus.PENDING_APPROVAL,
        )

    @pytest.mark.asyncio
    async def test_save_proposed_order_calls_session_add(self):
        from apex.db.trade_store import TradeStore
        store = TradeStore()
        order = self.make_order()

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.trade_store.get_session", mock_get_session):
            await store.save_proposed_order(order)
        mock_session.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_pending_orders_empty(self):
        from apex.db.trade_store import TradeStore
        store = TradeStore()

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=mock_result)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.trade_store.get_session", mock_get_session):
            pending = await store.get_pending_orders()
        assert pending == []

    @pytest.mark.asyncio
    async def test_get_nonexistent_trade_returns_none(self):
        from apex.db.trade_store import TradeStore
        store = TradeStore()

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        # First execute: trade lookup
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.trade_store.get_session", mock_get_session):
            result = await store.get_trade_with_explanation(str(uuid.uuid4()))
        assert result is None

    @pytest.mark.asyncio
    async def test_update_order_status_calls_execute(self):
        from apex.db.trade_store import TradeStore
        store = TradeStore()

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_session.execute = AsyncMock()

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        order_id = uuid.uuid4()
        with patch("apex.db.trade_store.get_session", mock_get_session):
            await store.update_order_status(
                order_id, OrderStatus.FILLED,
                fill_price=152.5, broker_order_id="broker-123", approved_by="human"
            )
        mock_session.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_save_explanation_calls_session_add(self):
        from apex.db.trade_store import TradeStore
        store = TradeStore()

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        trade_id = uuid.uuid4()
        explanation = TradeExplanation(
            trade_id=trade_id, ticker="AAPL", action="buy", shares=100,
            price=150.0, timestamp=datetime.utcnow(),
            why_now="Strong momentum", bull_case="Bullish", bear_case="Bearish",
            expected_upside_pct=0.15, expected_downside_pct=0.08, confidence=0.75,
            composite_score=72.5, score_vs_universe_percentile=85.0,
        )
        with patch("apex.db.trade_store.get_session", mock_get_session):
            await store.save_explanation(explanation)
        mock_session.add.assert_called_once()

    def test_trade_to_dict_structure(self):
        """Test _trade_to_dict helper via a mock Trade row."""
        from apex.db.trade_store import TradeStore
        from apex.db.models import Trade as TradeModel
        store = TradeStore()

        mock_row = MagicMock(spec=TradeModel)
        mock_row.id = uuid.uuid4()
        mock_row.ticker = "AAPL"
        mock_row.action = "buy"
        mock_row.shares = 100
        mock_row.order_type = "limit"
        mock_row.limit_price = None
        mock_row.fill_price = None
        mock_row.status = "pending_approval"
        mock_row.broker_order_id = None
        mock_row.approved_by = "pending"
        mock_row.composite_score_at_trade = None
        mock_row.created_at = datetime.utcnow()
        mock_row.filled_at = None

        result = store._trade_to_dict(mock_row)
        assert "id" in result
        assert result["ticker"] == "AAPL"
        assert result["side"] == "buy"
        assert result["shares"] == 100


# ---------------------------------------------------------------------------
# PositionStore tests — mock-based
# ---------------------------------------------------------------------------

class TestPositionStore:

    def make_positions(self) -> list[Position]:
        return [
            Position(
                ticker="AAPL", shares=100, avg_entry_price=145.0,
                current_price=150.0, market_value=15_000.0,
                unrealized_pnl=500.0, unrealized_pnl_pct=0.034,
                weight=0.10, sector="technology",
            ),
            Position(
                ticker="MSFT", shares=50, avg_entry_price=300.0,
                current_price=310.0, market_value=15_500.0,
                unrealized_pnl=500.0, unrealized_pnl_pct=0.033,
                weight=0.10, sector="technology",
            ),
        ]

    def _make_mock_session(self, return_value=None):
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = return_value
        mock_result.scalars.return_value.all.return_value = [return_value] if return_value else []
        mock_session.execute = AsyncMock(return_value=mock_result)
        return mock_session

    @pytest.mark.asyncio
    async def test_empty_store_returns_defaults(self):
        from apex.db.position_store import PositionStore
        store = PositionStore()
        mock_session = self._make_mock_session(return_value=None)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.position_store.get_session", mock_get_session):
            positions, cash, nav = await store.get_latest_positions()
        assert positions == []
        assert cash == 0.0
        assert nav == 0.0

    @pytest.mark.asyncio
    async def test_upsert_positions_calls_session_add(self):
        from apex.db.position_store import PositionStore
        store = PositionStore()
        positions = self.make_positions()
        mock_session = self._make_mock_session()

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.position_store.get_session", mock_get_session):
            await store.upsert_positions(positions, cash=50_000.0, nav=80_500.0)
        mock_session.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_latest_positions_with_snapshot(self):
        from apex.db.position_store import PositionStore
        store = PositionStore()

        from apex.db.models import PortfolioSnapshot
        mock_snapshot = MagicMock(spec=PortfolioSnapshot)
        mock_snapshot.positions = [
            {"ticker": "AAPL", "shares": 100, "avg_entry_price": 145.0,
             "current_price": 150.0, "market_value": 15000.0,
             "unrealized_pnl": 500.0, "unrealized_pnl_pct": 0.034,
             "weight": 0.10, "sector": "technology"}
        ]
        mock_snapshot.cash = 50_000.0
        mock_snapshot.nav = 80_500.0

        mock_session = self._make_mock_session(return_value=mock_snapshot)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.position_store.get_session", mock_get_session):
            positions, cash, nav = await store.get_latest_positions()
        assert len(positions) == 1
        assert positions[0].ticker == "AAPL"
        assert float(cash) == 50_000.0

    @pytest.mark.asyncio
    async def test_get_position_by_ticker_found(self):
        from apex.db.position_store import PositionStore
        store = PositionStore()

        from apex.db.models import PortfolioSnapshot
        mock_snapshot = MagicMock(spec=PortfolioSnapshot)
        mock_snapshot.positions = [
            {"ticker": "AAPL", "shares": 100, "avg_entry_price": 145.0,
             "current_price": 150.0, "market_value": 15000.0,
             "unrealized_pnl": 500.0, "unrealized_pnl_pct": 0.034,
             "weight": 0.10, "sector": "technology"}
        ]
        mock_snapshot.cash = 50_000.0
        mock_snapshot.nav = 80_500.0
        mock_session = self._make_mock_session(return_value=mock_snapshot)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.position_store.get_session", mock_get_session):
            result = await store.get_position("AAPL")
        assert result is not None
        assert result.ticker == "AAPL"

    @pytest.mark.asyncio
    async def test_get_position_not_found(self):
        from apex.db.position_store import PositionStore
        store = PositionStore()

        from apex.db.models import PortfolioSnapshot
        mock_snapshot = MagicMock(spec=PortfolioSnapshot)
        mock_snapshot.positions = []
        mock_snapshot.cash = 0.0
        mock_snapshot.nav = 0.0
        mock_session = self._make_mock_session(return_value=mock_snapshot)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.position_store.get_session", mock_get_session):
            result = await store.get_position("GOOGL")
        assert result is None

    @pytest.mark.asyncio
    async def test_snapshot_history(self):
        from apex.db.position_store import PositionStore
        store = PositionStore()

        from apex.db.models import PortfolioSnapshot
        mock_row = MagicMock(spec=PortfolioSnapshot)
        mock_row.snapshot_time = datetime.utcnow()
        mock_row.nav = 80_000.0
        mock_row.cash = 50_000.0
        mock_row.positions = []

        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [mock_row]
        mock_session.execute = AsyncMock(return_value=mock_result)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.position_store.get_session", mock_get_session):
            history = await store.get_snapshot_history(limit=10)
        assert len(history) == 1
        assert "nav" in history[0]


# ---------------------------------------------------------------------------
# NAVTracker tests — mock-based
# ---------------------------------------------------------------------------

class TestNAVTracker:

    def _make_mock_session(self, scalars_result=None, scalar_one=None):
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = scalars_result or []
        mock_result.scalar_one_or_none.return_value = scalar_one
        mock_result.scalar_one.return_value = scalar_one  # for MAX query
        mock_session.execute = AsyncMock(return_value=mock_result)
        return mock_session

    @pytest.mark.asyncio
    async def test_empty_equity_curve(self):
        from apex.db.nav_tracker import NAVTracker
        tracker = NAVTracker()
        mock_session = self._make_mock_session(scalars_result=[])

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.nav_tracker.get_session", mock_get_session):
            curve = await tracker.get_equity_curve(days=30)
        assert curve == []

    @pytest.mark.asyncio
    async def test_zero_hwm_when_no_data(self):
        from apex.db.nav_tracker import NAVTracker
        tracker = NAVTracker()
        mock_session = self._make_mock_session(scalar_one=None)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.nav_tracker.get_session", mock_get_session):
            hwm = await tracker.get_high_water_mark()
        assert hwm == 0.0

    @pytest.mark.asyncio
    async def test_zero_drawdown_when_no_hwm(self):
        from apex.db.nav_tracker import NAVTracker
        tracker = NAVTracker()
        mock_session = self._make_mock_session(scalar_one=None)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.nav_tracker.get_session", mock_get_session):
            dd = await tracker.get_current_drawdown(100_000.0)
        assert dd == 0.0

    @pytest.mark.asyncio
    async def test_record_nav_adds_to_session(self):
        from apex.db.nav_tracker import NAVTracker
        tracker = NAVTracker()
        mock_session = self._make_mock_session(scalar_one=None)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.nav_tracker.get_session", mock_get_session):
            await tracker.record(
                nav=100_000.0, cash=10_000.0, n_positions=10,
                benchmark_return=0.001, regime="risk_on_bull"
            )
        # add should have been called for new record
        mock_session.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_ytd_return_zero_when_no_data(self):
        from apex.db.nav_tracker import NAVTracker
        tracker = NAVTracker()
        mock_session = self._make_mock_session(scalar_one=None)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.nav_tracker.get_session", mock_get_session):
            ytd = await tracker.get_ytd_return()
        assert ytd == 0.0

    @pytest.mark.asyncio
    async def test_performance_summary_no_data(self):
        from apex.db.nav_tracker import NAVTracker
        tracker = NAVTracker()
        mock_session = self._make_mock_session(scalars_result=[])

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.nav_tracker.get_session", mock_get_session):
            summary = await tracker.get_performance_summary()
        assert "note" in summary

    @pytest.mark.asyncio
    async def test_hwm_cached_after_first_call(self):
        from apex.db.nav_tracker import NAVTracker
        tracker = NAVTracker()
        mock_session = self._make_mock_session(scalar_one=None)

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.nav_tracker.get_session", mock_get_session):
            hwm1 = await tracker.get_high_water_mark()
            # Second call uses cache - no second DB call
            hwm2 = await tracker.get_high_water_mark()
        assert hwm1 == hwm2
        assert tracker._hwm is not None

    @pytest.mark.asyncio
    async def test_drawdown_updates_hwm(self):
        from apex.db.nav_tracker import NAVTracker
        tracker = NAVTracker()
        tracker._hwm = 100_000.0  # pre-populate cache
        mock_session = self._make_mock_session()

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.nav_tracker.get_session", mock_get_session):
            dd = await tracker.get_current_drawdown(120_000.0)
        assert dd == 0.0
        assert tracker._hwm == 120_000.0

    @pytest.mark.asyncio
    async def test_drawdown_negative_when_below_hwm(self):
        from apex.db.nav_tracker import NAVTracker
        tracker = NAVTracker()
        tracker._hwm = 100_000.0
        mock_session = self._make_mock_session()

        @asynccontextmanager
        async def mock_get_session():
            yield mock_session

        with patch("apex.db.nav_tracker.get_session", mock_get_session):
            dd = await tracker.get_current_drawdown(90_000.0)
        assert dd < 0.0
        assert abs(dd - (-0.10)) < 1e-9
