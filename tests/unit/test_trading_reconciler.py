"""
Tests for apex.agents.trading.reconciler — PositionReconciler.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from apex.agents.trading.reconciler import PositionReconciler, ReconciliationResult
from apex.core.types import (
    AccountInfo,
    OrderStatus,
    Position,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_position(ticker: str, shares: int = 100) -> Position:
    return Position(
        ticker=ticker,
        shares=shares,
        avg_entry_price=150.0,
        current_price=155.0,
        market_value=shares * 155.0,
        unrealized_pnl=shares * 5.0,
        unrealized_pnl_pct=0.033,
        weight=0.10,
        sector="technology",
    )


def make_account(positions=None, nav=100_000.0, cash=20_000.0) -> AccountInfo:
    return AccountInfo(
        nav=nav,
        cash=cash,
        buying_power=cash,
        positions=positions or [],
    )


@pytest.fixture
def mock_broker():
    broker = AsyncMock()
    return broker


@pytest.fixture
def mock_position_store():
    store = AsyncMock()
    store.get_latest_positions = AsyncMock(return_value=([], 0.0, 0.0))
    store.upsert_positions = AsyncMock()
    return store


@pytest.fixture
def mock_trade_store():
    store = AsyncMock()
    store.get_pending_orders = AsyncMock(return_value=[])
    store.update_order_status = AsyncMock()
    return store


@pytest.fixture
def reconciler(mock_broker, mock_position_store, mock_trade_store):
    return PositionReconciler(
        broker=mock_broker,
        position_store=mock_position_store,
        trade_store=mock_trade_store,
    )


# ---------------------------------------------------------------------------
# ReconciliationResult dataclass
# ---------------------------------------------------------------------------

class TestReconciliationResult:
    def test_is_clean_no_discrepancies(self):
        result = ReconciliationResult(
            success=True,
            broker_nav=100_000.0,
            broker_cash=20_000.0,
            broker_positions=[],
        )
        assert result.is_clean is True

    def test_is_clean_with_missing(self):
        result = ReconciliationResult(
            success=True,
            broker_nav=100_000.0,
            broker_cash=20_000.0,
            broker_positions=[],
            missing_in_db=["AAPL"],
        )
        assert result.is_clean is False

    def test_is_clean_with_extra(self):
        result = ReconciliationResult(
            success=True,
            broker_nav=100_000.0,
            broker_cash=20_000.0,
            broker_positions=[],
            extra_in_db=["MSFT"],
        )
        assert result.is_clean is False

    def test_is_clean_with_mismatch(self):
        result = ReconciliationResult(
            success=True,
            broker_nav=100_000.0,
            broker_cash=20_000.0,
            broker_positions=[],
            quantity_mismatches=[{"ticker": "AAPL", "broker": 100, "db": 90}],
        )
        assert result.is_clean is False


# ---------------------------------------------------------------------------
# PositionReconciler
# ---------------------------------------------------------------------------

class TestPositionReconciler:
    @pytest.mark.asyncio
    async def test_reconcile_empty_positions(self, reconciler, mock_broker, mock_position_store):
        mock_broker.get_account = AsyncMock(return_value=make_account())
        result = await reconciler.reconcile()
        assert isinstance(result, ReconciliationResult)
        assert result.success is True
        assert result.is_clean is True

    @pytest.mark.asyncio
    async def test_reconcile_detects_missing_in_db(self, reconciler, mock_broker, mock_position_store):
        """Broker has AAPL but DB doesn't."""
        account = make_account(positions=[make_position("AAPL")])
        mock_broker.get_account = AsyncMock(return_value=account)
        mock_position_store.get_latest_positions = AsyncMock(return_value=([], 0.0, 0.0))

        result = await reconciler.reconcile()
        assert "AAPL" in result.missing_in_db

    @pytest.mark.asyncio
    async def test_reconcile_detects_extra_in_db(self, reconciler, mock_broker, mock_position_store):
        """DB has MSFT but broker doesn't."""
        account = make_account()  # broker has no positions
        mock_broker.get_account = AsyncMock(return_value=account)
        mock_position_store.get_latest_positions = AsyncMock(
            return_value=([make_position("MSFT")], 20_000.0, 80_000.0)
        )

        result = await reconciler.reconcile()
        assert "MSFT" in result.extra_in_db

    @pytest.mark.asyncio
    async def test_reconcile_detects_quantity_mismatch(self, reconciler, mock_broker, mock_position_store):
        """Broker has 100 AAPL but DB has 90."""
        broker_pos = make_position("AAPL", shares=100)
        db_pos = make_position("AAPL", shares=90)
        account = make_account(positions=[broker_pos])
        mock_broker.get_account = AsyncMock(return_value=account)
        mock_position_store.get_latest_positions = AsyncMock(
            return_value=([db_pos], 20_000.0, 80_000.0)
        )

        result = await reconciler.reconcile()
        assert len(result.quantity_mismatches) == 1
        assert result.quantity_mismatches[0]["ticker"] == "AAPL"

    @pytest.mark.asyncio
    async def test_reconcile_updates_db_to_match_broker(self, reconciler, mock_broker, mock_position_store):
        """After reconciliation, DB should be updated with broker positions."""
        account = make_account(positions=[make_position("AAPL")])
        mock_broker.get_account = AsyncMock(return_value=account)

        await reconciler.reconcile()
        mock_position_store.upsert_positions.assert_called()

    @pytest.mark.asyncio
    async def test_reconcile_handles_broker_failure(self, reconciler, mock_broker):
        """Broker failure should return ReconciliationResult with errors."""
        mock_broker.get_account = AsyncMock(side_effect=RuntimeError("broker down"))

        result = await reconciler.reconcile()
        assert result.success is False
        assert len(result.errors) > 0
