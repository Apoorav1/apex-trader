"""
Tests for FillPoller (Bug 1 fix) and cash-constraint in _compute_orders (Bug 2 fix).
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from apex.agents.trading.fill_poller import FillPoller
from apex.core.types import (
    AccountInfo,
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)


# ---------------------------------------------------------------------------
# Type-correct helpers
# ---------------------------------------------------------------------------

def _make_fill(ticker: str = "AAPL", price: float = 150.0, shares: int = 10) -> Fill:
    return Fill(
        order_id=uuid4(),
        ticker=ticker,
        side=OrderSide.BUY,
        shares_filled=shares,
        fill_price=price,
        commission=0.0,
        slippage_bps=0.0,
        filled_at=datetime.utcnow(),
    )


def _make_position(
    ticker: str = "AAPL",
    shares: int = 100,
    price: float = 150.0,
    weight: float = 0.15,
) -> Position:
    mv = shares * price
    return Position(
        ticker=ticker,
        shares=shares,
        avg_entry_price=price * 0.93,
        current_price=price,
        market_value=mv,
        unrealized_pnl=mv * 0.07,
        unrealized_pnl_pct=0.07,
        weight=weight,
    )


def _make_account(cash: float = 10000.0, nav: float = 100000.0) -> AccountInfo:
    return AccountInfo(
        nav=nav,
        cash=cash,
        buying_power=max(cash, 0.0),
        positions=[_make_position("AAPL", shares=100, price=150.0, weight=0.15)],
    )


def _make_submitted_order_row(
    ticker: str = "AAPL",
    broker_order_id: str | None = None,
    submitted_at: str | None = None,
) -> dict:
    return {
        "id": str(uuid4()),
        "ticker": ticker,
        "action": "buy",
        "shares": 10,
        "order_type": "limit",
        "limit_price": 150.0,
        "broker_order_id": broker_order_id or str(uuid4()),
        "submitted_at": submitted_at or datetime.utcnow().isoformat(),
    }


# ---------------------------------------------------------------------------
# FillPoller unit tests  (Bug 1)
# ---------------------------------------------------------------------------

class TestFillPoller:

    @pytest.mark.asyncio
    async def test_no_submitted_orders_returns_zero(self):
        poller = FillPoller()
        broker = AsyncMock()
        bus = AsyncMock()
        with patch.object(poller, "_load_submitted_orders", AsyncMock(return_value=[])):
            result = await poller.poll(broker=broker, bus=bus)
        assert result == 0
        broker.get_fills.assert_not_called()

    @pytest.mark.asyncio
    async def test_fill_discovered_returns_one(self):
        poller = FillPoller()
        broker = AsyncMock()
        bus = AsyncMock()

        fill = _make_fill("MSFT", price=420.0, shares=5)
        broker.get_fills.return_value = [fill]
        broker.get_account.return_value = AccountInfo(
            nav=50000.0, cash=10000.0, buying_power=10000.0, positions=[]
        )

        order_row = _make_submitted_order_row("MSFT")
        with patch.object(poller, "_load_submitted_orders", AsyncMock(return_value=[order_row])):
            with patch.object(poller, "_record_fill", AsyncMock()) as mock_record:
                result = await poller.poll(broker=broker, bus=bus)

        assert result == 1
        mock_record.assert_called_once()
        bus.publish.assert_called_once()  # TradeExecutedEvent published

    @pytest.mark.asyncio
    async def test_unfilled_order_stays_submitted(self):
        poller = FillPoller()
        broker = AsyncMock()
        bus = AsyncMock()

        broker.get_fills.return_value = []
        broker.get_order_status.return_value = OrderStatus.SUBMITTED

        order_row = _make_submitted_order_row("NVDA")
        with patch.object(poller, "_load_submitted_orders", AsyncMock(return_value=[order_row])):
            with patch.object(poller, "_record_fill", AsyncMock()) as mock_record:
                with patch.object(poller, "_mark_cancelled", AsyncMock()) as mock_cancel:
                    result = await poller.poll(broker=broker, bus=bus)

        assert result == 0
        mock_record.assert_not_called()
        mock_cancel.assert_not_called()

    @pytest.mark.asyncio
    async def test_cancelled_order_marked_cancelled(self):
        poller = FillPoller()
        broker = AsyncMock()
        bus = AsyncMock()

        broker.get_fills.return_value = []
        broker.get_order_status.return_value = OrderStatus.CANCELLED

        order_row = _make_submitted_order_row("TSLA")
        with patch.object(poller, "_load_submitted_orders", AsyncMock(return_value=[order_row])):
            with patch.object(poller, "_mark_cancelled", AsyncMock()) as mock_cancel:
                result = await poller.poll(broker=broker, bus=bus)

        assert result == 0
        mock_cancel.assert_called_once()

    @pytest.mark.asyncio
    async def test_broker_error_does_not_crash_poller(self):
        """A broker error on one order should not crash the whole poll."""
        poller = FillPoller()
        broker = AsyncMock()
        bus = AsyncMock()

        broker.get_fills.side_effect = Exception("Alpaca timeout")
        order_row = _make_submitted_order_row("AAPL")

        with patch.object(poller, "_load_submitted_orders", AsyncMock(return_value=[order_row])):
            result = await poller.poll(broker=broker, bus=bus)

        assert result == 0  # should return 0, not raise

    @pytest.mark.asyncio
    async def test_multiple_orders_partial_fills(self):
        """Multiple orders: one fills, two don't."""
        poller = FillPoller()
        broker = AsyncMock()
        bus = AsyncMock()

        fill = _make_fill("AAPL", price=150.0)
        broker.get_fills.side_effect = lambda bid: (
            [fill] if bid == "broker-aapl" else []
        )
        broker.get_order_status.return_value = OrderStatus.SUBMITTED
        broker.get_account.return_value = AccountInfo(
            nav=50000.0, cash=5000.0, buying_power=5000.0, positions=[]
        )

        orders = [
            {**_make_submitted_order_row("AAPL"), "broker_order_id": "broker-aapl"},
            {**_make_submitted_order_row("GOOG"), "broker_order_id": "broker-goog"},
            {**_make_submitted_order_row("MSFT"), "broker_order_id": "broker-msft"},
        ]

        with patch.object(poller, "_load_submitted_orders", AsyncMock(return_value=orders)):
            with patch.object(poller, "_record_fill", AsyncMock()) as mock_record:
                result = await poller.poll(broker=broker, bus=bus)

        assert result == 1
        assert mock_record.call_count == 1


# ---------------------------------------------------------------------------
# Cash constraint tests (_compute_orders — Bug 2)
# ---------------------------------------------------------------------------

class TestCashConstraint:

    def _make_agent(self, cash: float = 10000.0, nav: float = 100000.0):
        from apex.agents.trading.agent import TradingAgent
        from apex.core.config import get_config
        config = get_config()
        agent = TradingAgent(config=config)
        account = _make_account(cash=cash, nav=nav)
        return agent, account

    def _make_snapshot(self, prices: dict[str, float]) -> MagicMock:
        import pandas as pd
        snapshot = MagicMock()
        snapshot.ohlcv = {
            ticker: pd.DataFrame({"close": [price]})
            for ticker, price in prices.items()
        }
        return snapshot

    def test_buys_capped_when_cash_insufficient(self):
        """When cash < total buy value, only affordable orders are placed."""
        agent, account = self._make_agent(cash=2000.0, nav=100000.0)

        target = {"MSFT": 0.05, "NVDA": 0.05, "GOOG": 0.05}
        current = {}

        snapshot = self._make_snapshot({"MSFT": 400.0, "NVDA": 200.0, "GOOG": 180.0})
        orders = agent._compute_orders(target, current, account, account.nav, snapshot)

        buy_orders = [o for o in orders if o.side == OrderSide.BUY]
        total_buy_value = sum(
            o.shares * (o.limit_price or 200.0) for o in buy_orders
        )
        min_reserve = agent.config.portfolio.min_cash * account.nav
        assert total_buy_value <= (account.cash - min_reserve + 1), (
            f"Buys ${total_buy_value:.0f} exceed spendable "
            f"${account.cash - min_reserve:.0f}"
        )

    def test_no_buys_when_cash_negative(self):
        """When cash is negative, no new buy orders should be generated."""
        agent, account = self._make_agent(cash=-18000.0, nav=100000.0)

        target = {"MSFT": 0.10, "NVDA": 0.10}
        current = {}

        snapshot = self._make_snapshot({"MSFT": 400.0, "NVDA": 200.0})
        orders = agent._compute_orders(target, current, account, account.nav, snapshot)

        buy_orders = [o for o in orders if o.side == OrderSide.BUY]
        assert len(buy_orders) == 0, (
            f"Expected 0 buys with negative cash, got {len(buy_orders)}"
        )

    def test_sells_always_go_through_regardless_of_cash(self):
        """Sells should not be blocked by negative cash."""
        agent, account = self._make_agent(cash=-5000.0, nav=100000.0)

        target = {"AAPL": 0.0}   # sell everything
        current = {"AAPL": 0.15}

        snapshot = self._make_snapshot({"AAPL": 150.0})
        orders = agent._compute_orders(target, current, account, account.nav, snapshot)

        sell_orders = [o for o in orders if o.side == OrderSide.SELL]
        assert len(sell_orders) == 1
        assert sell_orders[0].ticker == "AAPL"

    def test_sell_proceeds_fund_buys(self):
        """Proceeds from sells should enable buys that cash alone can't cover."""
        agent, account = self._make_agent(cash=500.0, nav=100000.0)

        # Sell AAPL (15% → 5%): frees ~$10k; buy MSFT (0% → 10%): costs ~$10k
        target = {"AAPL": 0.05, "MSFT": 0.10}
        current = {"AAPL": 0.15}

        snapshot = self._make_snapshot({"AAPL": 150.0, "MSFT": 400.0})
        orders = agent._compute_orders(target, current, account, account.nav, snapshot)

        sides = {o.ticker: o.side for o in orders}

        # AAPL sell must be present
        assert "AAPL" in sides
        assert sides["AAPL"] == OrderSide.SELL

        # MSFT buy should be present — funded by AAPL sale proceeds
        assert "MSFT" in sides
        assert sides["MSFT"] == OrderSide.BUY

    def test_dust_trades_filtered(self):
        """Trades below 0.5% of NAV should be skipped."""
        agent, account = self._make_agent(cash=50000.0, nav=100000.0)

        # 0.3% delta — below the 0.5% MIN_TRADE_FRACTION
        target = {"MSFT": 0.153}
        current = {"MSFT": 0.150}

        snapshot = self._make_snapshot({"MSFT": 400.0})
        orders = agent._compute_orders(target, current, account, account.nav, snapshot)

        assert len(orders) == 0, "Dust trade should be filtered out"
