"""Unit tests for OrderManager."""
from __future__ import annotations

from datetime import datetime

import pytest

from apex.agents.trading.order_manager import OrderManager
from apex.core.types import Fill, Order, OrderSide, OrderStatus, OrderType


def make_order(ticker: str = "AAPL", shares: int = 10, side: OrderSide = OrderSide.BUY) -> Order:
    return Order(
        ticker=ticker,
        side=side,
        shares=shares,
        order_type=OrderType.LIMIT,
        limit_price=150.0,
    )


class TestOrderManager:
    def test_register_order(self) -> None:
        mgr = OrderManager()
        order = make_order()
        result = mgr.register(order)
        assert result is True
        assert mgr.get_order(order.id) is order

    def test_duplicate_rejection(self) -> None:
        mgr = OrderManager()
        o1 = make_order("AAPL", 10)
        o2 = make_order("AAPL", 10)  # same ticker, shares, side, date → duplicate
        assert mgr.register(o1) is True
        assert mgr.register(o2) is False

    def test_different_tickers_not_duplicate(self) -> None:
        mgr = OrderManager()
        o1 = make_order("AAPL", 10)
        o2 = make_order("MSFT", 10)
        assert mgr.register(o1) is True
        assert mgr.register(o2) is True

    def test_update_status(self) -> None:
        mgr = OrderManager()
        order = make_order()
        mgr.register(order)
        mgr.update_status(order.id, OrderStatus.FILLED, fill_price=151.0)
        retrieved = mgr.get_order(order.id)
        assert retrieved is not None
        assert retrieved.status == OrderStatus.FILLED
        assert retrieved.fill_price == 151.0

    def test_record_fill(self) -> None:
        mgr = OrderManager()
        order = make_order()
        mgr.register(order)
        fill = Fill(
            order_id=order.id,
            ticker="AAPL",
            side=OrderSide.BUY,
            shares_filled=10,
            fill_price=150.50,
            commission=0.0,
            slippage_bps=3.3,
            filled_at=datetime.utcnow(),
        )
        mgr.record_fill(fill)
        fills = mgr.get_fills(order.id)
        assert len(fills) == 1
        assert fills[0].fill_price == 150.50

    def test_pending_approval_filter(self) -> None:
        mgr = OrderManager()
        o1 = make_order("AAPL")
        o2 = make_order("MSFT")
        mgr.register(o1)
        mgr.register(o2)
        o1.status = OrderStatus.PENDING_APPROVAL
        pending = mgr.pending_approval()
        assert len(pending) == 1
        assert pending[0].ticker == "AAPL"

    def test_slippage_computation_buy(self) -> None:
        mgr = OrderManager()
        order = make_order()
        order.fill_price = 150.50  # filled above mid
        slippage = mgr.compute_slippage_bps(order, mid_price_at_submission=150.0)
        assert slippage == pytest.approx(33.33, abs=1.0)

    def test_slippage_computation_sell(self) -> None:
        mgr = OrderManager()
        order = make_order(side=OrderSide.SELL)
        order.fill_price = 149.50  # filled below mid (bad for sell)
        slippage = mgr.compute_slippage_bps(order, mid_price_at_submission=150.0)
        assert slippage > 0  # positive = cost

    def test_daily_reset_clears_dedup(self) -> None:
        mgr = OrderManager()
        o1 = make_order("AAPL", 10)
        assert mgr.register(o1) is True
        o2 = make_order("AAPL", 10)
        assert mgr.register(o2) is False  # duplicate
        mgr.reset_daily()
        o3 = make_order("AAPL", 10)
        assert mgr.register(o3) is True  # after reset, allowed
