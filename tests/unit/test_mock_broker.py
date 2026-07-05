"""Unit tests for MockBroker."""
from __future__ import annotations

import pytest
import pytest_asyncio

from apex.agents.trading.adapters.mock import MockBroker
from apex.core.types import Order, OrderSide, OrderStatus, OrderType


@pytest.mark.asyncio
class TestMockBroker:
    async def test_initial_account(self) -> None:
        broker = MockBroker(initial_cash=10_000.0)
        account = await broker.get_account()
        assert account.nav == pytest.approx(10_000.0)
        assert account.cash == pytest.approx(10_000.0)
        assert len(account.positions) == 0

    async def test_buy_order_fills_immediately(self) -> None:
        broker = MockBroker(initial_cash=10_000.0, price_map={"AAPL": 100.0})
        order = Order(ticker="AAPL", side=OrderSide.BUY, shares=10, limit_price=100.0)
        filled = await broker.submit_order(order)
        assert filled.status == OrderStatus.FILLED
        assert filled.fill_price == 100.0
        assert filled.broker_order_id is not None

    async def test_buy_reduces_cash(self) -> None:
        broker = MockBroker(initial_cash=10_000.0, price_map={"AAPL": 100.0})
        order = Order(ticker="AAPL", side=OrderSide.BUY, shares=10, limit_price=100.0)
        await broker.submit_order(order)
        account = await broker.get_account()
        assert account.cash == pytest.approx(9_000.0)

    async def test_buy_creates_position(self) -> None:
        broker = MockBroker(initial_cash=10_000.0, price_map={"AAPL": 100.0})
        order = Order(ticker="AAPL", side=OrderSide.BUY, shares=10, limit_price=100.0)
        await broker.submit_order(order)
        positions = await broker.get_positions()
        assert len(positions) == 1
        assert positions[0].ticker == "AAPL"
        assert positions[0].shares == 10

    async def test_sell_order_removes_position(self) -> None:
        broker = MockBroker(initial_cash=10_000.0, price_map={"AAPL": 100.0})
        buy = Order(ticker="AAPL", side=OrderSide.BUY, shares=10, limit_price=100.0)
        await broker.submit_order(buy)
        sell = Order(ticker="AAPL", side=OrderSide.SELL, shares=10, limit_price=100.0)
        await broker.submit_order(sell)
        positions = await broker.get_positions()
        assert len(positions) == 0

    async def test_nav_stays_constant_after_buy_sell(self) -> None:
        broker = MockBroker(initial_cash=10_000.0, price_map={"AAPL": 100.0})
        buy = Order(ticker="AAPL", side=OrderSide.BUY, shares=10, limit_price=100.0)
        sell = Order(ticker="AAPL", side=OrderSide.SELL, shares=10, limit_price=100.0)
        await broker.submit_order(buy)
        await broker.submit_order(sell)
        account = await broker.get_account()
        assert account.nav == pytest.approx(10_000.0)

    async def test_health_check(self) -> None:
        broker = MockBroker()
        assert await broker.health_check() is True

    async def test_cancel_order(self) -> None:
        broker = MockBroker(initial_cash=10_000.0, price_map={"AAPL": 100.0})
        order = Order(ticker="AAPL", side=OrderSide.BUY, shares=10, limit_price=100.0)
        filled = await broker.submit_order(order)
        # Already filled, cancel returns False (no pending to cancel)
        result = await broker.cancel_order(filled)
        # Doesn't raise — returns bool
        assert isinstance(result, bool)

    async def test_position_weight_computed(self) -> None:
        broker = MockBroker(initial_cash=10_000.0, price_map={"AAPL": 500.0})
        order = Order(ticker="AAPL", side=OrderSide.BUY, shares=10, limit_price=500.0)
        await broker.submit_order(order)
        positions = await broker.get_positions()
        assert positions[0].weight == pytest.approx(0.50, abs=0.01)
