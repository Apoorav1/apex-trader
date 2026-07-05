"""Unit tests for core domain types."""
from __future__ import annotations

from datetime import datetime
from uuid import uuid4

import pytest

from apex.core.types import (
    AccountInfo,
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    Quote,
)


class TestQuote:
    def test_mid_price(self) -> None:
        q = Quote(ticker="AAPL", bid=150.0, ask=150.10, last=150.05, volume=1000, timestamp=datetime.utcnow())
        assert q.mid == pytest.approx(150.05)

    def test_spread_bps(self) -> None:
        q = Quote(ticker="AAPL", bid=150.0, ask=150.15, last=150.07, volume=1000, timestamp=datetime.utcnow())
        assert q.spread_bps == pytest.approx(10.0, abs=0.5)

    def test_zero_mid_no_division_error(self) -> None:
        q = Quote(ticker="TEST", bid=0.0, ask=0.0, last=0.0, volume=0, timestamp=datetime.utcnow())
        assert q.spread_bps == 0.0


class TestOrder:
    def test_order_is_terminal_filled(self) -> None:
        o = Order(ticker="AAPL", side=OrderSide.BUY, shares=10, status=OrderStatus.FILLED)
        assert o.is_terminal is True

    def test_order_is_terminal_proposed(self) -> None:
        o = Order(ticker="AAPL", side=OrderSide.BUY, shares=10, status=OrderStatus.PROPOSED)
        assert o.is_terminal is False

    def test_order_notional_value(self) -> None:
        o = Order(ticker="AAPL", side=OrderSide.BUY, shares=10, limit_price=150.0)
        assert o.notional_value == pytest.approx(1500.0)

    def test_order_notional_none_when_no_price(self) -> None:
        o = Order(ticker="AAPL", side=OrderSide.BUY, shares=10)
        assert o.notional_value is None

    def test_order_unique_ids(self) -> None:
        o1 = Order(ticker="AAPL", side=OrderSide.BUY, shares=10)
        o2 = Order(ticker="AAPL", side=OrderSide.BUY, shares=10)
        assert o1.id != o2.id


class TestAccountInfo:
    def _make_position(self, ticker: str, value: float) -> Position:
        return Position(
            ticker=ticker,
            shares=100,
            avg_entry_price=value / 100,
            current_price=value / 100,
            market_value=value,
            unrealized_pnl=0.0,
            unrealized_pnl_pct=0.0,
            weight=0.0,
        )

    def test_invested_sum(self) -> None:
        positions = [self._make_position("AAPL", 5000.0), self._make_position("MSFT", 3000.0)]
        acct = AccountInfo(nav=10000.0, cash=2000.0, buying_power=2000.0, positions=positions)
        assert acct.invested == pytest.approx(8000.0)

    def test_cash_weight(self) -> None:
        positions = [self._make_position("AAPL", 8000.0)]
        acct = AccountInfo(nav=10000.0, cash=2000.0, buying_power=2000.0, positions=positions)
        assert acct.cash_weight == pytest.approx(0.20)

    def test_cash_weight_zero_nav(self) -> None:
        acct = AccountInfo(nav=0.0, cash=0.0, buying_power=0.0)
        assert acct.cash_weight == 1.0
