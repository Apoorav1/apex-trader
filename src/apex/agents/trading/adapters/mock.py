"""
MockBroker — deterministic in-memory broker for unit tests.

Fills all orders immediately at the submitted limit price (or close price).
No external API calls. Fully deterministic given same inputs.
"""
from __future__ import annotations

import uuid
from collections import defaultdict
from datetime import datetime
from typing import Any

from apex.agents.trading.adapters.base import BrokerAdapter
from apex.core.types import (
    AccountInfo,
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    Position,
)


class MockBroker(BrokerAdapter):
    """Deterministic in-memory broker. Fills orders at limit_price or close_price."""

    name = "mock"
    is_paper = True

    def __init__(
        self,
        initial_cash: float = 10_000.0,
        price_map: dict[str, float] | None = None,
    ) -> None:
        self._cash = initial_cash
        self._price_map: dict[str, float] = price_map or {}
        self._positions: dict[str, dict[str, Any]] = {}   # ticker → position data
        self._orders: dict[str, Order] = {}               # broker_order_id → Order
        self._fills: dict[str, list[Fill]] = defaultdict(list)

    def set_price(self, ticker: str, price: float) -> None:
        self._price_map[ticker] = price

    async def submit_order(self, order: Order) -> Order:
        broker_id = str(uuid.uuid4())
        fill_price = order.limit_price or self._price_map.get(order.ticker, 100.0)

        # Simulate fill
        order.broker_order_id = broker_id
        order.status = OrderStatus.FILLED
        order.fill_price = fill_price
        order.filled_at = datetime.utcnow()
        order.submitted_at = datetime.utcnow()

        # Update cash and positions
        cost = fill_price * order.shares
        if order.side == OrderSide.BUY:
            self._cash -= cost
            if order.ticker in self._positions:
                pos = self._positions[order.ticker]
                total_shares = pos["shares"] + order.shares
                pos["avg_price"] = (
                    (pos["avg_price"] * pos["shares"] + fill_price * order.shares)
                    / total_shares
                )
                pos["shares"] = total_shares
            else:
                self._positions[order.ticker] = {
                    "shares": order.shares,
                    "avg_price": fill_price,
                }
        elif order.side == OrderSide.SELL:
            self._cash += cost
            if order.ticker in self._positions:
                self._positions[order.ticker]["shares"] -= order.shares
                if self._positions[order.ticker]["shares"] <= 0:
                    del self._positions[order.ticker]

        # Record fill
        fill = Fill(
            order_id=order.id,
            ticker=order.ticker,
            side=order.side,
            shares_filled=order.shares,
            fill_price=fill_price,
            commission=0.0,
            slippage_bps=0.0,
            filled_at=datetime.utcnow(),
        )
        self._fills[broker_id].append(fill)
        self._orders[broker_id] = order

        return order

    async def cancel_order(self, order: Order) -> bool:
        if order.broker_order_id and order.broker_order_id in self._orders:
            self._orders[order.broker_order_id].status = OrderStatus.CANCELLED
            return True
        return False

    async def get_order_status(self, broker_order_id: str) -> OrderStatus:
        order = self._orders.get(broker_order_id)
        if order is None:
            return OrderStatus.ERROR
        return order.status

    async def get_positions(self) -> list[Position]:
        positions = []
        for ticker, data in self._positions.items():
            if data["shares"] <= 0:
                continue
            current_price = self._price_map.get(ticker, data["avg_price"])
            market_value = current_price * data["shares"]
            unrealized_pnl = (current_price - data["avg_price"]) * data["shares"]
            nav = self._nav()
            positions.append(
                Position(
                    ticker=ticker,
                    shares=data["shares"],
                    avg_entry_price=data["avg_price"],
                    current_price=current_price,
                    market_value=market_value,
                    unrealized_pnl=unrealized_pnl,
                    unrealized_pnl_pct=unrealized_pnl / (data["avg_price"] * data["shares"]),
                    weight=market_value / nav if nav > 0 else 0.0,
                )
            )
        return positions

    async def get_account(self) -> AccountInfo:
        positions = await self.get_positions()
        invested = sum(p.market_value for p in positions)
        nav = self._cash + invested
        return AccountInfo(
            nav=nav,
            cash=self._cash,
            buying_power=self._cash,
            positions=positions,
            as_of=datetime.utcnow(),
        )

    async def get_fills(self, broker_order_id: str) -> list[Fill]:
        return self._fills.get(broker_order_id, [])

    async def health_check(self) -> bool:
        return True

    def _nav(self) -> float:
        invested = sum(
            self._price_map.get(t, d["avg_price"]) * d["shares"]
            for t, d in self._positions.items()
        )
        return self._cash + invested
