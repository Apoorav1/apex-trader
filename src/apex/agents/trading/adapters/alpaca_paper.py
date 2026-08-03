"""
Alpaca Paper Trading Adapter.

Connects to Alpaca's paper trading endpoint using alpaca-py SDK.
Safety: only activates when PAPER_TRADING_ONLY=true (default).
"""
from __future__ import annotations

import os
from datetime import datetime

import structlog
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide as AlpacaOrderSide
from alpaca.trading.enums import OrderStatus as AlpacaOrderStatus
from alpaca.trading.enums import TimeInForce
from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

from apex.agents.trading.adapters.base import BrokerAdapter
from apex.core.types import (
    AccountInfo,
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)

log = structlog.get_logger(__name__)

# Map Alpaca status strings to APEX OrderStatus
_STATUS_MAP: dict[str, OrderStatus] = {
    "new": OrderStatus.ACKNOWLEDGED,
    "partially_filled": OrderStatus.PARTIALLY_FILLED,
    "filled": OrderStatus.FILLED,
    "done_for_day": OrderStatus.CANCELLED,
    "canceled": OrderStatus.CANCELLED,
    "expired": OrderStatus.EXPIRED,
    "replaced": OrderStatus.CANCELLED,
    "pending_cancel": OrderStatus.SUBMITTED,
    "pending_replace": OrderStatus.SUBMITTED,
    "accepted": OrderStatus.SUBMITTED,
    "pending_new": OrderStatus.SUBMITTED,
    "accepted_for_bidding": OrderStatus.SUBMITTED,
    "stopped": OrderStatus.ERROR,
    "rejected": OrderStatus.REJECTED,
    "suspended": OrderStatus.ERROR,
    "calculated": OrderStatus.SUBMITTED,
}


class PaperAlpacaAdapter(BrokerAdapter):
    """
    Alpaca paper trading adapter.

    Safety gates:
    1. Reads PAPER_TRADING_ONLY env var — must be 'true'
    2. Always uses paper-api.alpaca.markets base URL
    3. Hard limit on order size enforced before submission
    """

    name = "alpaca_paper"
    is_paper = True

    def __init__(
        self,
        api_key: str | None = None,
        secret_key: str | None = None,
        base_url: str | None = None,
        max_order_size_usd: float = 2_000.0,
    ) -> None:
        paper_only = os.environ.get("PAPER_TRADING_ONLY", "true").lower()
        if paper_only != "true":
            raise RuntimeError(
                "PaperAlpacaAdapter requires PAPER_TRADING_ONLY=true environment variable."
            )

        self._api_key = api_key or os.environ.get("ALPACA_API_KEY", "")
        self._secret_key = secret_key or os.environ.get("ALPACA_SECRET_KEY", "")
        self._base_url = base_url or os.environ.get(
            "ALPACA_BASE_URL", "https://paper-api.alpaca.markets"
        )
        self._max_order_size_usd = max_order_size_usd

        if not self._api_key or not self._secret_key:
            raise ValueError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set.")

        self._client = TradingClient(
            api_key=self._api_key,
            secret_key=self._secret_key,
            paper=True,
        )
        log.info("alpaca_paper.initialized", base_url=self._base_url)

    async def submit_order(self, order: Order) -> Order:
        """Submit order to Alpaca paper trading. Returns updated Order."""
        # Safety: enforce max order size
        notional = order.notional_value
        if notional and notional > self._max_order_size_usd:
            reason = (
                f"Order size ${notional:,.0f} exceeds max "
                f"${self._max_order_size_usd:,.0f} per order"
            )
            log.warning(
                "alpaca_paper.order_too_large",
                ticker=order.ticker,
                notional=notional,
                max_allowed=self._max_order_size_usd,
                reason=reason,
            )
            order.status = OrderStatus.REJECTED
            order.metadata["rejection_reason"] = reason
            return order

        try:
            alpaca_side = (
                AlpacaOrderSide.BUY
                if order.side == OrderSide.BUY
                else AlpacaOrderSide.SELL
            )

            if order.order_type == OrderType.MARKET or order.limit_price is None:
                req = MarketOrderRequest(
                    symbol=order.ticker,
                    qty=order.shares,
                    side=alpaca_side,
                    time_in_force=TimeInForce.DAY,
                )
            else:
                req = LimitOrderRequest(
                    symbol=order.ticker,
                    qty=order.shares,
                    side=alpaca_side,
                    time_in_force=TimeInForce.DAY,
                    limit_price=round(order.limit_price, 2),
                )

            alpaca_order = self._client.submit_order(req)

            order.broker_order_id = str(alpaca_order.id)
            order.status = _STATUS_MAP.get(
                str(alpaca_order.status.value), OrderStatus.SUBMITTED
            )
            order.submitted_at = datetime.utcnow()

            if alpaca_order.filled_at:
                order.filled_at = alpaca_order.filled_at
            if alpaca_order.filled_avg_price:
                order.fill_price = float(alpaca_order.filled_avg_price)
                order.status = OrderStatus.FILLED

            log.info(
                "alpaca_paper.order_submitted",
                ticker=order.ticker,
                side=order.side.value,
                shares=order.shares,
                broker_order_id=order.broker_order_id,
                status=order.status.value,
            )

        except Exception as exc:
            reason = str(exc)
            log.error("alpaca_paper.submit_error", error=reason, ticker=order.ticker)
            order.status = OrderStatus.ERROR
            order.metadata["error"] = reason
            order.metadata["rejection_reason"] = reason

        return order

    async def cancel_order(self, order: Order) -> bool:
        if not order.broker_order_id:
            return False
        try:
            self._client.cancel_order_by_id(order.broker_order_id)
            return True
        except Exception as exc:
            log.error("alpaca_paper.cancel_error", error=str(exc))
            return False

    async def get_order_status(self, broker_order_id: str) -> OrderStatus:
        try:
            alpaca_order = self._client.get_order_by_id(broker_order_id)
            return _STATUS_MAP.get(
                str(alpaca_order.status.value), OrderStatus.SUBMITTED
            )
        except Exception:
            return OrderStatus.ERROR

    async def get_positions(self) -> list[Position]:
        try:
            alpaca_positions = self._client.get_all_positions()
            account = self._client.get_account()
            nav = float(account.portfolio_value)

            positions = []
            for p in alpaca_positions:
                market_value = float(p.market_value)
                positions.append(
                    Position(
                        ticker=p.symbol,
                        shares=int(p.qty),
                        avg_entry_price=float(p.avg_entry_price),
                        current_price=float(p.current_price),
                        market_value=market_value,
                        unrealized_pnl=float(p.unrealized_pl),
                        unrealized_pnl_pct=float(p.unrealized_plpc),
                        weight=market_value / nav if nav > 0 else 0.0,
                    )
                )
            return positions
        except Exception as exc:
            log.error("alpaca_paper.get_positions_error", error=str(exc))
            return []

    async def get_account(self) -> AccountInfo:
        try:
            acct = self._client.get_account()
            positions = await self.get_positions()
            return AccountInfo(
                nav=float(acct.portfolio_value),
                cash=float(acct.cash),
                buying_power=float(acct.buying_power),
                positions=positions,
                as_of=datetime.utcnow(),
            )
        except Exception as exc:
            log.error("alpaca_paper.get_account_error", error=str(exc))
            return AccountInfo(nav=0.0, cash=0.0, buying_power=0.0)

    async def get_fills(self, broker_order_id: str) -> list[Fill]:
        try:
            alpaca_order = self._client.get_order_by_id(broker_order_id)
            if alpaca_order.filled_avg_price and alpaca_order.filled_qty:
                from uuid import UUID
                return [
                    Fill(
                        order_id=UUID(int=0),  # approximate — no local order_id here
                        ticker=alpaca_order.symbol,
                        side=OrderSide.BUY if str(alpaca_order.side.value) == "buy" else OrderSide.SELL,
                        shares_filled=int(float(alpaca_order.filled_qty)),
                        fill_price=float(alpaca_order.filled_avg_price),
                        commission=0.0,
                        slippage_bps=0.0,
                        filled_at=alpaca_order.filled_at or datetime.utcnow(),
                    )
                ]
        except Exception:
            pass
        return []

    async def health_check(self) -> bool:
        try:
            acct = self._client.get_account()
            return acct is not None
        except Exception:
            return False
