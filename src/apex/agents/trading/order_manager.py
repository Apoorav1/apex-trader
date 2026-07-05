"""
Order Manager — tracks the lifecycle of all orders.

Responsibilities:
- Deduplication (prevent double submission on retry)
- Fill reconciliation
- Slippage tracking
- Audit trail
- Position reconciliation with broker
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime
from typing import Any
from uuid import UUID

import structlog

from apex.core.types import Fill, Order, OrderSide, OrderStatus

log = structlog.get_logger(__name__)


class OrderManager:
    """
    Manages the complete lifecycle of orders.

    All orders pass through here before and after broker submission.
    Maintains an in-memory registry that is also persisted to the audit log.
    """

    def __init__(self) -> None:
        self._orders: dict[UUID, Order] = {}
        self._fills: dict[UUID, list[Fill]] = defaultdict(list)
        self._dedup_keys: set[str] = set()    # prevent double submission

    def register(self, order: Order) -> bool:
        """
        Register an order for tracking. Returns False if duplicate.
        Dedup key: f"{ticker}_{side}_{shares}_{date}"
        """
        dedup_key = f"{order.ticker}_{order.side.value}_{order.shares}_{datetime.utcnow().date()}"
        if dedup_key in self._dedup_keys:
            log.warning(
                "order_manager.duplicate_rejected",
                ticker=order.ticker,
                side=order.side.value,
                shares=order.shares,
            )
            return False
        self._dedup_keys.add(dedup_key)
        self._orders[order.id] = order
        log.info(
            "order_manager.registered",
            order_id=str(order.id),
            ticker=order.ticker,
            side=order.side.value,
            shares=order.shares,
            status=order.status.value,
        )
        return True

    def update_status(self, order_id: UUID, status: OrderStatus, **kwargs: Any) -> None:
        """Update order status and optional fields (fill_price, broker_order_id, etc.)."""
        order = self._orders.get(order_id)
        if order is None:
            log.warning("order_manager.update_unknown_order", order_id=str(order_id))
            return
        order.status = status
        for key, value in kwargs.items():
            if hasattr(order, key):
                setattr(order, key, value)
        log.info(
            "order_manager.status_updated",
            order_id=str(order_id),
            status=status.value,
            **{k: str(v) for k, v in kwargs.items()},
        )

    def record_fill(self, fill: Fill) -> None:
        """Record a fill for an order."""
        self._fills[fill.order_id].append(fill)
        log.info(
            "order_manager.fill_recorded",
            order_id=str(fill.order_id),
            ticker=fill.ticker,
            shares=fill.shares_filled,
            fill_price=fill.fill_price,
            slippage_bps=fill.slippage_bps,
        )

    def get_order(self, order_id: UUID) -> Order | None:
        return self._orders.get(order_id)

    def get_fills(self, order_id: UUID) -> list[Fill]:
        return self._fills.get(order_id, [])

    def pending_orders(self) -> list[Order]:
        """Orders in non-terminal states."""
        return [
            o for o in self._orders.values()
            if not o.is_terminal
        ]

    def pending_approval(self) -> list[Order]:
        """Orders waiting for human approval."""
        return [
            o for o in self._orders.values()
            if o.status == OrderStatus.PENDING_APPROVAL
        ]

    def completed_today(self) -> list[Order]:
        """Filled orders for today."""
        today = datetime.utcnow().date()
        return [
            o for o in self._orders.values()
            if o.status == OrderStatus.FILLED
            and o.filled_at
            and o.filled_at.date() == today
        ]

    def compute_slippage_bps(self, order: Order, mid_price_at_submission: float) -> float:
        """
        Compute slippage in basis points.
        slippage = (fill_price - mid) / mid × 10_000 × side_sign
        """
        if order.fill_price is None or mid_price_at_submission == 0:
            return 0.0
        diff = order.fill_price - mid_price_at_submission
        if order.side == OrderSide.SELL:
            diff = -diff  # for sells, getting less than mid = positive slippage cost
        return (diff / mid_price_at_submission) * 10_000

    def daily_order_count(self) -> int:
        today = datetime.utcnow().date()
        return sum(
            1 for o in self._orders.values()
            if o.submitted_at and o.submitted_at.date() == today
        )

    def to_dict_list(self) -> list[dict[str, Any]]:
        """Serialize all orders for audit log."""
        result = []
        for order in self._orders.values():
            result.append({
                "id": str(order.id),
                "ticker": order.ticker,
                "side": order.side.value,
                "shares": order.shares,
                "order_type": order.order_type.value,
                "limit_price": order.limit_price,
                "status": order.status.value,
                "fill_price": order.fill_price,
                "broker_order_id": order.broker_order_id,
                "submitted_at": order.submitted_at.isoformat() if order.submitted_at else None,
                "filled_at": order.filled_at.isoformat() if order.filled_at else None,
                "approved_by": order.approved_by,
            })
        return result

    def reset_daily(self) -> None:
        """Clear dedup keys at start of new trading day."""
        self._dedup_keys.clear()
        log.info("order_manager.daily_reset")
