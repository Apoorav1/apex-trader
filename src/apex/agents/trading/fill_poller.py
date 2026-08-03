"""
FillPoller — polls Alpaca for fills on all submitted-but-not-filled orders.

Called at the start of every cycle and after reconciliation.
Keeps the DB, position store, and NAV tracker in sync with broker reality.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import structlog
from sqlalchemy import select, update

from apex.core.events import TradeExecutedEvent
from apex.core.types import OrderStatus
from apex.db.engine import get_session
from apex.db.models import Trade

if TYPE_CHECKING:
    from apex.agents.trading.adapters.base import BrokerAdapter
    from apex.core.bus import EventBus
    from apex.db.nav_tracker import NavTracker
    from apex.db.position_store import PositionStore
    from apex.db.trade_store import TradeStore

log = structlog.get_logger(__name__)

# Orders older than this with no fill are considered expired/stale
_STALE_ORDER_AGE_HOURS = 48


class FillPoller:
    """
    Polls the broker for fills on all 'submitted' orders in the DB.

    On each call:
    1. Load all orders with status='submitted' AND broker_order_id IS NOT NULL
    2. For each, call broker.get_order_status()
    3. If filled: update DB record, refresh positions + NAV, publish TradeExecutedEvent
    4. If cancelled/rejected: mark accordingly
    5. If stale (>48h): log warning (manual intervention needed for live)
    """

    def __init__(self) -> None:
        self._fills_found: list[str] = []

    async def poll(
        self,
        broker: "BrokerAdapter",
        bus: "EventBus",
        position_store: "PositionStore | None" = None,
        nav_tracker: "NavTracker | None" = None,
    ) -> int:
        """
        Poll all submitted orders. Returns count of fills discovered.
        """
        submitted = await self._load_submitted_orders()
        if not submitted:
            log.debug("fill_poller.no_submitted_orders")
            return 0

        log.info("fill_poller.polling", count=len(submitted))

        fills_found = 0
        stale_cutoff = datetime.utcnow() - timedelta(hours=_STALE_ORDER_AGE_HOURS)

        # Batch: process up to 20 concurrently to stay within Alpaca rate limits
        BATCH = 20
        for i in range(0, len(submitted), BATCH):
            batch = submitted[i : i + BATCH]
            results = await asyncio.gather(
                *[
                    self._check_one(
                        order=row,
                        broker=broker,
                        bus=bus,
                        position_store=position_store,
                        nav_tracker=nav_tracker,
                        stale_cutoff=stale_cutoff,
                    )
                    for row in batch
                ],
                return_exceptions=True,
            )
            for r in results:
                if r is True:
                    fills_found += 1
                elif isinstance(r, Exception):
                    log.warning("fill_poller.batch_error", error=str(r))

        log.info("fill_poller.done", fills_found=fills_found, polled=len(submitted))
        return fills_found

    async def _check_one(
        self,
        order: dict,
        broker: "BrokerAdapter",
        bus: "EventBus",
        position_store: "PositionStore | None",
        nav_tracker: "NavTracker | None",
        stale_cutoff: datetime,
    ) -> bool:
        """Check one order. Returns True if a fill was discovered."""
        order_id = order["id"]
        broker_order_id = order["broker_order_id"]
        ticker = order["ticker"]

        # Stale order check
        submitted_at = order.get("submitted_at")
        if submitted_at and isinstance(submitted_at, str):
            try:
                submitted_dt = datetime.fromisoformat(submitted_at)
                if submitted_dt < stale_cutoff:
                    log.warning(
                        "fill_poller.stale_order",
                        ticker=ticker,
                        order_id=order_id,
                        submitted_at=submitted_at,
                        age_hours=round(
                            (datetime.utcnow() - submitted_dt).total_seconds() / 3600, 1
                        ),
                    )
                    # Don't cancel automatically in paper mode — just flag it
                    return False
            except ValueError:
                pass

        try:
            # Get fills from broker
            fills = await broker.get_fills(broker_order_id)

            if fills:
                # Filled!
                fill = fills[0]  # primary fill
                await self._record_fill(
                    order_id=order_id,
                    broker_order_id=broker_order_id,
                    ticker=ticker,
                    side=order.get("action", "buy"),
                    shares=order.get("shares", 0),
                    fill_price=fill.fill_price,
                    filled_at=fill.filled_at,
                )

                # Refresh positions and NAV from broker
                if position_store is not None:
                    try:
                        account = await broker.get_account()
                        await position_store.upsert_positions(
                            positions=account.positions,
                            cash=account.cash,
                            nav=account.nav,
                        )
                        if nav_tracker is not None:
                            await nav_tracker.record(
                                nav=account.nav,
                                cash=account.cash,
                                n_positions=len(account.positions),
                            )
                    except Exception as exc:
                        log.warning("fill_poller.position_refresh_failed", error=str(exc))

                # Publish event
                from apex.core.types import Order, OrderSide, OrderType
                from uuid import UUID

                order_obj = Order(
                    id=UUID(order_id),
                    ticker=ticker,
                    side=OrderSide(order.get("action", "buy")),
                    shares=order.get("shares", 0),
                    order_type=OrderType(order.get("order_type", "limit")),
                    fill_price=fill.fill_price,
                    filled_at=fill.filled_at,
                    broker_order_id=broker_order_id,
                    status=OrderStatus.FILLED,
                )
                await bus.publish(
                    TradeExecutedEvent(
                        source_agent="fill_poller",
                        order=order_obj,
                        fill_price=fill.fill_price,
                        shares_filled=fill.shares_filled,
                    )
                )
                log.info(
                    "fill_poller.fill_confirmed",
                    ticker=ticker,
                    shares=fill.shares_filled,
                    fill_price=fill.fill_price,
                    order_id=order_id,
                )
                return True

            else:
                # Still open — check if it was cancelled on Alpaca
                status = await broker.get_order_status(broker_order_id)
                if status in (OrderStatus.CANCELLED, OrderStatus.REJECTED, OrderStatus.ERROR):
                    await self._mark_cancelled(order_id, status)
                    log.info(
                        "fill_poller.order_terminal",
                        ticker=ticker,
                        order_id=order_id,
                        status=status.value,
                    )

        except Exception as exc:
            log.warning(
                "fill_poller.check_failed",
                ticker=ticker,
                order_id=order_id,
                error=str(exc),
            )

        return False

    async def _load_submitted_orders(self) -> list[dict]:
        """Load all orders with status='submitted' and a broker_order_id."""
        async with get_session() as session:
            stmt = (
                select(Trade)
                .where(Trade.status == "submitted")
                .where(Trade.broker_order_id.is_not(None))
                .order_by(Trade.submitted_at.asc())
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()

        return [
            {
                "id": str(row.id),
                "ticker": row.ticker,
                "action": row.action,
                "shares": row.shares,
                "order_type": row.order_type,
                "limit_price": float(row.limit_price) if row.limit_price else None,
                "broker_order_id": row.broker_order_id,
                "submitted_at": row.submitted_at.isoformat() if row.submitted_at else None,
            }
            for row in rows
        ]

    async def _record_fill(
        self,
        order_id: str,
        broker_order_id: str,
        ticker: str,
        side: str,
        shares: int,
        fill_price: float,
        filled_at: datetime | None,
    ) -> None:
        """Update the DB trade record with fill details."""
        async with get_session() as session:
            stmt = (
                update(Trade)
                .where(Trade.id == order_id)
                .values(
                    status=OrderStatus.FILLED.value,
                    fill_price=fill_price,
                    filled_at=filled_at or datetime.utcnow(),
                    broker_order_id=broker_order_id,
                )
            )
            await session.execute(stmt)

        log.info(
            "fill_poller.db_updated",
            order_id=order_id,
            ticker=ticker,
            fill_price=fill_price,
        )

    async def _mark_cancelled(self, order_id: str, status: OrderStatus) -> None:
        """Mark an order as cancelled/rejected in the DB."""
        async with get_session() as session:
            stmt = (
                update(Trade)
                .where(Trade.id == order_id)
                .values(status=status.value)
            )
            await session.execute(stmt)
