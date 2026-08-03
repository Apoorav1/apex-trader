"""
TradeStore — persistent trade and pending order records.

Every proposed order is written to the DB immediately.
Every fill updates the record.
The pending approval queue is rebuilt from the DB on restart — no lost orders.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

import structlog
from sqlalchemy import select, update

from apex.core.types import Order, OrderSide, OrderStatus, OrderType, TradeExplanation
from apex.db.engine import get_session
from apex.db.models import Trade, TradeExplanation as TradeExplanationModel

log = structlog.get_logger(__name__)


class TradeStore:
    """Persistence layer for trades and explanations."""

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    async def save_proposed_order(self, order: Order) -> None:
        """Persist a proposed order immediately (before approval/rejection)."""
        async with get_session() as session:
            trade = Trade(
                id=str(order.id),          # UUID → String(36) for SQLite
                ticker=order.ticker,
                action=order.side.value,
                side=order.side.value,     # required not-null column
                shares=order.shares,
                order_type=order.order_type.value,
                limit_price=order.limit_price,
                status=order.status.value,
                submitted_at=datetime.utcnow(),  # required not-null column
                submitted_price=order.limit_price,
                approved_by=order.approved_by or "pending",
                composite_score_at_trade=order.composite_score,
                risk_check_passed=True,
                metadata_=order.metadata or {},
            )
            session.add(trade)
        log.info("trade_store.proposed", ticker=order.ticker, side=order.side.value, order_id=str(order.id))

    async def update_order_status(
        self,
        order_id: uuid.UUID,
        status: OrderStatus,
        fill_price: float | None = None,
        broker_order_id: str | None = None,
        approved_by: str | None = None,
        rejection_reason: str | None = None,
    ) -> None:
        """Update a trade record after status change (approve, fill, reject)."""
        # Build values selectively — never overwrite a broker_order_id with None,
        # and only set fill fields when actually filled (Bug 1 fix)
        values: dict = {"status": status.value}
        if broker_order_id is not None:
            values["broker_order_id"] = broker_order_id
        if approved_by is not None:
            values["approved_by"] = approved_by
        if rejection_reason is not None:  # Bug 4 fix: persist rejection reason
            values["rejection_reason"] = rejection_reason[:512]
        if status == OrderStatus.FILLED:
            values["fill_price"] = fill_price
            values["filled_at"] = datetime.utcnow()
        async with get_session() as session:
            stmt = (
                update(Trade)
                .where(Trade.id == str(order_id))  # UUID → str for SQLite
                .values(**values)
            )
            await session.execute(stmt)
        log.info("trade_store.status_updated", order_id=str(order_id), status=status.value)

    async def save_explanation(self, explanation: TradeExplanation) -> None:
        """Persist a trade explanation."""
        async with get_session() as session:
            record = TradeExplanationModel(
                id=str(explanation.id),          # UUID → String(36) for SQLite
                trade_id=str(explanation.trade_id) if explanation.trade_id else None,
                ticker=explanation.ticker,
                why_now=explanation.why_now,
                bull_case=explanation.bull_case,
                bear_case=explanation.bear_case,
                expected_upside_pct=explanation.expected_upside_pct,
                expected_downside_pct=explanation.expected_downside_pct,
                confidence=explanation.confidence,
                composite_score=explanation.composite_score,
                key_factors=explanation.key_factors,
                known_risks=explanation.known_risks,
                model_used=explanation.model_used,
                generated_at=explanation.generated_at or datetime.utcnow(),
            )
            session.add(record)
        log.info("trade_store.explanation_saved", ticker=explanation.ticker)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get_pending_orders(self) -> list[dict[str, Any]]:
        """Return all PENDING_APPROVAL orders — survives restarts."""
        async with get_session() as session:
            stmt = (
                select(Trade)
                .where(Trade.status == OrderStatus.PENDING_APPROVAL.value)
                .order_by(Trade.created_at.desc())
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()

        return [self._trade_to_dict(r) for r in rows]

    async def get_trades(
        self,
        limit: int = 50,
        offset: int = 0,
        ticker: str | None = None,
        side: str | None = None,
        status: str | None = None,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Paginated trade history. Returns (total_count, page)."""
        async with get_session() as session:
            stmt = select(Trade)
            if ticker:
                stmt = stmt.where(Trade.ticker == ticker.upper())
            if side:
                stmt = stmt.where(Trade.action == side.lower())
            if status:
                stmt = stmt.where(Trade.status == status)

            count_stmt = select(Trade.id)
            if ticker:
                count_stmt = count_stmt.where(Trade.ticker == ticker.upper())

            total_result = await session.execute(count_stmt)
            total = len(total_result.all())

            stmt = stmt.order_by(Trade.created_at.desc()).limit(limit).offset(offset)
            result = await session.execute(stmt)
            rows = result.scalars().all()

        return total, [self._trade_to_dict(r) for r in rows]

    async def set_explanation_id(
        self,
        order_id: uuid.UUID,
        explanation_id: uuid.UUID,
    ) -> None:
        """Update Trade.explanation_id FK after explanation is generated."""
        async with get_session() as session:
            stmt = (
                update(Trade)
                .where(Trade.id == str(order_id))
                .values(explanation_id=str(explanation_id))
            )
            await session.execute(stmt)
        log.info(
            "trade_store.explanation_id_set",
            order_id=str(order_id),
            explanation_id=str(explanation_id),
        )

    async def get_trade_with_explanation(self, trade_id: str) -> dict[str, Any] | None:
        """Single trade + its explanation."""
        async with get_session() as session:
            # Use str comparison — Trade.id is String(36) in SQLite
            stmt = select(Trade).where(Trade.id == trade_id)
            result = await session.execute(stmt)
            trade = result.scalar_one_or_none()
            if trade is None:
                return None

            exp_stmt = select(TradeExplanationModel).where(
                TradeExplanationModel.trade_id == trade_id
            )
            exp_result = await session.execute(exp_stmt)
            explanation = exp_result.scalar_one_or_none()

        data = self._trade_to_dict(trade)
        if explanation:
            data["explanation"] = {
                "why_now": explanation.why_now,
                "bull_case": explanation.bull_case,
                "bear_case": explanation.bear_case,
                "expected_upside_pct": float(explanation.expected_upside_pct or 0),
                "expected_downside_pct": float(explanation.expected_downside_pct or 0),
                "confidence": float(explanation.confidence or 0),
                "key_factors": explanation.key_factors or [],
                "known_risks": explanation.known_risks or [],
                "model_used": explanation.model_used,
            }
        return data

    async def expire_stale_pending_approvals(self, max_age_hours: float = 20.0) -> list[dict]:
        """
        Bug 3 fix: expire pending_approval orders older than max_age_hours.
        In practice called once per day before market open to clean up
        yesterday's un-acted-upon approvals.

        Returns list of expired order dicts so caller can log/alert.
        """
        cutoff = datetime.utcnow() - timedelta(hours=max_age_hours)
        async with get_session() as session:
            stmt = (
                select(Trade)
                .where(Trade.status == "pending_approval")
                .where(Trade.submitted_at < cutoff)
            )
            result = await session.execute(stmt)
            stale_rows = result.scalars().all()

            expired = []
            for row in stale_rows:
                exp_stmt = (
                    update(Trade)
                    .where(Trade.id == row.id)
                    .values(status="expired", approved_by="system_expired")
                )
                await session.execute(exp_stmt)
                expired.append(self._trade_to_dict(row))

        if expired:
            log.info(
                "trade_store.expired_pending_approvals",
                count=len(expired),
                cutoff=cutoff.isoformat(),
            )
        return expired

    async def get_pending_approval_count(self) -> int:
        """Quick count of open pending_approval orders."""
        async with get_session() as session:
            stmt = select(Trade).where(Trade.status == "pending_approval")
            result = await session.execute(stmt)
            return len(result.scalars().all())

    def _trade_to_dict(self, row: Trade) -> dict[str, Any]:
        return {
            "id": str(row.id),
            "ticker": row.ticker,
            "side": row.action,
            "shares": row.shares,
            "order_type": row.order_type,
            "limit_price": float(row.limit_price) if row.limit_price else None,
            "fill_price": float(row.fill_price) if row.fill_price else None,
            "status": row.status,
            "broker_order_id": row.broker_order_id,
            "approved_by": row.approved_by,
            "rejection_reason": getattr(row, "rejection_reason", None),  # Bug 4
            "composite_score": float(row.composite_score_at_trade) if row.composite_score_at_trade else None,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "filled_at": row.filled_at.isoformat() if row.filled_at else None,
        }
