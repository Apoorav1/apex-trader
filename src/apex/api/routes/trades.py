"""Trades routes — reads from DB (TradeStore), approvals via TradingAgent."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query

from apex.db.store import get_trade_store

router = APIRouter()

_trading_agent: Any = None


def set_trading_agent(agent: Any) -> None:
    global _trading_agent
    _trading_agent = agent


@router.get("")
async def list_trades(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    ticker: str | None = None,
    side: str | None = None,
) -> dict[str, Any]:
    """Paginated trade history from DB."""
    trade_store = get_trade_store()
    total, trades = await trade_store.get_trades(
        limit=limit, offset=offset, ticker=ticker, side=side
    )
    return {"total": total, "offset": offset, "limit": limit, "trades": trades}


@router.get("/pending")
async def list_pending_trades() -> list[dict]:
    """
    Orders waiting for human approval.
    Reads from DB — survives process restarts.
    """
    trade_store = get_trade_store()
    db_pending = await trade_store.get_pending_orders()

    # Also include in-memory pending from current session (not yet saved to DB)
    if _trading_agent is not None:
        in_memory = _trading_agent.order_manager.pending_approval()
        db_ids = {t["id"] for t in db_pending}
        for order in in_memory:
            if str(order.id) not in db_ids:
                db_pending.append({
                    "id": str(order.id),
                    "ticker": order.ticker,
                    "side": order.side.value,
                    "shares": order.shares,
                    "order_type": order.order_type.value,
                    "limit_price": order.limit_price,
                    "status": order.status.value,
                    "composite_score": order.composite_score,
                    "approved_by": order.approved_by,
                    "created_at": datetime.utcnow().isoformat(),
                })

    return db_pending


@router.post("/{trade_id}/approve")
async def approve_trade(
    trade_id: str,
    approved_by: str = Body(default="human", embed=True),
) -> dict[str, Any]:
    """
    Approve a pending trade.
    Submits to broker immediately and persists fill to DB.
    """
    if _trading_agent is None:
        raise HTTPException(status_code=503, detail="Trading agent not initialized.")

    success = await _trading_agent.approve_order(trade_id, approved_by=approved_by)
    if not success:
        raise HTTPException(
            status_code=400,
            detail=f"Order {trade_id} not found or not in pending_approval state.",
        )
    return {
        "status": "approved_and_submitted",
        "trade_id": trade_id,
        "approved_by": approved_by,
        "timestamp": datetime.utcnow().isoformat(),
    }


@router.post("/{trade_id}/reject")
async def reject_trade(
    trade_id: str,
    reason: str = Body(default="", embed=True),
) -> dict[str, Any]:
    """Reject a pending trade. Updates DB record to REJECTED."""
    from apex.core.types import OrderStatus
    from uuid import UUID

    if _trading_agent is not None:
        await _trading_agent.reject_order(trade_id, reason=reason)

    # Update DB regardless
    try:
        trade_store = get_trade_store()
        await trade_store.update_order_status(
            order_id=UUID(trade_id),
            status=OrderStatus.REJECTED,
        )
    except Exception:
        pass

    return {
        "status": "rejected",
        "trade_id": trade_id,
        "reason": reason,
        "timestamp": datetime.utcnow().isoformat(),
    }


@router.get("/{trade_id}")
async def get_trade(trade_id: str) -> dict[str, Any]:
    """Single trade with its AI explanation."""
    trade_store = get_trade_store()
    result = await trade_store.get_trade_with_explanation(trade_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Trade {trade_id} not found.")
    return result
