"""Portfolio routes — reads from DB (PositionStore + NAVTracker)."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from apex.db.store import get_nav_tracker, get_position_store

router = APIRouter()

# Reference to TradingAgent (injected at startup for broker passthrough)
_trading_agent: Any = None


def set_trading_agent(agent: Any) -> None:
    global _trading_agent
    _trading_agent = agent


@router.get("")
async def get_portfolio() -> dict[str, Any]:
    """Current portfolio state — reads from DB (persists across restarts)."""
    pos_store = get_position_store()
    positions, cash, nav = await pos_store.get_latest_positions()

    # If DB is empty, try live broker
    if nav == 0.0 and _trading_agent is not None:
        try:
            account = await _trading_agent.broker.get_account()
            positions = account.positions
            cash = account.cash
            nav = account.nav
        except Exception:
            pass

    invested = sum(p.market_value for p in positions)
    return {
        "nav": round(nav, 2),
        "cash": round(cash, 2),
        "invested": round(invested, 2),
        "cash_weight": round(cash / nav, 4) if nav > 0 else 1.0,
        "n_positions": len(positions),
        "positions": [
            {
                "ticker": p.ticker,
                "shares": p.shares,
                "avg_entry_price": round(p.avg_entry_price, 4),
                "current_price": round(p.current_price, 4),
                "market_value": round(p.market_value, 2),
                "unrealized_pnl": round(p.unrealized_pnl, 2),
                "unrealized_pnl_pct": round(p.unrealized_pnl_pct * 100, 2),
                "weight": round(p.weight * 100, 2),
                "sector": p.sector,
            }
            for p in positions
        ],
        "as_of": datetime.utcnow().isoformat(),
    }


@router.get("/history")
async def get_portfolio_history(
    days: int = Query(default=90, ge=1, le=1825),
) -> list[dict]:
    """NAV history from DB — used for equity curve chart."""
    pos_store = get_position_store()
    return await pos_store.get_snapshot_history(limit=days)


@router.get("/risk")
async def get_portfolio_risk() -> dict[str, Any]:
    """Current risk metrics including real drawdown from DB."""
    nav_tracker = get_nav_tracker()
    pos_store = get_position_store()
    _, _, nav = await pos_store.get_latest_positions()

    hwm = await nav_tracker.get_high_water_mark()
    current_dd = await nav_tracker.get_current_drawdown(nav) if nav > 0 else 0.0

    return {
        "current_nav": round(nav, 2),
        "high_water_mark": round(hwm, 2),
        "current_drawdown_pct": round(current_dd * 100, 2),
        "var_95": None,
        "var_99": None,
        "expected_shortfall": None,
        "portfolio_beta": None,
        "as_of": datetime.utcnow().isoformat(),
        "note": "VaR/Beta computed after each cycle by RiskAgent.",
    }


@router.get("/positions/{ticker}")
async def get_position(ticker: str) -> dict[str, Any]:
    """Single position detail."""
    pos_store = get_position_store()
    position = await pos_store.get_position(ticker.upper())
    if position is None:
        raise HTTPException(status_code=404, detail=f"No position in {ticker.upper()}")
    return {
        "ticker": position.ticker,
        "shares": position.shares,
        "avg_entry_price": position.avg_entry_price,
        "current_price": position.current_price,
        "market_value": position.market_value,
        "unrealized_pnl": position.unrealized_pnl,
        "unrealized_pnl_pct": position.unrealized_pnl_pct,
        "weight": position.weight,
        "sector": position.sector,
    }
