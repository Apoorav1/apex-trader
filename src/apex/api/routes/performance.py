"""Performance routes — reads from NAVTracker DB."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Query

from apex.db.store import get_nav_tracker

router = APIRouter()


@router.get("")
async def get_performance(
    period: str = Query(default="ytd", description="ytd | 30d | 90d | 1y | all"),
) -> dict[str, Any]:
    """Aggregate performance metrics from DB equity curve."""
    period_days = {"ytd": 365, "30d": 30, "90d": 90, "1y": 252, "all": 1825}.get(period, 365)
    nav_tracker = get_nav_tracker()
    summary = await nav_tracker.get_performance_summary(period_days=period_days)
    summary["period"] = period
    return summary


@router.get("/daily")
async def get_daily_returns(
    days: int = Query(default=252, ge=1, le=1825),
) -> list[dict]:
    """Daily NAV + return series from DB."""
    nav_tracker = get_nav_tracker()
    return await nav_tracker.get_equity_curve(days=days)


@router.get("/attribution")
async def get_attribution() -> dict[str, Any]:
    """P&L attribution — placeholder until LearningAgent populates it."""
    return {
        "factor_attribution": {},
        "sector_attribution": {},
        "selection_attribution": {},
        "note": "Attribution populated after positions are closed and analyzed by LearningAgent.",
        "as_of": datetime.utcnow().isoformat(),
    }
