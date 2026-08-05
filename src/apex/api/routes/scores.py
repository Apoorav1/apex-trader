"""Scores routes — composite scores for all universe members."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query

router = APIRouter()

_scores: dict[str, Any] = {}   # ticker → CompositeScore dict


@router.get("")
async def list_scores(
    min_score: float = Query(default=0.0, ge=0, le=100),
    max_score: float = Query(default=100.0, ge=0, le=100),
    limit: int = Query(default=100, ge=1, le=500),
    sort_by: str = Query(default="composite", description="composite | percentile | ticker"),
) -> list[dict]:
    """All current composite scores, sorted."""
    result = [v for v in _scores.values() if min_score <= v.get("composite", 0) <= max_score]

    if sort_by == "composite":
        result.sort(key=lambda x: x.get("composite", 0), reverse=True)
    elif sort_by == "percentile":
        result.sort(key=lambda x: x.get("percentile_rank", 0), reverse=True)
    elif sort_by == "ticker":
        result.sort(key=lambda x: x.get("ticker", ""))

    return result[:limit]


@router.get("/{ticker}")
async def get_score(ticker: str) -> dict[str, Any]:
    """Composite score breakdown for one ticker."""
    score = _scores.get(ticker.upper())
    if score is None:
        raise HTTPException(
            status_code=404,
            detail=f"No score available for {ticker}. Run a trading cycle first.",
        )
    return score


@router.get("/{ticker}/history")
async def get_score_history(
    ticker: str,
    days: int = Query(default=90, ge=1, le=365),
) -> list[dict]:
    """Score history for one ticker (reads from PostgreSQL ScoreSnapshot table)."""
    try:
        from apex.db.engine import get_session
        from apex.db.models import ScoreSnapshot
        from sqlalchemy import select, and_
        from datetime import date, timedelta
        cutoff = date.today() - timedelta(days=days)
        async with get_session() as session:
            stmt = (
                select(ScoreSnapshot)
                .where(
                    and_(
                        ScoreSnapshot.ticker == ticker.upper(),
                        ScoreSnapshot.snapshot_date >= cutoff,
                    )
                )
                .order_by(ScoreSnapshot.snapshot_date.asc())
            )
            rows = (await session.execute(stmt)).scalars().all()
        return [
            {
                "ticker": r.ticker,
                "date": r.snapshot_date.isoformat(),
                "composite": float(r.composite_score),
                "dimensions": r.dimension_scores,
                "regime": r.regime,
                "next_30d_return": float(r.next_30d_return) if r.next_30d_return is not None else None,
                "alpha_vs_spy": (
                    float(r.next_30d_return) - float(r.spy_30d_return)
                    if r.next_30d_return is not None and r.spy_30d_return is not None
                    else None
                ),
            }
            for r in rows
        ]
    except Exception as exc:
        return [{"error": str(exc)}]
