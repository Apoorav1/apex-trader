"""Research routes — investment theses and semantic search."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

router = APIRouter()

_theses: dict[str, Any] = {}       # ticker → thesis dict
_research_agent: Any = None


def set_research_agent(agent: Any) -> None:
    global _research_agent
    _research_agent = agent


@router.get("")
async def list_theses(
    recommendation: str | None = Query(default=None, description="strong_buy|buy|hold|sell|strong_sell"),
    min_confidence: float = Query(default=0.0, ge=0.0, le=1.0),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict]:
    """All active investment theses."""
    result = list(_theses.values())
    if recommendation:
        result = [t for t in result if t.get("recommendation") == recommendation]
    result = [t for t in result if t.get("confidence", 0) >= min_confidence]
    result.sort(key=lambda x: x.get("confidence", 0), reverse=True)
    return result[:limit]


@router.get("/search")
async def search_theses(
    q: str = Query(..., description="Semantic search query"),
    limit: int = Query(default=10, ge=1, le=50),
) -> list[dict]:
    """Semantic search across all stored investment theses."""
    # Full semantic search via ChromaDB (simplified text search for now)
    query_lower = q.lower()
    results = [
        t for t in _theses.values()
        if query_lower in t.get("summary", "").lower()
        or query_lower in t.get("bull_case", "").lower()
        or query_lower in t.get("ticker", "").lower()
    ]
    return results[:limit]


@router.get("/{ticker}")
async def get_thesis(ticker: str) -> dict[str, Any]:
    """Latest investment thesis for a ticker."""
    ticker = ticker.upper()
    if _research_agent is not None:
        thesis = _research_agent.get_thesis(ticker)
        if thesis:
            return _thesis_to_dict(thesis)

    thesis = _theses.get(ticker)
    if thesis is None:
        raise HTTPException(status_code=404, detail=f"No thesis for {ticker}. Run a research cycle.")
    return thesis


@router.get("/{ticker}/history")
async def get_thesis_history(ticker: str) -> list[dict]:
    """Version history of theses for a ticker (reads from PostgreSQL)."""
    try:
        from apex.db.engine import get_session
        from apex.db.models import InvestmentThesis as InvestmentThesisModel
        from sqlalchemy import select
        async with get_session() as session:
            stmt = (
                select(InvestmentThesisModel)
                .where(InvestmentThesisModel.ticker == ticker.upper())
                .order_by(InvestmentThesisModel.version.desc())
                .limit(20)
            )
            rows = (await session.execute(stmt)).scalars().all()
        return [
            {
                "ticker": r.ticker,
                "version": r.version,
                "as_of": r.as_of.isoformat(),
                "summary": r.summary,
                "recommendation": r.recommendation,
                "confidence": float(r.confidence) if r.confidence is not None else None,
            }
            for r in rows
        ]
    except Exception as exc:
        return [{"error": str(exc)}]


def _thesis_to_dict(thesis: Any) -> dict[str, Any]:
    return {
        "ticker": thesis.ticker,
        "company_name": thesis.company_name,
        "sector": thesis.sector,
        "as_of": thesis.as_of.isoformat(),
        "version": thesis.version,
        "summary": thesis.summary,
        "bull_case": thesis.bull_case,
        "bear_case": thesis.bear_case,
        "moat_assessment": thesis.moat_assessment,
        "recommendation": thesis.recommendation.value,
        "confidence": thesis.confidence,
        "target_price_12m": thesis.target_price_12m,
        "expected_return_12m": thesis.expected_return_12m,
        "key_risks": thesis.key_risks,
        "catalysts": thesis.catalysts,
        "scores": {
            "quality": thesis.quality_score,
            "growth": thesis.growth_score,
            "value": thesis.value_score,
            "momentum": thesis.momentum_score,
            "profitability": thesis.profitability_score,
            "capital_efficiency": thesis.capital_efficiency_score,
        },
    }
