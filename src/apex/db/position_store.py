"""
PositionStore — persistent position tracking.

Positions survive process restarts. This is the authoritative local record
of what APEX believes it holds. Always reconciled against the broker on startup.

Tables used: positions, portfolio_snapshots
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import structlog
from sqlalchemy import delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from apex.core.types import AccountInfo, Position
from apex.db.engine import get_session
from apex.db.models import PortfolioSnapshot

log = structlog.get_logger(__name__)


class PositionStore:
    """CRUD layer for position persistence."""

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    async def upsert_positions(self, positions: list[Position], cash: float, nav: float) -> None:
        """
        Persist the current position list.
        Replaces ALL positions atomically (delete-then-insert within one transaction).
        """
        async with get_session() as session:
            # Use a simple positions JSON blob on the latest snapshot
            # For SQLite compat we store as JSON on PortfolioSnapshot
            positions_data = [
                {
                    "ticker": p.ticker,
                    "shares": p.shares,
                    "avg_entry_price": p.avg_entry_price,
                    "current_price": p.current_price,
                    "market_value": p.market_value,
                    "unrealized_pnl": p.unrealized_pnl,
                    "unrealized_pnl_pct": p.unrealized_pnl_pct,
                    "weight": p.weight,
                    "sector": p.sector,
                }
                for p in positions
            ]

            snapshot = PortfolioSnapshot(
                snapshot_time=datetime.utcnow(),
                nav=nav,
                cash=cash,
                buying_power=max(cash, 0.0),  # buying power ≥ 0
                position_count=len(positions),  # Bug 10 fix: was always 0
                positions=positions_data,
                metadata_={"source": "position_store"},
            )
            session.add(snapshot)

        log.info(
            "position_store.upserted",
            n_positions=len(positions),
            nav=round(nav, 2),
            cash=round(cash, 2),
        )

    async def get_latest_positions(self) -> tuple[list[Position], float, float]:
        """
        Return (positions, cash, nav) from the most recent snapshot.
        Returns ([], 0.0, 0.0) if no snapshots exist yet.
        """
        async with get_session() as session:
            stmt = (
                select(PortfolioSnapshot)
                .order_by(PortfolioSnapshot.snapshot_time.desc())
                .limit(1)
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()

            if row is None:
                return [], 0.0, 0.0

            positions_data = row.positions or []
            positions = [
                Position(
                    ticker=p["ticker"],
                    shares=p["shares"],
                    avg_entry_price=p["avg_entry_price"],
                    current_price=p["current_price"],
                    market_value=p["market_value"],
                    unrealized_pnl=p["unrealized_pnl"],
                    unrealized_pnl_pct=p["unrealized_pnl_pct"],
                    weight=p["weight"],
                    sector=p.get("sector"),
                )
                for p in positions_data
            ]
            return positions, float(row.cash), float(row.nav)

    async def get_snapshot_history(self, limit: int = 252) -> list[dict[str, Any]]:
        """Return NAV history for equity curve charting."""
        async with get_session() as session:
            stmt = (
                select(PortfolioSnapshot)
                .order_by(PortfolioSnapshot.snapshot_time.desc())
                .limit(limit)
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()

        return [
            {
                "timestamp": row.snapshot_time.isoformat(),
                "nav": float(row.nav),
                "cash": float(row.cash),
                "n_positions": len(row.positions or []),
            }
            for row in reversed(rows)
        ]

    async def get_position(self, ticker: str) -> Position | None:
        """Get a single position by ticker from the latest snapshot."""
        positions, _, _ = await self.get_latest_positions()
        return next((p for p in positions if p.ticker == ticker), None)

    async def get_latest(self) -> "AccountInfo | None":
        """
        Return the latest portfolio state as an AccountInfo object.
        Used by run_daily_summary for Telegram reporting.
        """
        from apex.core.types import AccountInfo
        positions, cash, nav = await self.get_latest_positions()
        if nav == 0.0 and not positions:
            return None
        return AccountInfo(
            nav=nav,
            cash=cash,
            buying_power=max(cash, 0.0),
            positions=positions,
        )
