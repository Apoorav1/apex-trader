"""
NAVTracker — equity curve, drawdown, and high-water mark.

Records NAV after every cycle. Provides:
- Equity curve (for charting)
- Current drawdown from HWM
- High-water mark
- Daily return series (for Sharpe/Sortino computation)
- YTD and rolling metrics

Used by RiskAgent to compute real drawdown (not default 0).
Used by Performance API routes.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import structlog
from sqlalchemy import select

from apex.db.engine import get_session
from apex.db.models import DailyPerformance, PortfolioSnapshot

log = structlog.get_logger(__name__)


class NAVTracker:
    """Tracks portfolio NAV over time and computes performance metrics."""

    def __init__(self) -> None:
        self._hwm: float | None = None   # in-process cache of high-water mark

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    async def record(
        self,
        nav: float,
        cash: float,
        n_positions: int,
        benchmark_return: float | None = None,
        regime: str | None = None,
    ) -> None:
        """
        Record today's NAV. Computes daily return automatically.
        Should be called once at the end of each trading cycle.
        """
        today = date.today()

        async with get_session() as session:
            # Get yesterday's NAV for return computation
            yesterday = today - timedelta(days=1)
            stmt = (
                select(DailyPerformance)
                .where(DailyPerformance.date >= yesterday)
                .order_by(DailyPerformance.date.desc())
                .limit(1)
            )
            result = await session.execute(stmt)
            prev = result.scalar_one_or_none()

            prev_nav = float(prev.nav) if prev else nav
            daily_return = (nav - prev_nav) / prev_nav if prev_nav > 0 else 0.0

            # Compute alpha if benchmark return is available
            alpha = None
            if benchmark_return is not None:
                alpha = daily_return - benchmark_return

            # Check if record already exists for today
            existing_stmt = select(DailyPerformance).where(DailyPerformance.date == today)
            existing_result = await session.execute(existing_stmt)
            existing = existing_result.scalar_one_or_none()

            if existing:
                existing.nav = nav
                existing.daily_return = daily_return
                existing.spy_return = benchmark_return
                existing.alpha = alpha
                existing.regime = regime
            else:
                record = DailyPerformance(
                    date=today,
                    nav=nav,
                    daily_return=daily_return,
                    spy_return=benchmark_return,
                    alpha=alpha,
                    regime=regime,
                    metadata_={"n_positions": n_positions, "cash": cash},
                )
                session.add(record)

        log.info(
            "nav_tracker.recorded",
            date=today.isoformat(),
            nav=round(nav, 2),
            daily_return=round(daily_return * 100, 3),
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get_equity_curve(self, days: int = 252) -> list[dict[str, Any]]:
        """Return daily NAV series for equity curve charting."""
        since = date.today() - timedelta(days=days)
        async with get_session() as session:
            stmt = (
                select(DailyPerformance)
                .where(DailyPerformance.date >= since)
                .order_by(DailyPerformance.date.asc())
            )
            result = await session.execute(stmt)
            rows = result.scalars().all()

        return [
            {
                "date": row.date.isoformat(),
                "nav": float(row.nav),
                "daily_return": float(row.daily_return),
                "spy_return": float(row.spy_return) if row.spy_return else None,
                "alpha": float(row.alpha) if row.alpha else None,
                "regime": row.regime,
            }
            for row in rows
        ]

    async def get_high_water_mark(self) -> float:
        """Return maximum NAV ever recorded."""
        if self._hwm is not None:
            return self._hwm
        async with get_session() as session:
            # Use text() for MAX to work across both SQLite and PostgreSQL
            from sqlalchemy import func
            stmt = select(func.max(DailyPerformance.nav))
            result = await session.execute(stmt)
            hwm = result.scalar_one_or_none()
        self._hwm = float(hwm) if hwm else 0.0
        return self._hwm

    async def get_current_drawdown(self, current_nav: float) -> float:
        """
        Return current drawdown from HWM as a negative fraction.
        e.g. -0.08 means portfolio is 8% below its peak.
        """
        hwm = await self.get_high_water_mark()
        if hwm <= 0:
            return 0.0
        # Update HWM if nav is a new high
        if current_nav > hwm:
            self._hwm = current_nav
            return 0.0
        return (current_nav - hwm) / hwm

    async def get_performance_summary(self, period_days: int = 365) -> dict[str, Any]:
        """Compute aggregate performance metrics over a rolling period."""
        import numpy as np

        curve = await self.get_equity_curve(days=period_days)
        if not curve:
            return {"note": "No performance data yet. Run daily cycles to populate."}

        navs = [r["nav"] for r in curve]
        returns = [r["daily_return"] for r in curve]
        initial = navs[0]
        final = navs[-1]
        n_days = len(returns)
        n_years = n_days / 252

        total_return = (final - initial) / initial if initial > 0 else 0.0
        cagr = (final / initial) ** (1 / max(n_years, 1/252)) - 1 if initial > 0 else 0.0

        ret_arr = np.array(returns)
        vol = float(ret_arr.std() * np.sqrt(252)) if len(ret_arr) > 1 else 0.0
        daily_rfr = (1.05) ** (1/252) - 1
        excess = ret_arr - daily_rfr
        sharpe = float(excess.mean() / excess.std() * np.sqrt(252)) if excess.std() > 0 else 0.0

        neg = ret_arr[ret_arr < daily_rfr] - daily_rfr
        downside_std = float(neg.std() * np.sqrt(252)) if len(neg) > 1 else 0.001
        sortino = float((ret_arr.mean() - daily_rfr) * np.sqrt(252) / downside_std)

        # Max drawdown
        navs_arr = np.array(navs)
        rolling_max = np.maximum.accumulate(navs_arr)
        dd = (navs_arr - rolling_max) / rolling_max
        max_dd = float(dd.min())

        hwm = await self.get_high_water_mark()
        current_dd = await self.get_current_drawdown(final)

        return {
            "period_days": n_days,
            "initial_nav": round(initial, 2),
            "current_nav": round(final, 2),
            "total_return": round(total_return * 100, 2),
            "cagr": round(cagr * 100, 2),
            "sharpe_ratio": round(sharpe, 3),
            "sortino_ratio": round(sortino, 3),
            "max_drawdown": round(max_dd * 100, 2),
            "current_drawdown": round(current_dd * 100, 2),
            "high_water_mark": round(hwm, 2),
            "volatility_annualized": round(vol * 100, 2),
            "as_of": date.today().isoformat(),
        }

    async def get_ytd_return(self) -> float:
        """Return YTD return as a decimal."""
        jan1 = date(date.today().year, 1, 1)
        async with get_session() as session:
            stmt = (
                select(DailyPerformance)
                .where(DailyPerformance.date >= jan1)
                .order_by(DailyPerformance.date.asc())
                .limit(1)
            )
            result = await session.execute(stmt)
            first = result.scalar_one_or_none()

            stmt2 = (
                select(DailyPerformance)
                .order_by(DailyPerformance.date.desc())
                .limit(1)
            )
            result2 = await session.execute(stmt2)
            last = result2.scalar_one_or_none()

        if not first or not last:
            return 0.0
        return (float(last.nav) - float(first.nav)) / float(first.nav)
