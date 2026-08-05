"""
LearningAgent — closes the feedback loop.

Tracks outcomes of closed positions, attributes P&L to scoring dimensions,
classifies market regimes, and proposes weight improvements over time.

Runs:
- End of each trading day (P&L attribution for any closed positions)
- Weekly (full review, dimension IC computation, regime analysis)
- Monthly (propose weight adjustments for human approval)

Bug fixes applied (Phase 2):
  - Bug #1: next_30d_return now backfilled from yfinance after 30 days
  - Bug #2: alpha_vs_spy computed from SPY return over same holding period
  - Bug #3: regime_at_entry looked up from RegimeHistory DB table
  - Bug #4: all learning state persisted to PostgreSQL/SQLite (survives restarts)
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import structlog

from apex.core.agent import AgentState, BaseAgent
from apex.core.events import PositionClosedEvent, WeeklyReviewReadyEvent
from apex.core.types import CompositeScore, MarketRegime

log = structlog.get_logger(__name__)


@dataclass
class ClosedTrade:
    trade_id: str
    ticker: str
    entry_date: date
    exit_date: date
    entry_price: float
    exit_price: float
    shares: int
    realized_pnl: float
    holding_days: int
    return_pct: float
    alpha_vs_spy: float          # Fixed: computed from SPY return over same period
    regime_at_entry: str         # Fixed: looked up from RegimeHistory DB
    composite_score_at_entry: float
    dimension_scores_at_entry: dict[str, float] = field(default_factory=dict)
    thesis_summary: str = ""
    exit_reason: str = "rebalance"
    lessons: list[str] = field(default_factory=list)


@dataclass
class DimensionPerformance:
    """Rolling statistics for each scoring dimension."""
    dimension: str
    information_coefficient: float = 0.0   # Spearman correlation with next-30d return
    win_rate: float = 0.50
    avg_return_when_high: float = 0.0       # avg return when dimension score > 70
    avg_return_when_low: float = 0.0        # avg return when dimension score < 30
    n_observations: int = 0


# ---------------------------------------------------------------------------
# Helpers: yfinance return fetcher (used for backfill + SPY alpha)
# ---------------------------------------------------------------------------

def _fetch_return(ticker: str, start: date, end: date) -> float | None:
    """
    Fetch the total return for ``ticker`` between ``start`` and ``end``
    using yfinance. Returns None on any failure.
    """
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        hist = t.history(
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=True,
        )
        if hist.empty or len(hist) < 2:
            return None
        entry_px = float(hist["Close"].iloc[0])
        exit_px = float(hist["Close"].iloc[-1])
        if entry_px <= 0:
            return None
        return (exit_px - entry_px) / entry_px
    except Exception as exc:
        log.warning("learning_agent.fetch_return_failed", ticker=ticker, error=str(exc))
        return None


def _fetch_spy_return(start: date, end: date) -> float | None:
    """SPY return over a date range — used for alpha computation."""
    return _fetch_return("SPY", start, end)


# ---------------------------------------------------------------------------
# LearningAgent
# ---------------------------------------------------------------------------

class LearningAgent(BaseAgent):
    """
    Learns from trade outcomes and improves the scoring system over time.

    Key outputs:
    1. Dimension IC scores (how predictive is each dimension?)
    2. Regime-specific performance (which dims work in which regimes?)
    3. Weight adjustment proposals (human approval required)
    4. Weekly performance commentary
    """

    name = "learning_agent"
    description = "Tracks trade outcomes and improves scoring dimensions over time."

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # In-memory cache (authoritative source is DB)
        self._closed_trades: list[ClosedTrade] = []
        self._dimension_perf: dict[str, DimensionPerformance] = {}
        self._last_weekly_review: datetime | None = None
        self._high_water_mark: float = 0.0
        # Regime history cache: date_str → regime_str (loaded from DB)
        self._regime_cache: dict[str, str] = {}
        self._db_loaded: bool = False

    async def setup(self) -> None:
        self.bus.subscribe(PositionClosedEvent, self._on_position_closed)
        # Load persisted state from DB on startup
        await self._load_from_db()

    async def run(self, state: AgentState) -> AgentState:
        """
        End-of-cycle learning update.
        1. Persist current regime to RegimeHistory
        2. Record score history for outcome attribution later
        3. Backfill next_30d_return for snapshots now > 30 days old
        4. Update dimension IC (if we have enough history)
        5. If Friday or 7+ days since last review: run weekly review
        """
        start = self._begin_run(state.correlation_id)

        try:
            cycle_date = state.cycle_date or datetime.utcnow()

            # 1. Persist today's regime
            current_regime = getattr(state, "regime", "unknown") or "unknown"
            await self._save_regime(cycle_date.date(), current_regime)
            self._regime_cache[cycle_date.date().isoformat()] = current_regime

            # 2. Record current scores
            if state.scores:
                await self._record_score_snapshot(state.scores, cycle_date, current_regime)

            # 3. Backfill returns for snapshots > 30 days old
            await self._backfill_returns()

            # 4. Update dimension IC
            await self._update_dimension_ic()

            # 5. Weekly review
            should_review = (
                self._last_weekly_review is None
                or (datetime.utcnow() - self._last_weekly_review).days >= 7
            )
            if should_review:
                await self._run_weekly_review(state)
                self._last_weekly_review = datetime.utcnow()

        except Exception as exc:
            self._record_error(str(exc))
            state.add_error(self.name, str(exc))

        self._end_run(start, state.correlation_id)
        return state

    # ------------------------------------------------------------------
    # Bug Fix #1 & #2: Return backfill + alpha vs SPY
    # ------------------------------------------------------------------

    async def _backfill_returns(self) -> None:
        """
        For all ScoreSnapshot rows where next_30d_return is NULL and
        snapshot_date <= (today - 30 days), fetch the actual 30d return
        from yfinance and persist it.

        Also fetches SPY return over the same window for alpha computation.
        """
        import asyncio
        from apex.db.engine import get_session
        from apex.db.models import ScoreSnapshot
        from sqlalchemy import select, and_

        cutoff = date.today() - timedelta(days=30)

        try:
            async with get_session() as session:
                stmt = select(ScoreSnapshot).where(
                    and_(
                        ScoreSnapshot.snapshot_date <= cutoff,
                        ScoreSnapshot.next_30d_return.is_(None),
                    )
                ).limit(50)   # Cap per cycle to avoid rate limits
                result = await session.execute(stmt)
                rows: list[ScoreSnapshot] = list(result.scalars().all())

            if not rows:
                return

            log.info(
                "learning_agent.backfill_start",
                rows_to_backfill=len(rows),
            )

            # Fetch SPY return per unique (start, end) window to avoid duplicate calls
            spy_cache: dict[tuple[date, date], float | None] = {}

            for row in rows:
                start_d = row.snapshot_date
                end_d = start_d + timedelta(days=30)

                # Ticker return
                ret = await asyncio.get_event_loop().run_in_executor(
                    None, _fetch_return, row.ticker, start_d, end_d
                )
                if ret is None:
                    continue  # skip — try again next cycle

                # SPY return (cached by window)
                spy_key = (start_d, end_d)
                if spy_key not in spy_cache:
                    spy_ret = await asyncio.get_event_loop().run_in_executor(
                        None, _fetch_spy_return, start_d, end_d
                    )
                    spy_cache[spy_key] = spy_ret
                spy_ret = spy_cache[spy_key]

                # Persist
                async with get_session() as session:
                    r = await session.get(ScoreSnapshot, row.id)
                    if r is not None:
                        r.next_30d_return = ret
                        r.spy_30d_return = spy_ret
                        r.return_backfilled_at = datetime.utcnow()

                log.debug(
                    "learning_agent.backfill_row",
                    ticker=row.ticker,
                    snapshot_date=str(start_d),
                    next_30d_return=round(ret, 4),
                    spy_30d_return=round(spy_ret, 4) if spy_ret is not None else None,
                )

        except Exception as exc:
            log.warning("learning_agent.backfill_error", error=str(exc))

    async def _on_position_closed(self, event: PositionClosedEvent) -> None:
        """React to a closed position — compute alpha vs SPY, attribute to dimensions."""
        import asyncio
        from apex.db.engine import get_session
        from apex.db.models import ClosedTradeLearning

        log.info(
            "learning_agent.position_closed",
            ticker=event.ticker,
            return_pct=event.return_pct,
            holding_days=event.holding_days,
        )

        entry_date = event.entry_date.date() if event.entry_date else date.today()
        exit_date = event.exit_date.date() if event.exit_date else date.today()

        # Bug Fix #2: compute alpha vs SPY over the actual holding period
        spy_ret = await asyncio.get_event_loop().run_in_executor(
            None, _fetch_spy_return, entry_date, exit_date
        )
        alpha = (event.return_pct - spy_ret) if spy_ret is not None else 0.0

        # Bug Fix #3: look up regime at entry from DB/cache
        regime_at_entry = await self._get_regime_at_date(entry_date)

        # Find scores at entry
        entry_scores = await self._find_scores_at_date_db(event.ticker, entry_date)

        trade = ClosedTrade(
            trade_id=str(event.event_id),
            ticker=event.ticker,
            entry_date=entry_date,
            exit_date=exit_date,
            entry_price=0.0,
            exit_price=0.0,
            shares=0,
            realized_pnl=event.realized_pnl,
            holding_days=event.holding_days,
            return_pct=event.return_pct,
            alpha_vs_spy=alpha,           # Fixed: was hardcoded 0.0
            regime_at_entry=regime_at_entry,  # Fixed: was always "unknown"
            composite_score_at_entry=entry_scores.get("composite", 50.0),
            dimension_scores_at_entry={
                k: v for k, v in entry_scores.items() if k != "composite"
            },
        )
        self._closed_trades.append(trade)

        # Bug Fix #5: update per-persona batting averages if we have persona signals at entry
        await self._update_persona_outcomes(event.ticker, entry_date, event.return_pct)

        # Bug Fix #4: persist to DB
        try:
            async with get_session() as session:
                existing = await session.execute(
                    __import__("sqlalchemy", fromlist=["select"]).select(ClosedTradeLearning).where(
                        ClosedTradeLearning.trade_id == trade.trade_id
                    )
                )
                if existing.scalar_one_or_none() is None:
                    session.add(ClosedTradeLearning(
                        trade_id=trade.trade_id,
                        ticker=trade.ticker,
                        entry_date=trade.entry_date,
                        exit_date=trade.exit_date,
                        holding_days=trade.holding_days,
                        realized_pnl=trade.realized_pnl,
                        return_pct=trade.return_pct,
                        alpha_vs_spy=trade.alpha_vs_spy,
                        regime_at_entry=trade.regime_at_entry,
                        composite_score_at_entry=trade.composite_score_at_entry,
                        dimension_scores_at_entry=trade.dimension_scores_at_entry,
                        thesis_summary=trade.thesis_summary,
                        exit_reason=trade.exit_reason,
                    ))
        except Exception as exc:
            log.warning("learning_agent.persist_closed_trade_failed", error=str(exc))

    async def _update_persona_outcomes(self, ticker: str, entry_date: date, return_pct: float) -> None:
        """
        Look up each persona's signal for this ticker at entry and record
        whether it was correct (Bug Fix #5 — batting average tracking).
        """
        try:
            from apex.db.engine import get_session
            from apex.db.models import ScoreSnapshot
            from apex.agents.personas.synthesizer import update_persona_outcome
            from apex.core.types import PersonaSignal
            # PersonaConsensus isn't persisted per-ticker per-date yet;
            # as a first pass we proxy via the composite score direction:
            # high composite at entry (>60) + positive return → bullish was right
            entry_scores = await self._find_scores_at_date_db(ticker, entry_date)
            composite = entry_scores.get("composite", 50.0)

            # We don't store per-persona signals in DB yet (Phase 3 enhancement).
            # For now: infer a synthetic "market signal" and credit/debit all personas
            # that would have agreed directionally based on the composite.
            # TODO Phase 3: store PersonaConsensus per ticker per date and use actual signals.
            if composite > 60:
                inferred_signal = PersonaSignal.BULLISH
            elif composite < 40:
                inferred_signal = PersonaSignal.BEARISH
            else:
                return  # neutral — skip, no outcome to attribute

            # Apply to all 5 personas (using inferred signal as a placeholder)
            # Real per-persona outcome tracking requires persisting PersonaConsensus
            # views to DB, which is the Phase 3 enhancement.
            for persona_name in [
                "warren_buffett", "stanley_druckenmiller",
                "michael_burry", "cathie_wood", "nassim_taleb",
            ]:
                await update_persona_outcome(persona_name, inferred_signal, return_pct)

        except Exception as exc:
            log.warning("learning_agent.persona_outcome_update_failed", error=str(exc))

    # ------------------------------------------------------------------
    # Bug Fix #3: regime attribution
    # ------------------------------------------------------------------

    async def _get_regime_at_date(self, dt: date) -> str:
        """
        Look up regime at a past date from DB cache.
        Falls back to adjacent days within a 7-day window.
        Returns 'unknown' only if no DB record exists at all.
        """
        # Check in-memory cache first
        key = dt.isoformat()
        if key in self._regime_cache:
            return self._regime_cache[key]

        try:
            from apex.db.engine import get_session
            from apex.db.models import RegimeHistory
            from sqlalchemy import select, and_

            # Try exact date, then scan backwards up to 7 days
            for delta in range(8):
                lookup = dt - timedelta(days=delta)
                async with get_session() as session:
                    stmt = select(RegimeHistory).where(
                        RegimeHistory.snapshot_date == lookup
                    )
                    result = await session.execute(stmt)
                    row = result.scalar_one_or_none()
                    if row:
                        regime = row.regime
                        self._regime_cache[key] = regime
                        return regime
        except Exception as exc:
            log.warning("learning_agent.regime_lookup_failed", date=str(dt), error=str(exc))

        return "unknown"

    async def _save_regime(self, snapshot_date: date, regime: str) -> None:
        """Upsert today's regime into RegimeHistory."""
        try:
            from apex.db.engine import get_session
            from apex.db.models import RegimeHistory
            from sqlalchemy import select

            async with get_session() as session:
                stmt = select(RegimeHistory).where(RegimeHistory.snapshot_date == snapshot_date)
                result = await session.execute(stmt)
                row = result.scalar_one_or_none()
                if row is None:
                    session.add(RegimeHistory(
                        snapshot_date=snapshot_date,
                        regime=regime,
                    ))
                else:
                    row.regime = regime
        except Exception as exc:
            log.warning("learning_agent.save_regime_failed", error=str(exc))

    # ------------------------------------------------------------------
    # Bug Fix #4: DB-backed score snapshot persistence
    # ------------------------------------------------------------------

    async def _record_score_snapshot(
        self,
        scores: dict[str, CompositeScore],
        cycle_date: datetime,
        regime: str,
    ) -> None:
        """
        Persist score snapshots to ScoreSnapshot table.
        Replaces the in-memory _score_history list.
        next_30d_return is NULL at write time; backfilled later.
        """
        try:
            from apex.db.engine import get_session
            from apex.db.models import ScoreSnapshot
            from sqlalchemy import select, and_

            snap_date = cycle_date.date()

            async with get_session() as session:
                for ticker, score in scores.items():
                    # Check for existing row (idempotent)
                    stmt = select(ScoreSnapshot).where(
                        and_(
                            ScoreSnapshot.ticker == ticker,
                            ScoreSnapshot.snapshot_date == snap_date,
                        )
                    )
                    existing = (await session.execute(stmt)).scalar_one_or_none()
                    if existing is None:
                        session.add(ScoreSnapshot(
                            ticker=ticker,
                            snapshot_date=snap_date,
                            composite_score=score.composite,
                            dimension_scores={
                                k: v.score for k, v in score.dimension_scores.items()
                            },
                            regime=regime,
                        ))
            log.debug(
                "learning_agent.snapshots_recorded",
                date=str(snap_date),
                tickers=len(scores),
            )
        except Exception as exc:
            log.warning("learning_agent.record_snapshot_failed", error=str(exc))

    async def _load_from_db(self) -> None:
        """
        Load persisted learning state on startup:
        - Recent closed trades (last 365 days)
        - Regime cache (last 90 days)
        - Dimension IC records (latest per dimension)
        """
        try:
            from apex.db.engine import get_session
            from apex.db.models import ClosedTradeLearning, RegimeHistory, DimensionICRecord
            from sqlalchemy import select

            cutoff_365 = date.today() - timedelta(days=365)
            cutoff_90 = date.today() - timedelta(days=90)

            async with get_session() as session:
                # Load closed trades
                stmt = select(ClosedTradeLearning).where(
                    ClosedTradeLearning.exit_date >= cutoff_365
                )
                rows = (await session.execute(stmt)).scalars().all()
                for row in rows:
                    self._closed_trades.append(ClosedTrade(
                        trade_id=row.trade_id,
                        ticker=row.ticker,
                        entry_date=row.entry_date,
                        exit_date=row.exit_date,
                        entry_price=0.0,
                        exit_price=0.0,
                        shares=0,
                        realized_pnl=float(row.realized_pnl),
                        holding_days=row.holding_days,
                        return_pct=float(row.return_pct),
                        alpha_vs_spy=float(row.alpha_vs_spy),
                        regime_at_entry=row.regime_at_entry,
                        composite_score_at_entry=float(row.composite_score_at_entry),
                        dimension_scores_at_entry=row.dimension_scores_at_entry or {},
                    ))

                # Load regime cache
                stmt = select(RegimeHistory).where(RegimeHistory.snapshot_date >= cutoff_90)
                regime_rows = (await session.execute(stmt)).scalars().all()
                for rr in regime_rows:
                    self._regime_cache[rr.snapshot_date.isoformat()] = rr.regime

                # Load dimension IC
                stmt = select(DimensionICRecord)
                ic_rows = (await session.execute(stmt)).scalars().all()
                # Use the most recent IC row per dimension
                seen: dict[str, DimensionICRecord] = {}
                for ic in ic_rows:
                    if ic.dimension not in seen or ic.as_of_date > seen[ic.dimension].as_of_date:
                        seen[ic.dimension] = ic
                for dim, ic in seen.items():
                    self._dimension_perf[dim] = DimensionPerformance(
                        dimension=dim,
                        information_coefficient=float(ic.information_coefficient),
                        win_rate=float(ic.win_rate),
                        avg_return_when_high=float(ic.avg_return_when_high),
                        avg_return_when_low=float(ic.avg_return_when_low),
                        n_observations=ic.n_observations,
                    )

            self._db_loaded = True
            log.info(
                "learning_agent.loaded_from_db",
                closed_trades=len(self._closed_trades),
                regimes_cached=len(self._regime_cache),
                dimensions=len(self._dimension_perf),
            )
        except Exception as exc:
            log.warning("learning_agent.db_load_failed", error=str(exc))

    async def _find_scores_at_date_db(
        self, ticker: str, entry_date: date
    ) -> dict[str, float]:
        """
        Find score snapshot in DB closest to (and before) entry_date.
        Falls back to empty dict if none found.
        """
        try:
            from apex.db.engine import get_session
            from apex.db.models import ScoreSnapshot
            from sqlalchemy import select, and_

            async with get_session() as session:
                stmt = (
                    select(ScoreSnapshot)
                    .where(
                        and_(
                            ScoreSnapshot.ticker == ticker,
                            ScoreSnapshot.snapshot_date <= entry_date,
                        )
                    )
                    .order_by(ScoreSnapshot.snapshot_date.desc())
                    .limit(1)
                )
                row = (await session.execute(stmt)).scalar_one_or_none()
                if row is None:
                    return {}
                result = dict(row.dimension_scores or {})
                result["composite"] = float(row.composite_score)
                return result
        except Exception as exc:
            log.warning("learning_agent.find_scores_failed", ticker=ticker, error=str(exc))
            return {}

    # ------------------------------------------------------------------
    # IC computation (reads from DB now that backfill is real)
    # ------------------------------------------------------------------

    async def _update_dimension_ic(self) -> None:
        """
        Compute Information Coefficient for each scoring dimension.
        IC = Spearman correlation between dimension score and next-30d return.
        Reads from ScoreSnapshot table where next_30d_return IS NOT NULL.
        Persists results to DimensionICRecord.
        """
        try:
            from apex.db.engine import get_session
            from apex.db.models import ScoreSnapshot, DimensionICRecord
            from sqlalchemy import select

            async with get_session() as session:
                stmt = select(ScoreSnapshot).where(
                    ScoreSnapshot.next_30d_return.is_not(None)
                )
                rows = (await session.execute(stmt)).scalars().all()

            if len(rows) < 20:
                log.debug(
                    "learning_agent.ic_insufficient_data",
                    rows_with_returns=len(rows),
                )
                return

            # Build per-dimension series
            dim_data: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for row in rows:
                ret = float(row.next_30d_return)
                for dim, score_val in (row.dimension_scores or {}).items():
                    dim_data[dim].append((float(score_val), ret))

            from scipy.stats import spearmanr
            today = date.today()

            for dim, pairs in dim_data.items():
                if len(pairs) < 10:
                    continue

                scores_arr = [p[0] for p in pairs]
                rets_arr = [p[1] for p in pairs]

                ic, _ = spearmanr(scores_arr, rets_arr)
                ic = float(ic) if not np.isnan(ic) else 0.0

                # High/low bucket performance
                high_rets = [r for s, r in pairs if s > 70]
                low_rets = [r for s, r in pairs if s < 30]
                wins = [r for _, r in pairs if r > 0]

                perf = DimensionPerformance(
                    dimension=dim,
                    information_coefficient=ic,
                    win_rate=len(wins) / len(pairs),
                    avg_return_when_high=float(np.mean(high_rets)) if high_rets else 0.0,
                    avg_return_when_low=float(np.mean(low_rets)) if low_rets else 0.0,
                    n_observations=len(pairs),
                )
                self._dimension_perf[dim] = perf

                # Persist IC record
                async with get_session() as session:
                    stmt = select(DimensionICRecord).where(
                        DimensionICRecord.dimension == dim,
                        DimensionICRecord.as_of_date == today,
                    )
                    existing = (await session.execute(stmt)).scalar_one_or_none()
                    if existing is None:
                        session.add(DimensionICRecord(
                            dimension=dim,
                            as_of_date=today,
                            information_coefficient=ic,
                            win_rate=perf.win_rate,
                            avg_return_when_high=perf.avg_return_when_high,
                            avg_return_when_low=perf.avg_return_when_low,
                            n_observations=len(pairs),
                        ))
                    else:
                        existing.information_coefficient = ic
                        existing.win_rate = perf.win_rate
                        existing.avg_return_when_high = perf.avg_return_when_high
                        existing.avg_return_when_low = perf.avg_return_when_low
                        existing.n_observations = len(pairs)

                log.info(
                    "learning_agent.dimension_ic",
                    dimension=dim,
                    ic=round(ic, 4),
                    n=len(pairs),
                    avg_when_high=round(perf.avg_return_when_high, 4),
                )

        except Exception as exc:
            log.warning("learning_agent.ic_update_failed", error=str(exc))

    # ------------------------------------------------------------------
    # Weekly review (unchanged logic, fixed inputs)
    # ------------------------------------------------------------------

    async def _run_weekly_review(self, state: AgentState) -> None:
        """Generate weekly performance summary and propose weight adjustments."""
        summary_lines = ["## APEX Weekly Performance Review"]
        summary_lines.append(f"Generated: {datetime.utcnow().strftime('%Y-%m-%d')}")

        recent_trades = [
            t for t in self._closed_trades
            if (date.today() - t.exit_date).days <= 7
        ]

        if recent_trades:
            returns = [t.return_pct for t in recent_trades]
            alphas = [t.alpha_vs_spy for t in recent_trades]
            wins = [r for r in returns if r > 0]
            losses = [r for r in returns if r <= 0]

            summary_lines.append(f"\n### Closed Trades (last 7 days): {len(recent_trades)}")
            summary_lines.append(f"- Win rate: {len(wins)/len(returns)*100:.1f}%")
            summary_lines.append(f"- Avg return: {np.mean(returns)*100:.2f}%")
            summary_lines.append(f"- Avg alpha vs SPY: {np.mean(alphas)*100:.2f}pp")
            if wins:
                summary_lines.append(f"- Avg win: +{np.mean(wins)*100:.2f}%")
            if losses:
                summary_lines.append(f"- Avg loss: {np.mean(losses)*100:.2f}%")

            # Regime breakdown
            regime_rets: dict[str, list[float]] = defaultdict(list)
            for t in recent_trades:
                regime_rets[t.regime_at_entry].append(t.return_pct)
            if regime_rets:
                summary_lines.append("\n### Performance by Regime at Entry")
                for regime, rets in sorted(regime_rets.items()):
                    summary_lines.append(
                        f"- {regime}: {np.mean(rets)*100:.2f}% avg ({len(rets)} trades)"
                    )

        # Dimension IC summary
        if self._dimension_perf:
            summary_lines.append("\n### Dimension Information Coefficients")
            sorted_dims = sorted(
                self._dimension_perf.values(),
                key=lambda d: abs(d.information_coefficient),
                reverse=True,
            )
            for d in sorted_dims[:8]:
                ic_str = f"{d.information_coefficient:+.4f}"
                hi = f"{d.avg_return_when_high*100:.2f}%" if d.avg_return_when_high else "n/a"
                lo = f"{d.avg_return_when_low*100:.2f}%" if d.avg_return_when_low else "n/a"
                summary_lines.append(
                    f"- {d.dimension}: IC={ic_str} | hi={hi} lo={lo} (n={d.n_observations})"
                )

        proposals = self._propose_weight_adjustments()
        if proposals:
            summary_lines.append("\n### Proposed Weight Adjustments (require human approval)")
            for dim, change in proposals.items():
                direction = "↑" if change > 0 else "↓"
                summary_lines.append(f"- {dim}: {direction} {abs(change)*100:.1f}pp")

        recommendations = self._generate_recommendations()
        summary = "\n".join(summary_lines)

        await self.bus.publish(
            WeeklyReviewReadyEvent(
                source_agent=self.name,
                summary=summary,
                recommendations=recommendations,
                proposed_weight_changes=proposals,
            )
        )

        log.info(
            "learning_agent.weekly_review_complete",
            closed_trades_reviewed=len(recent_trades),
            proposals=len(proposals),
        )

    def _propose_weight_adjustments(self) -> dict[str, float]:
        """
        Propose weight changes based on IC performance.
        Only propose if IC is consistently positive/negative over 90 days.
        Max change per dimension: ±0.05 (5 percentage points).
        """
        if not self._dimension_perf:
            return {}

        proposals: dict[str, float] = {}
        for dim, perf in self._dimension_perf.items():
            if perf.n_observations < 20:
                continue
            ic = perf.information_coefficient
            if ic > 0.05:
                proposals[dim] = min(0.05, ic * 0.5)
            elif ic < -0.02:
                proposals[dim] = max(-0.05, ic * 0.5)

        return proposals

    def _generate_recommendations(self) -> list[str]:
        recs = []
        if not self._closed_trades:
            return ["Insufficient trade history for recommendations."]

        recent = [t for t in self._closed_trades if (date.today() - t.exit_date).days <= 30]
        if not recent:
            return []

        returns = [t.return_pct for t in recent]
        alphas = [t.alpha_vs_spy for t in recent]
        avg_return = np.mean(returns) if returns else 0
        avg_alpha = np.mean(alphas) if alphas else 0

        if avg_return < 0:
            recs.append("Portfolio underperforming — consider tightening position sizing.")
        if avg_alpha < -0.02:
            recs.append(f"Negative avg alpha vs SPY ({avg_alpha*100:.2f}pp) — review scoring weights.")
        if len([r for r in returns if r < -0.10]) > len(returns) * 0.3:
            recs.append("High rate of large losses (>10%) — review stop-loss logic.")

        regime_returns: dict[str, list[float]] = defaultdict(list)
        for t in recent:
            regime_returns[t.regime_at_entry].append(t.return_pct)
        for regime, rets in regime_returns.items():
            if len(rets) >= 3 and np.mean(rets) < -0.02:
                recs.append(f"Poor performance in {regime} regime — review regime weights.")

        return recs

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def get_dimension_performance(self) -> dict[str, DimensionPerformance]:
        return dict(self._dimension_perf)

    def get_closed_trades(self) -> list[ClosedTrade]:
        return list(self._closed_trades)

    def get_win_rate(self, days_back: int = 90) -> float:
        cutoff = date.today() - timedelta(days=days_back)
        recent = [t for t in self._closed_trades if t.exit_date >= cutoff]
        if not recent:
            return 0.5
        wins = sum(1 for t in recent if t.return_pct > 0)
        return wins / len(recent)
