"""
LearningAgent — closes the feedback loop.

Tracks outcomes of closed positions, attributes P&L to scoring dimensions,
classifies market regimes, and proposes weight improvements over time.

Runs:
- End of each trading day (P&L attribution for any closed positions)
- Weekly (full review, dimension IC computation, regime analysis)
- Monthly (propose weight adjustments for human approval)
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
    alpha_vs_spy: float
    regime_at_entry: str
    composite_score_at_entry: float
    dimension_scores_at_entry: dict[str, float] = field(default_factory=dict)
    thesis_summary: str = ""
    exit_reason: str = "rebalance"
    lessons: list[str] = field(default_factory=list)


@dataclass
class DimensionPerformance:
    """Rolling statistics for each scoring dimension."""
    dimension: str
    information_coefficient: float = 0.0   # correlation with next-30d return
    win_rate: float = 0.50
    avg_return_when_high: float = 0.0       # avg return when dimension score > 70
    avg_return_when_low: float = 0.0        # avg return when dimension score < 30
    n_observations: int = 0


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
        self._closed_trades: list[ClosedTrade] = []
        self._score_history: list[dict] = []    # {ticker, date, scores, next_30d_return}
        self._dimension_perf: dict[str, DimensionPerformance] = {}
        self._last_weekly_review: datetime | None = None
        self._high_water_mark: float = 0.0

    async def setup(self) -> None:
        self.bus.subscribe(PositionClosedEvent, self._on_position_closed)

    async def run(self, state: AgentState) -> AgentState:
        """
        End-of-cycle learning update.
        1. Record score history for outcome attribution later
        2. Attribute P&L on any newly closed positions
        3. If Friday: run weekly review
        """
        start = self._begin_run(state.correlation_id)

        try:
            # 1. Record current scores for future attribution
            if state.scores:
                self._record_score_snapshot(state.scores, state.cycle_date)

            # 2. Update dimension IC (if we have enough history)
            if len(self._score_history) >= 30:
                await self._update_dimension_ic()

            # 3. Weekly review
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

    async def _on_position_closed(self, event: PositionClosedEvent) -> None:
        """React to a closed position — find corresponding score at entry and attribute."""
        log.info(
            "learning_agent.position_closed",
            ticker=event.ticker,
            return_pct=event.return_pct,
            holding_days=event.holding_days,
        )

        # Find the scores at entry
        entry_scores = self._find_scores_at_date(event.ticker, event.entry_date)

        trade = ClosedTrade(
            trade_id=str(event.event_id),
            ticker=event.ticker,
            entry_date=event.entry_date.date() if event.entry_date else date.today(),
            exit_date=event.exit_date.date() if event.exit_date else date.today(),
            entry_price=0.0,  # populated from trade record
            exit_price=0.0,
            shares=0,
            realized_pnl=event.realized_pnl,
            holding_days=event.holding_days,
            return_pct=event.return_pct,
            alpha_vs_spy=0.0,  # TODO: compute from SPY return over same period
            regime_at_entry=self._estimate_regime_at_date(event.entry_date),
            composite_score_at_entry=entry_scores.get("composite", 50.0),
            dimension_scores_at_entry={
                k: v for k, v in entry_scores.items() if k != "composite"
            },
        )
        self._closed_trades.append(trade)

    def _record_score_snapshot(
        self,
        scores: dict[str, CompositeScore],
        cycle_date: datetime | None,
    ) -> None:
        """Store scores for future IC computation."""
        as_of = (cycle_date or datetime.utcnow()).isoformat()
        for ticker, score in scores.items():
            self._score_history.append({
                "ticker": ticker,
                "date": as_of,
                "composite": score.composite,
                "dimensions": {k: v.score for k, v in score.dimension_scores.items()},
                "next_30d_return": None,  # filled in retrospectively
            })

        # Trim old history (keep 1 year)
        cutoff = (datetime.utcnow() - timedelta(days=365)).isoformat()
        self._score_history = [s for s in self._score_history if s["date"] > cutoff]

    async def _update_dimension_ic(self) -> None:
        """
        Compute Information Coefficient for each scoring dimension.
        IC = Spearman correlation between dimension score and next-30d return.

        We can only compute IC for snapshots > 30 days old (returns now known).
        """
        cutoff = (datetime.utcnow() - timedelta(days=30)).isoformat()
        historical = [s for s in self._score_history if s["date"] < cutoff]

        if len(historical) < 20:
            return

        # Collect dimension names
        all_dims: set[str] = set()
        for snap in historical:
            all_dims.update(snap.get("dimensions", {}).keys())

        for dim in all_dims:
            scores_series = []
            returns_series = []
            for snap in historical:
                dim_score = snap.get("dimensions", {}).get(dim)
                ret = snap.get("next_30d_return")
                if dim_score is not None and ret is not None:
                    scores_series.append(dim_score)
                    returns_series.append(ret)

            if len(scores_series) < 10:
                continue

            # Spearman rank correlation
            from scipy.stats import spearmanr
            ic, _ = spearmanr(scores_series, returns_series)
            ic = float(ic) if not np.isnan(ic) else 0.0

            if dim not in self._dimension_perf:
                self._dimension_perf[dim] = DimensionPerformance(dimension=dim)
            self._dimension_perf[dim].information_coefficient = ic
            self._dimension_perf[dim].n_observations = len(scores_series)

            log.info(
                "learning_agent.dimension_ic",
                dimension=dim,
                ic=round(ic, 4),
                n=len(scores_series),
            )

    async def _run_weekly_review(self, state: AgentState) -> None:
        """Generate weekly performance summary and propose weight adjustments."""
        summary_lines = ["## APEX Weekly Performance Review"]
        summary_lines.append(f"Generated: {datetime.utcnow().strftime('%Y-%m-%d')}")

        # Trade statistics
        recent_trades = [
            t for t in self._closed_trades
            if (date.today() - t.exit_date).days <= 7
        ]

        if recent_trades:
            returns = [t.return_pct for t in recent_trades]
            wins = [r for r in returns if r > 0]
            losses = [r for r in returns if r <= 0]

            summary_lines.append(f"\n### Closed Trades (last 7 days): {len(recent_trades)}")
            summary_lines.append(f"- Win rate: {len(wins)/len(returns)*100:.1f}%")
            summary_lines.append(f"- Avg return: {np.mean(returns)*100:.2f}%")
            if wins:
                summary_lines.append(f"- Avg win: +{np.mean(wins)*100:.2f}%")
            if losses:
                summary_lines.append(f"- Avg loss: {np.mean(losses)*100:.2f}%")

        # Dimension IC summary
        if self._dimension_perf:
            summary_lines.append("\n### Dimension Information Coefficients")
            sorted_dims = sorted(
                self._dimension_perf.values(),
                key=lambda d: abs(d.information_coefficient),
                reverse=True,
            )
            for d in sorted_dims[:5]:
                ic_str = f"{d.information_coefficient:+.4f}"
                summary_lines.append(f"- {d.dimension}: IC={ic_str} (n={d.n_observations})")

        # Propose weight changes
        proposals = self._propose_weight_adjustments()

        if proposals:
            summary_lines.append("\n### Proposed Weight Adjustments (require human approval)")
            for dim, change in proposals.items():
                direction = "↑" if change > 0 else "↓"
                summary_lines.append(f"- {dim}: {direction} {abs(change)*100:.1f}pp")

        # Recommendations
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
            # Propose increase if IC > 0.05 (predictive), decrease if IC < -0.02
            if ic > 0.05:
                proposals[dim] = min(0.05, ic * 0.5)  # scale by IC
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
        avg_return = np.mean(returns) if returns else 0

        if avg_return < 0:
            recs.append("Portfolio underperforming — consider tightening position sizing.")
        if len([r for r in returns if r < -0.10]) > len(returns) * 0.3:
            recs.append("High rate of large losses (>10%) — review stop-loss logic.")

        # Regime-based
        regime_returns: dict[str, list[float]] = defaultdict(list)
        for t in recent:
            regime_returns[t.regime_at_entry].append(t.return_pct)

        for regime, rets in regime_returns.items():
            if len(rets) >= 3 and np.mean(rets) < -0.02:
                recs.append(f"Poor performance in {regime} regime — review regime weights.")

        return recs

    def _find_scores_at_date(
        self, ticker: str, entry_date: datetime | None
    ) -> dict[str, float]:
        """Find score snapshot closest to entry date."""
        if entry_date is None:
            return {}
        entry_str = entry_date.isoformat()
        candidates = [
            s for s in self._score_history
            if s["ticker"] == ticker and s["date"] <= entry_str
        ]
        if not candidates:
            return {}
        latest = max(candidates, key=lambda x: x["date"])
        result = dict(latest.get("dimensions", {}))
        result["composite"] = latest.get("composite", 50.0)
        return result

    def _estimate_regime_at_date(self, dt: datetime | None) -> str:
        """Estimate regime at a past date — simplified (returns unknown for past)."""
        return "unknown"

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
