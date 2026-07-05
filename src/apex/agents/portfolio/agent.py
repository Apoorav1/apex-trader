"""
APEX Portfolio Manager Agent

Triggered by ScoresReadyEvent. Runs portfolio optimization, applies
constraints, estimates turnover, and publishes TargetPortfolioReadyEvent.

Architecture:
  ScoresReadyEvent → PortfolioManagerAgent → TargetPortfolioReadyEvent
                                           ↓
                                    AgentState.target_portfolio
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import structlog

from apex.agents.portfolio.constraints import ConstraintEnforcer, PortfolioConstraints
from apex.agents.portfolio.optimizer import OptimizationError, PortfolioOptimizer
from apex.core.agent import AgentState, BaseAgent
from apex.core.config import SystemConfig
from apex.core.events import (
    ScoresReadyEvent,
    TargetPortfolioReadyEvent,
)
from apex.core.types import (
    AccountInfo,
    CompositeScore,
    MarketDataSnapshot,
    TargetPortfolio,
)

log = structlog.get_logger(__name__)

_TRADING_DAYS = 252
_MIN_RETURN_ROWS = 20  # minimum daily return rows to attempt optimization


class PortfolioManagerAgent(BaseAgent):
    """
    Portfolio Manager Agent.

    Responsibilities:
      - Receive composite scores from ScoringAgent
      - Build/update returns history from OHLCV data
      - Run portfolio optimizer (BL → risk_parity → equal_weight)
      - Apply portfolio constraints
      - Compute estimated rebalance turnover
      - Publish TargetPortfolioReadyEvent with results
    """

    name = "portfolio_manager"
    description = "Constructs target portfolio weights via Black-Litterman optimization"

    def __init__(self, config: SystemConfig | None = None, bus: Any = None) -> None:
        super().__init__(config=config, bus=bus)
        self._optimizer = PortfolioOptimizer()
        self._enforcer = ConstraintEnforcer()
        self._last_scores_event: ScoresReadyEvent | None = None

    # ------------------------------------------------------------------
    # Setup / Event Subscription
    # ------------------------------------------------------------------

    async def setup(self) -> None:
        """Subscribe to scoring events."""
        self.bus.subscribe(ScoresReadyEvent, self._on_scores_ready)
        self.log.info("portfolio_manager.setup_complete")

    async def _on_scores_ready(self, event: ScoresReadyEvent) -> None:
        """Cache the most recent scores event for use in run()."""
        self._last_scores_event = event
        self.log.debug(
            "portfolio_manager.scores_received",
            n_scores=len(event.scores),
            regime=event.regime.value,
        )

    # ------------------------------------------------------------------
    # Main Run
    # ------------------------------------------------------------------

    async def run(self, state: AgentState) -> AgentState:
        """
        Execute one optimization cycle.

        Reads:  state.scores, state.market_snapshot
        Writes: state.target_portfolio
        Emits:  TargetPortfolioReadyEvent
        """
        if self._halted:
            self.log.warning("portfolio_manager.halted_skip")
            return state

        start = self._begin_run(state.correlation_id)

        try:
            # ── 1. Get scores ─────────────────────────────────────────
            scores: dict[str, CompositeScore] = state.scores or {}
            if not scores and self._last_scores_event:
                scores = self._last_scores_event.scores or {}

            if not scores:
                state.add_warning(self.name, "No composite scores available; skipping optimization")
                self.log.warning("portfolio_manager.no_scores")
                return state

            # ── 2. Build returns history ──────────────────────────────
            snapshot: MarketDataSnapshot | None = state.market_snapshot
            returns_history = self._build_returns_history(snapshot, list(scores.keys()))

            if returns_history.empty or len(returns_history) < _MIN_RETURN_ROWS:
                state.add_warning(
                    self.name,
                    f"Insufficient return history ({len(returns_history)} rows); "
                    "falling back to equal-weight",
                )
                returns_history = pd.DataFrame()  # optimizer will use equal_weight

            # ── 3. Extract current portfolio weights ──────────────────
            current_weights = self._extract_current_weights(snapshot)

            # ── 4. Build constraints ──────────────────────────────────
            constraints = self._build_constraints()

            # ── 5. Determine optimization method ─────────────────────
            method = self.config.optimization.method

            # ── 6. Run optimizer ──────────────────────────────────────
            self.log.info(
                "portfolio_manager.optimizing",
                n_scores=len(scores),
                n_return_rows=len(returns_history),
                method=method,
            )

            try:
                target = self._optimizer.optimize(
                    scores=scores,
                    returns_history=returns_history,
                    current_weights=current_weights,
                    constraints=constraints,
                    method=method,
                )
            except OptimizationError as exc:
                state.add_error(self.name, f"All optimization methods failed: {exc}")
                self.log.error("portfolio_manager.optimization_failed", error=str(exc))
                self._record_error(str(exc))
                return state

            # ── 7. Build sector map from snapshot ────────────────────
            sector_map = self._build_sector_map(snapshot, list(target.weights.keys()))

            # ── 8. Apply constraints ──────────────────────────────────
            score_floats = {
                t: cs.composite for t, cs in scores.items()
            }
            enforced_weights = self._enforcer.apply(
                weights=target.weights,
                constraints=constraints,
                sector_map=sector_map,
                current_weights=current_weights,
                scores=score_floats,
            )

            if not enforced_weights:
                state.add_warning(
                    self.name,
                    "Constraint enforcer returned empty weights; no rebalance this cycle"
                )
                self.log.warning("portfolio_manager.empty_after_constraints")
                return state

            # ── 9. Validate constraints ───────────────────────────────
            violations = self._enforcer.validate(enforced_weights, constraints, sector_map)
            if violations:
                for v in violations:
                    state.add_warning(self.name, f"Constraint violation: {v}")
                self.log.warning(
                    "portfolio_manager.constraint_violations",
                    violations=violations,
                )

            # ── 10. Build final TargetPortfolio ───────────────────────
            constrained_target = TargetPortfolio(
                weights=enforced_weights,
                method=target.method,
                expected_return=target.expected_return,
                expected_volatility=target.expected_volatility,
                expected_sharpe=target.expected_sharpe,
                generated_at=datetime.utcnow(),
                confidence=target.confidence,
            )

            # ── 11. Compute turnover ──────────────────────────────────
            estimated_turnover = self._enforcer.compute_turnover(
                enforced_weights, current_weights
            )

            nav = self._extract_nav(snapshot)
            rebalance_required = estimated_turnover > 0.005  # ignore trivial drift

            self.log.info(
                "portfolio_manager.target_ready",
                n_positions=len(enforced_weights),
                method=target.method,
                estimated_turnover=round(estimated_turnover, 4),
                nav=nav,
                rebalance_required=rebalance_required,
            )

            # ── 12. Update state ──────────────────────────────────────
            state.target_portfolio = constrained_target

            # ── 13. Publish event ─────────────────────────────────────
            event = TargetPortfolioReadyEvent(
                source_agent=self.name,
                correlation_id=state.correlation_id or constrained_target.generated_at,
                target=constrained_target,
                current_nav=nav,
                rebalance_required=rebalance_required,
                estimated_turnover=estimated_turnover,
                method_used=target.method,
            )
            await self.bus.publish(event)

        except Exception as exc:
            error_msg = f"Unexpected error in portfolio manager: {exc}"
            self.log.error("portfolio_manager.unexpected_error", error=str(exc), exc_info=True)
            state.add_error(self.name, error_msg)
            self._record_error(error_msg)
        finally:
            self._end_run(start, state.correlation_id)

        return state

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_returns_history(
        self,
        snapshot: MarketDataSnapshot | None,
        tickers: list[str],
    ) -> pd.DataFrame:
        """
        Build a DataFrame of daily returns from OHLCV data in the snapshot.

        Returns a DataFrame with columns=tickers and rows=trading days (up to 252).
        Falls back to empty DataFrame if OHLCV data is unavailable.
        """
        if snapshot is None or not snapshot.ohlcv:
            log.debug("portfolio_manager.no_ohlcv_in_snapshot")
            return pd.DataFrame()

        series_map: dict[str, pd.Series] = {}

        for ticker in tickers:
            ohlcv = snapshot.ohlcv.get(ticker)
            if ohlcv is None or ohlcv.empty:
                continue

            # Normalize column names (may be 'close' or 'Close' or 'Adj Close')
            close_col = self._find_close_column(ohlcv)
            if close_col is None:
                continue

            close_prices = ohlcv[close_col].dropna()
            if len(close_prices) < 2:
                continue

            # Compute log returns (more numerically stable for covariance)
            rets = np.log(close_prices / close_prices.shift(1)).dropna()
            series_map[ticker] = rets.tail(_TRADING_DAYS)

        if not series_map:
            return pd.DataFrame()

        df = pd.DataFrame(series_map)
        df = df.sort_index()

        # Keep last 252 rows (1 trading year)
        df = df.tail(_TRADING_DAYS)

        log.debug(
            "portfolio_manager.returns_built",
            n_tickers=len(df.columns),
            n_rows=len(df),
        )
        return df

    def _find_close_column(self, df: pd.DataFrame) -> str | None:
        """Find the close price column in an OHLCV DataFrame (case-insensitive)."""
        for col in df.columns:
            if str(col).lower() in ("close", "adj close", "adjusted_close", "adj_close"):
                return col
        # Last resort: return last numeric column
        numeric_cols = df.select_dtypes(include=[float, int]).columns.tolist()
        return numeric_cols[-1] if numeric_cols else None

    def _extract_current_weights(
        self,
        snapshot: MarketDataSnapshot | None,
    ) -> dict[str, float]:
        """Extract current portfolio weights from the snapshot's account info."""
        if snapshot is None:
            return {}

        # The snapshot doesn't directly carry AccountInfo, but positions may be
        # attached via a subclass or extra attribute. Return empty dict gracefully.
        # In a full implementation, the orchestrator injects AccountInfo separately.
        return {}

    def _extract_nav(self, snapshot: MarketDataSnapshot | None) -> float:
        """Extract current NAV from snapshot or config."""
        if snapshot is None:
            return self.config.portfolio.initial_capital
        return self.config.portfolio.initial_capital

    def _build_constraints(self) -> PortfolioConstraints:
        """Construct PortfolioConstraints from system config."""
        pc = self.config.portfolio
        return PortfolioConstraints(
            max_position_size=pc.max_position_size,
            min_position_size=pc.min_position_size,
            max_sector_exposure=pc.max_sector_exposure,
            min_positions=pc.min_positions,
            max_positions=pc.max_positions,
            max_cash=pc.max_cash,
            min_cash=pc.min_cash,
            max_turnover_per_cycle=pc.max_turnover_per_cycle,
            long_only=True,
        )

    def _build_sector_map(
        self,
        snapshot: MarketDataSnapshot | None,
        tickers: list[str],
    ) -> dict[str, str]:
        """
        Build ticker→sector mapping from fundamentals data.
        Falls back to 'unknown' for tickers missing fundamentals.
        """
        if snapshot is None or not snapshot.fundamentals:
            return {t: "unknown" for t in tickers}

        sector_map: dict[str, str] = {}
        for ticker in tickers:
            fund = snapshot.fundamentals.get(ticker)
            if fund and fund.sector:
                sector_map[ticker] = fund.sector
            else:
                sector_map[ticker] = "unknown"

        return sector_map
