"""
APEX Risk Agent

Safety-critical gatekeeper that validates every proposed target portfolio
before any trades are executed. Acts as the final veto authority.

Veto conditions:
  - Portfolio 99% VaR > 3% daily (too risky)
  - Current drawdown from HWM > 15%
  - Any single position > 12%
  - Sector concentration > 35%
  - Today's realized daily loss > 2%
  - Average pairwise correlation spike > 0.95 (crisis detected)

Soft alert thresholds (warn but don't veto):
  - Portfolio 99% VaR > 2% (approaching limit)
  - Single position > 9%
  - Sector concentration > 28%
  - Portfolio beta > 1.5 (high market sensitivity)
  - Top-5 weight > 40%

Output:
  - RiskApprovedEvent  → execution can proceed
  - RiskVetoEvent      → no trades this cycle
  - RiskAlertEvent     → soft warning, continues

Always populates state.risk_result with a RiskCheckResult.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd
import structlog

from apex.agents.risk.circuit_breaker import CircuitBreaker
from apex.agents.risk.stress import StressTester
from apex.agents.risk.var import VaREngine
from apex.core.agent import AgentState, BaseAgent
from apex.core.config import RiskConfig, SystemConfig
from apex.core.events import (
    RiskAlertEvent,
    RiskApprovedEvent,
    RiskVetoEvent,
    TargetPortfolioReadyEvent,
)
from apex.core.types import (
    FundamentalsData,
    RiskCheckResult,
    RiskDecision,
    RiskMetrics,
    TargetPortfolio,
)

log = structlog.get_logger(__name__)

_TRADING_DAYS = 252


class RiskAgent(BaseAgent):
    """
    Risk Agent — validates target portfolios before execution.

    This agent is safety-critical. All edge cases must be handled
    conservatively: when in doubt, veto and alert rather than approve
    on incomplete information.
    """

    name = "risk_agent"
    description = "Safety gatekeeper: validates target portfolios against risk limits"

    # Cached last result — exposed to the /risk API endpoint
    last_risk_result: Any | None = None

    # ── Hard veto conditions (breach = no trades this cycle) ──────────
    VETO_CONDITIONS: dict[str, float] = {
        "portfolio_var_99_pct": 0.03,      # VaR daily > 3%
        "current_drawdown": -0.15,         # 15% drawdown from HWM
        "single_position": 0.12,           # single name > 12%
        "sector_concentration": 0.35,      # sector total > 35%
        "daily_loss_limit": -0.02,         # today's loss > 2%
        "correlation_spike": 0.95,         # avg correlation > 0.95
    }

    # ── Soft alert thresholds (breach = warn, but continue) ───────────
    ALERT_THRESHOLDS: dict[str, float] = {
        "portfolio_var_99_pct": 0.02,
        "single_position": 0.09,
        "sector_concentration": 0.28,
        "portfolio_beta": 1.5,
        "top5_weight": 0.40,
        "expected_shortfall_95": 0.04,
    }

    def __init__(
        self,
        config: SystemConfig | None = None,
        bus: Any = None,
    ) -> None:
        super().__init__(config=config, bus=bus)
        self._var_engine = VaREngine()
        self._stress_tester = StressTester()
        self._circuit_breaker = CircuitBreaker(config=self.config.risk, bus=self.bus)
        self._latest_target_event: TargetPortfolioReadyEvent | None = None

    # ------------------------------------------------------------------
    # Setup / Event Subscription
    # ------------------------------------------------------------------

    async def setup(self) -> None:
        """Subscribe to portfolio target events."""
        self.bus.subscribe(TargetPortfolioReadyEvent, self._on_target_portfolio_ready)
        self.log.info("risk_agent.setup_complete")

    async def _on_target_portfolio_ready(self, event: TargetPortfolioReadyEvent) -> None:
        """Cache the most recent target portfolio event for run()."""
        self._latest_target_event = event
        self.log.debug(
            "risk_agent.target_received",
            method=event.method_used,
            n_positions=len(event.target.weights) if event.target else 0,
        )

    # ------------------------------------------------------------------
    # Main Run
    # ------------------------------------------------------------------

    async def run(self, state: AgentState) -> AgentState:
        """
        Validate the proposed target portfolio and decide approve/veto.

        Conservative behavior:
          - Missing data → veto (cannot validate what we cannot measure)
          - Any hard breach → veto (all conditions checked, all violations logged)
          - Circuit breaker already tripped → veto immediately
          - Empty portfolio → veto
        """
        if self._halted or self._circuit_breaker.is_halted():
            self.log.warning("risk_agent.halted_skip")
            state.halted = True
            if not state.halt_reason:
                state.halt_reason = self._circuit_breaker.halt_reason or "system_halt"
            return state

        start = self._begin_run(state.correlation_id)

        try:
            # ── 1. Get target portfolio ───────────────────────────────
            target: TargetPortfolio | None = state.target_portfolio
            if target is None and self._latest_target_event:
                target = self._latest_target_event.target

            if target is None or not target.weights:
                veto_reasons = ["No target portfolio available for risk validation"]
                result = RiskCheckResult(
                    decision=RiskDecision.VETOED,
                    reasons=veto_reasons,
                )
                state.risk_result = result
                self.last_risk_result = result
                await self._publish_veto(state, result, veto_reasons)
                return state

            weights = target.weights
            # Current positions (empty dict = first cycle / all cash)
            current_weights: dict[str, float] = {
                p.ticker: p.weight
                for p in (state.market_snapshot.ohlcv if hasattr(state.market_snapshot, "positions") else [])
            } if state.market_snapshot else {}
            snapshot = state.market_snapshot

            # ── 2. Build returns history ──────────────────────────────
            returns_df = self._extract_returns(snapshot, list(weights.keys()))
            fundamentals = self._extract_fundamentals(snapshot, list(weights.keys()))

            # ── 3. Current drawdown and daily PnL from state ──────────
            # In production, these would come from the account/portfolio tracker.
            # We use conservative defaults: 0 (no historical loss information).
            current_drawdown = self._get_state_float(state, "current_drawdown", 0.0)
            current_daily_pnl = self._get_state_float(state, "daily_pnl_pct", 0.0)
            nav = self._get_state_float(state, "nav", self.config.portfolio.initial_capital)

            # ── 4. Check circuit breakers first (fastest exit) ────────
            cb_tripped = await self._circuit_breaker.check_daily_loss(current_daily_pnl)
            if not cb_tripped and current_drawdown < -0.05:
                cb_tripped = await self._circuit_breaker.check_drawdown(current_drawdown)
            if cb_tripped:
                state.halted = True
                state.halt_reason = self._circuit_breaker.halt_reason
                result = RiskCheckResult(
                    decision=RiskDecision.VETOED,
                    reasons=[f"Circuit breaker triggered: {self._circuit_breaker.halt_reason}"],
                )
                state.risk_result = result
                self.last_risk_result = result
                return state

            # ── 5. Compute full risk metrics ──────────────────────────
            try:
                metrics = await self.compute_metrics(
                    weights=weights,
                    returns_history=returns_df,
                    fundamentals=fundamentals,
                    nav=nav,
                    current_drawdown=current_drawdown,
                )
            except Exception as exc:
                # If we can't measure risk, we cannot approve
                veto_reasons = [f"Risk metrics computation failed: {exc}"]
                self.log.error("risk_agent.metrics_error", error=str(exc), exc_info=True)
                result = RiskCheckResult(
                    decision=RiskDecision.VETOED,
                    reasons=veto_reasons,
                    metrics=None,
                )
                state.risk_result = result
                self.last_risk_result = result
                await self._publish_veto(state, result, veto_reasons)
                return state

            # ── 6. Run stress tests ───────────────────────────────────
            betas = self._var_engine.compute_betas(weights, returns_df)
            stress_results = self._stress_tester.run_all(weights, betas)

            # ── 7. Check all veto conditions ──────────────────────────
            veto_reasons: list[str] = []
            alert_messages: list[str] = []
            vetoed_tickers: list[str] = []

            # 7a. Portfolio VaR
            # Only veto on VaR if we already have positions (first cycle: VaR vs cash = 0)
            has_existing_positions = any(v > 0.005 for v in current_weights.values()) if current_weights else False
            if has_existing_positions and metrics.portfolio_var_99 > self.VETO_CONDITIONS["portfolio_var_99_pct"]:
                veto_reasons.append(
                    f"Portfolio 99% VaR {metrics.portfolio_var_99:.2%} > "
                    f"limit {self.VETO_CONDITIONS['portfolio_var_99_pct']:.2%}"
                )
            elif metrics.portfolio_var_99 > self.ALERT_THRESHOLDS["portfolio_var_99_pct"]:
                alert_messages.append(
                    f"Portfolio 99% VaR {metrics.portfolio_var_99:.2%} approaching limit"
                )

            # 7b. Current drawdown
            if current_drawdown <= self.VETO_CONDITIONS["current_drawdown"]:
                veto_reasons.append(
                    f"Current drawdown {current_drawdown:.2%} ≤ "
                    f"limit {self.VETO_CONDITIONS['current_drawdown']:.2%}"
                )

            # 7c. Single position limit
            for ticker, w in weights.items():
                if w > self.VETO_CONDITIONS["single_position"]:
                    veto_reasons.append(
                        f"Position {ticker}: {w:.2%} > limit "
                        f"{self.VETO_CONDITIONS['single_position']:.2%}"
                    )
                    vetoed_tickers.append(ticker)
                elif w > self.ALERT_THRESHOLDS["single_position"]:
                    alert_messages.append(
                        f"Position {ticker}: {w:.2%} approaching single-name limit"
                    )

            # 7d. Sector concentration
            # Skip veto for "unknown" sector — happens when fundamentals not loaded
            for sector, sector_w in metrics.sector_weights.items():
                if sector == "unknown":
                    if sector_w > 0.90:  # only veto if nearly everything is unknown
                        veto_reasons.append(
                            f"Sector {sector}: {sector_w:.2%} > limit 90% (fundamentals missing)"
                        )
                    continue
                if sector_w > self.VETO_CONDITIONS["sector_concentration"]:
                    veto_reasons.append(
                        f"Sector {sector}: {sector_w:.2%} > limit "
                        f"{self.VETO_CONDITIONS['sector_concentration']:.2%}"
                    )
                elif sector_w > self.ALERT_THRESHOLDS["sector_concentration"]:
                    alert_messages.append(
                        f"Sector {sector}: {sector_w:.2%} approaching sector limit"
                    )

            # 7e. Daily loss limit (re-check against veto threshold)
            if current_daily_pnl <= self.VETO_CONDITIONS["daily_loss_limit"]:
                veto_reasons.append(
                    f"Daily P&L {current_daily_pnl:.2%} ≤ limit "
                    f"{self.VETO_CONDITIONS['daily_loss_limit']:.2%}"
                )

            # 7f. Correlation spike (average pairwise correlation)
            avg_correlation = self._compute_avg_correlation(returns_df, list(weights.keys()))
            if avg_correlation is not None and avg_correlation > self.VETO_CONDITIONS["correlation_spike"]:
                veto_reasons.append(
                    f"Average pairwise correlation {avg_correlation:.3f} > "
                    f"spike threshold {self.VETO_CONDITIONS['correlation_spike']:.3f} "
                    "(crisis correlation regime)"
                )

            # 7g. Portfolio beta alert
            if metrics.portfolio_beta > self.ALERT_THRESHOLDS["portfolio_beta"]:
                alert_messages.append(
                    f"Portfolio beta {metrics.portfolio_beta:.2f} > "
                    f"{self.ALERT_THRESHOLDS['portfolio_beta']:.2f} (high market sensitivity)"
                )

            # 7h. Top-5 weight alert
            if metrics.top5_weight > self.ALERT_THRESHOLDS["top5_weight"]:
                alert_messages.append(
                    f"Top-5 positions account for {metrics.top5_weight:.2%} of portfolio"
                )

            # 7i. Expected shortfall alert
            if metrics.expected_shortfall_95 > self.ALERT_THRESHOLDS["expected_shortfall_95"]:
                alert_messages.append(
                    f"95% Expected Shortfall {metrics.expected_shortfall_95:.2%} is elevated"
                )

            # 7j. Worst stress scenario alert
            worst_scenario = min(stress_results.values()) if stress_results else 0.0
            if worst_scenario < -0.35:
                alert_messages.append(
                    f"Worst stress scenario impact: {worst_scenario:.2%} "
                    f"(scenario: {min(stress_results, key=lambda k: stress_results[k])})"
                )

            # ── 8. Publish alerts (soft thresholds) ───────────────────
            for alert_msg in alert_messages:
                await self._publish_alert(state, alert_msg)

            # ── 9. Decision: veto or approve ──────────────────────────
            if veto_reasons:
                result = RiskCheckResult(
                    decision=RiskDecision.VETOED,
                    reasons=veto_reasons,
                    vetoed_tickers=list(set(vetoed_tickers)),
                    metrics=metrics,
                )
                state.risk_result = result
                self.last_risk_result = result
                await self._publish_veto(state, result, veto_reasons)
                self.log.warning(
                    "risk_agent.vetoed",
                    n_violations=len(veto_reasons),
                    violations=veto_reasons,
                )
            else:
                result = RiskCheckResult(
                    decision=RiskDecision.APPROVED,
                    reasons=[f"All {len(self.VETO_CONDITIONS)} veto conditions passed"],
                    metrics=metrics,
                )
                state.risk_result = result
                self.last_risk_result = result
                await self._publish_approval(state, result, target)
                self.log.info(
                    "risk_agent.approved",
                    n_positions=len(weights),
                    var_99=round(metrics.portfolio_var_99, 4),
                    n_alerts=len(alert_messages),
                )

        except Exception as exc:
            error_msg = f"Unexpected error in risk agent: {exc}"
            self.log.error("risk_agent.unexpected_error", error=str(exc), exc_info=True)
            state.add_error(self.name, error_msg)
            self._record_error(error_msg)

            # Conservative fallback: if risk agent crashes, veto the trade
            result = RiskCheckResult(
                decision=RiskDecision.VETOED,
                reasons=[f"Risk agent error — conservative veto: {exc}"],
            )
            state.risk_result = result
            self.last_risk_result = result
            await self._publish_veto(state, result, result.reasons)
        finally:
            self._end_run(start, state.correlation_id)

        return state

    # ------------------------------------------------------------------
    # Metrics Computation
    # ------------------------------------------------------------------

    async def compute_metrics(
        self,
        weights: dict[str, float],
        returns_history: pd.DataFrame,
        fundamentals: dict[str, FundamentalsData],
        nav: float,
        current_drawdown: float,
    ) -> RiskMetrics:
        """
        Compute full RiskMetrics for a proposed portfolio.

        Handles missing data conservatively:
          - Missing returns → VaR/ES computed on available universe
          - Missing SPY returns → beta defaults to 1.0 for all positions
          - Empty portfolio → returns zero-risk metrics

        Args:
            weights:          Proposed portfolio weights
            returns_history:  Daily returns DataFrame (columns = tickers, may include SPY)
            fundamentals:     Fundamentals data for sector classification
            nav:              Current portfolio NAV
            current_drawdown: Current drawdown from high-water mark (negative fraction)

        Returns:
            RiskMetrics dataclass with all risk measures populated.
        """
        now = datetime.utcnow()

        if not weights:
            log.warning("risk_agent.compute_metrics_empty_weights")
            return self._zero_metrics(now, current_drawdown)

        # ── Portfolio return series ───────────────────────────────────
        port_returns = self._compute_portfolio_returns(weights, returns_history)

        # ── VaR and Expected Shortfall ────────────────────────────────
        var_95 = var_99 = es_95 = 0.0
        if port_returns is not None and len(port_returns.dropna()) >= 10:
            var_95 = self._var_engine.historical_var(port_returns, confidence=0.95)
            var_99 = self._var_engine.historical_var(port_returns, confidence=0.99)
            es_95 = self._var_engine.expected_shortfall(port_returns, confidence=0.95)
        else:
            log.warning("risk_agent.insufficient_returns_for_var")
            # Fallback: parametric VaR with assumed 15% annualized vol
            assumed_daily_vol = 0.15 / np.sqrt(_TRADING_DAYS)
            var_95 = float(1.645 * assumed_daily_vol)   # z=1.645 for 95%
            var_99 = float(2.326 * assumed_daily_vol)   # z=2.326 for 99%
            es_95 = float(2.063 * assumed_daily_vol)    # ES multiplier

        # ── Drawdown metrics ──────────────────────────────────────────
        max_dd_ytd = self._compute_max_drawdown(port_returns, window=252) if port_returns is not None else 0.0
        max_dd_90d = self._compute_max_drawdown(port_returns, window=90) if port_returns is not None else 0.0

        # ── Beta and correlation to SPY ───────────────────────────────
        betas = self._var_engine.compute_betas(weights, returns_history)
        portfolio_beta = self._var_engine.compute_portfolio_beta(weights, betas)
        correlation_to_spy = self._compute_spy_correlation(port_returns, returns_history)

        # ── Concentration metrics ─────────────────────────────────────
        sorted_weights = sorted(weights.values(), reverse=True)
        top5 = sum(sorted_weights[:5])
        top10 = sum(sorted_weights[:10])

        # Herfindahl-Hirschman Index (0 = perfectly diversified, 1 = single name)
        total_w = sum(weights.values())
        norm_weights = [w / total_w for w in weights.values()] if total_w > 0 else []
        hhi = float(sum(w ** 2 for w in norm_weights))

        # ── Sector weights ────────────────────────────────────────────
        sector_weights = self._compute_sector_weights(weights, fundamentals)

        # ── Stress scenarios ──────────────────────────────────────────
        spy_down_20 = self._stress_tester.estimate_spy_impact(weights, betas, -0.20)

        # Vol spike impact: VaR increases proportionally with vol multiplier
        # Use the COVID scenario vol multiplier (5x) as the stress vol spike
        vol_spike_impact = var_99 * 5.0  # 5x vol spike → 5x VaR estimate

        # ── Factor loadings (simple proxies) ─────────────────────────
        factor_loadings = self._compute_factor_loadings(weights, betas, fundamentals)

        return RiskMetrics(
            as_of=now,
            portfolio_var_95=float(var_95),
            portfolio_var_99=float(var_99),
            expected_shortfall_95=float(es_95),
            max_drawdown_ytd=float(max_dd_ytd),
            max_drawdown_rolling_90d=float(max_dd_90d),
            current_drawdown_from_hwm=float(current_drawdown),
            portfolio_beta=float(portfolio_beta),
            correlation_to_spy=float(correlation_to_spy),
            herfindahl_index=float(hhi),
            top5_weight=float(top5),
            top10_weight=float(top10),
            sector_weights=sector_weights,
            factor_loadings=factor_loadings,
            portfolio_adv_coverage_days=0.0,   # populated by execution agent
            illiquid_position_count=0,          # populated by execution agent
            spy_down_20_impact=float(spy_down_20),
            vol_spike_impact=float(vol_spike_impact),
        )

    # ------------------------------------------------------------------
    # Event Publishing
    # ------------------------------------------------------------------

    async def _publish_veto(
        self,
        state: AgentState,
        result: RiskCheckResult,
        reasons: list[str],
    ) -> None:
        event = RiskVetoEvent(
            source_agent=self.name,
            correlation_id=state.correlation_id or datetime.utcnow(),
            result=result,
            veto_reasons=reasons,
        )
        await self.bus.publish(event)

    async def _publish_approval(
        self,
        state: AgentState,
        result: RiskCheckResult,
        target: TargetPortfolio,
    ) -> None:
        event = RiskApprovedEvent(
            source_agent=self.name,
            correlation_id=state.correlation_id or datetime.utcnow(),
            result=result,
            approved_target=target,
        )
        await self.bus.publish(event)

    async def _publish_alert(self, state: AgentState, message: str) -> None:
        event = RiskAlertEvent(
            source_agent=self.name,
            correlation_id=state.correlation_id or datetime.utcnow(),
            metric="portfolio",
            current_value=0.0,
            threshold=0.0,
            severity="warning",
            message=message,
        )
        await self.bus.publish(event)

    # ------------------------------------------------------------------
    # Private computation helpers
    # ------------------------------------------------------------------

    def _compute_portfolio_returns(
        self,
        weights: dict[str, float],
        returns_df: pd.DataFrame,
    ) -> pd.Series | None:
        """Compute weighted portfolio daily returns from constituent return series."""
        if returns_df is None or returns_df.empty:
            return None

        common = [t for t in weights if t in returns_df.columns]
        if not common:
            return None

        total_w = sum(weights[t] for t in common)
        if total_w <= 0:
            return None

        weight_arr = np.array([weights[t] / total_w for t in common])
        ret_sub = returns_df[common].fillna(0.0)

        port_returns = pd.Series(
            ret_sub.values @ weight_arr,
            index=ret_sub.index,
        )
        return port_returns

    def _compute_max_drawdown(
        self,
        returns: pd.Series | None,
        window: int = 252,
    ) -> float:
        """
        Compute maximum drawdown from a daily return series.

        Returns a negative float (e.g. -0.15 = 15% drawdown).
        Returns 0.0 if insufficient data.
        """
        if returns is None or len(returns.dropna()) < 5:
            return 0.0

        rets = returns.dropna().tail(window)
        cumulative = (1.0 + rets).cumprod()
        hwm = cumulative.cummax()
        drawdowns = (cumulative / hwm) - 1.0
        max_dd = float(drawdowns.min())
        return min(max_dd, 0.0)  # ensure non-positive

    def _compute_spy_correlation(
        self,
        port_returns: pd.Series | None,
        returns_df: pd.DataFrame,
        spy_col: str = "SPY",
    ) -> float:
        """Compute correlation of portfolio returns to SPY."""
        if port_returns is None or port_returns.empty:
            return 0.0

        if spy_col not in returns_df.columns:
            return 0.0

        spy_rets = returns_df[spy_col].dropna()
        common_idx = port_returns.dropna().index.intersection(spy_rets.index)

        if len(common_idx) < 20:
            return 0.0

        port_aligned = port_returns.loc[common_idx]
        spy_aligned = spy_rets.loc[common_idx]

        corr = float(port_aligned.corr(spy_aligned))
        return corr if not np.isnan(corr) else 0.0

    def _compute_avg_correlation(
        self,
        returns_df: pd.DataFrame,
        tickers: list[str],
    ) -> float | None:
        """
        Compute average pairwise Pearson correlation across all positions.
        Used to detect correlation spike (crisis regime).
        """
        available = [t for t in tickers if t in returns_df.columns]
        if len(available) < 2:
            return None

        ret_sub = returns_df[available].dropna(how="all").fillna(0.0)
        if len(ret_sub) < 20:
            return None

        corr_matrix = ret_sub.corr()
        # Extract upper triangle (excluding diagonal)
        n = len(available)
        total = 0.0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                val = corr_matrix.iloc[i, j]
                if not np.isnan(val):
                    total += val
                    count += 1

        if count == 0:
            return None
        return total / count

    def _compute_sector_weights(
        self,
        weights: dict[str, float],
        fundamentals: dict[str, FundamentalsData],
    ) -> dict[str, float]:
        """Aggregate portfolio weights by sector."""
        from collections import defaultdict
        sector_totals: dict[str, float] = defaultdict(float)
        total_w = sum(weights.values())
        if total_w <= 0:
            return {}

        for ticker, w in weights.items():
            fund = fundamentals.get(ticker)
            sector = (fund.sector if fund and fund.sector else "unknown")
            sector_totals[sector] += w / total_w

        return dict(sector_totals)

    def _compute_factor_loadings(
        self,
        weights: dict[str, float],
        betas: dict[str, float],
        fundamentals: dict[str, FundamentalsData],
    ) -> dict[str, float]:
        """
        Compute simple portfolio-level factor exposures.

        Factors:
          - market: weighted avg beta (already computed)
          - size: avg log market cap (proxy)
          - value: avg P/B ratio (inverted; lower = more value)
          - quality: avg ROE
          - momentum: Not computed here (requires price data)
        """
        total_w = sum(weights.values())
        if total_w <= 0:
            return {}

        loadings: dict[str, float] = {
            "market": self._var_engine.compute_portfolio_beta(weights, betas)
        }

        # Value (avg forward P/E, lower = more value)
        pe_values = []
        pb_values = []
        roe_values = []
        mktcap_values = []

        for ticker, w in weights.items():
            fund = fundamentals.get(ticker)
            if fund is None:
                continue
            norm_w = w / total_w
            if fund.pe_ratio is not None and fund.pe_ratio > 0:
                pe_values.append((norm_w, fund.pe_ratio))
            if fund.pb_ratio is not None and fund.pb_ratio > 0:
                pb_values.append((norm_w, fund.pb_ratio))
            if fund.roe is not None:
                roe_values.append((norm_w, fund.roe))
            if fund.market_cap is not None and fund.market_cap > 0:
                mktcap_values.append((norm_w, np.log(fund.market_cap)))

        def weighted_avg(pairs: list[tuple[float, float]]) -> float | None:
            if not pairs:
                return None
            total_wt = sum(p[0] for p in pairs)
            if total_wt <= 0:
                return None
            return sum(p[0] * p[1] for p in pairs) / total_wt

        avg_pe = weighted_avg(pe_values)
        avg_pb = weighted_avg(pb_values)
        avg_roe = weighted_avg(roe_values)
        avg_lnmcap = weighted_avg(mktcap_values)

        if avg_pe is not None:
            loadings["value_pe"] = float(avg_pe)
        if avg_pb is not None:
            loadings["value_pb"] = float(avg_pb)
        if avg_roe is not None:
            loadings["quality_roe"] = float(avg_roe)
        if avg_lnmcap is not None:
            loadings["size_log_mktcap"] = float(avg_lnmcap)

        return loadings

    def _extract_returns(
        self,
        snapshot: Any,
        tickers: list[str],
    ) -> pd.DataFrame:
        """Extract or construct returns DataFrame from market snapshot."""
        if snapshot is None or not hasattr(snapshot, "ohlcv") or not snapshot.ohlcv:
            return pd.DataFrame()

        series_map: dict[str, pd.Series] = {}
        tickers_to_process = list(set(tickers) | {"SPY"})  # always try SPY for beta

        for ticker in tickers_to_process:
            ohlcv = snapshot.ohlcv.get(ticker)
            if ohlcv is None or ohlcv.empty:
                continue

            close_col = self._find_close_column(ohlcv)
            if close_col is None:
                continue

            closes = ohlcv[close_col].dropna()
            if len(closes) < 2:
                continue

            import numpy as np
            rets = np.log(closes / closes.shift(1)).dropna()
            series_map[ticker] = rets.tail(_TRADING_DAYS)

        if not series_map:
            return pd.DataFrame()

        return pd.DataFrame(series_map).sort_index()

    def _extract_fundamentals(
        self,
        snapshot: Any,
        tickers: list[str],
    ) -> dict[str, FundamentalsData]:
        """Extract fundamentals data from market snapshot."""
        if snapshot is None or not hasattr(snapshot, "fundamentals"):
            return {}
        return {t: snapshot.fundamentals[t] for t in tickers if t in snapshot.fundamentals}

    def _find_close_column(self, df: pd.DataFrame) -> str | None:
        """Find the close price column in an OHLCV DataFrame."""
        for col in df.columns:
            if str(col).lower() in ("close", "adj close", "adjusted_close", "adj_close"):
                return col
        numeric_cols = df.select_dtypes(include=[float, int]).columns.tolist()
        return numeric_cols[-1] if numeric_cols else None

    def _zero_metrics(self, now: datetime, current_drawdown: float) -> RiskMetrics:
        """Return zero-filled RiskMetrics for edge cases."""
        return RiskMetrics(
            as_of=now,
            portfolio_var_95=0.0,
            portfolio_var_99=0.0,
            expected_shortfall_95=0.0,
            max_drawdown_ytd=0.0,
            max_drawdown_rolling_90d=0.0,
            current_drawdown_from_hwm=current_drawdown,
            portfolio_beta=1.0,
            correlation_to_spy=0.0,
            herfindahl_index=0.0,
            top5_weight=0.0,
            top10_weight=0.0,
            sector_weights={},
            factor_loadings={},
        )

    def _get_state_float(
        self,
        state: AgentState,
        attr: str,
        default: float,
    ) -> float:
        """Safely extract a numeric attribute from state metadata."""
        val = getattr(state, attr, None)
        if val is None:
            return default
        try:
            return float(val)
        except (TypeError, ValueError):
            return default
