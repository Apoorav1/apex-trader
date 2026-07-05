"""
APEX Scoring Agent.

Consumes a MarketDataSnapshot (delivered via DataReadyEvent or
ThesesUpdatedEvent), runs the FeaturePipeline for every ticker in the
universe, calls the CompositeScorer to produce per-ticker CompositeScores,
classifies the market regime, publishes ScoresReadyEvent, and updates the
shared AgentState.

Lifecycle
---------
1. initialize() → setup() subscribes to DataReadyEvent + ThesesUpdatedEvent
2. On each orchestrator cycle, run(state) is called
3. run() pulls the MarketDataSnapshot from state.market_snapshot,
   computes features + scores, and writes back to state.scores / state.regime
4. Publishes ScoresReadyEvent on the EventBus

Design notes
------------
• FeaturePipeline is run per ticker — failures are isolated and logged.
• Tickers with fewer than FeaturePipeline.MIN_HISTORY bars are skipped
  (insufficient price history); they are excluded from universe_features.
• Regime is classified from the macro snapshot using a deterministic rule
  set (no ML dependency) for reliability and auditability.
"""
from __future__ import annotations

import asyncio
import statistics
from datetime import datetime
from typing import Any

import pandas as pd
import structlog

from apex.core.agent import AgentState, BaseAgent
from apex.core.events import DataReadyEvent, ScoresReadyEvent, ThesesUpdatedEvent
from apex.core.types import (
    AnalystEstimates,
    CompositeScore,
    FundamentalsData,
    InsiderTransaction,
    MacroData,
    MarketDataSnapshot,
    MarketRegime,
    NewsItem,
)
from apex.features.pipeline import FeaturePipeline
from apex.agents.scoring.composite import CompositeScorer

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Regime classification
# ---------------------------------------------------------------------------

def classify_regime(macro: MacroData | None, features_map: dict[str, pd.Series]) -> MarketRegime:
    """
    Deterministic rule-based regime classifier.

    Priority order (first matching rule wins):
    1. HIGH_VOLATILITY  — VIX > 30
    2. RISK_OFF_BEAR    — majority of universe in bear market regime
    3. STAGFLATION      — CPI > 4% AND PMI manufacturing < 50
    4. RECOVERY         — yield curve spread > 0 AND > 50% tickers above SMA200
    5. LOW_VOLATILITY   — VIX < 15
    6. RISK_ON_BULL     — majority of universe in bull market
    7. UNKNOWN          — fallback
    """
    if macro is None:
        return _classify_from_features_only(features_map)

    vix = macro.vix or 20.0

    # 1. High volatility regime
    if vix > 30.0:
        return MarketRegime.HIGH_VOLATILITY

    # Compute fraction of universe above SMA200 for trend signals
    above_sma200 = _fraction_above_sma200(features_map)
    bull_count, bear_count = _count_regime_labels(features_map)
    total_with_regime = bull_count + bear_count
    bull_frac = bull_count / total_with_regime if total_with_regime > 0 else 0.5
    bear_frac = bear_count / total_with_regime if total_with_regime > 0 else 0.5

    # 2. Risk-off bear
    if bear_frac > 0.55:
        return MarketRegime.RISK_OFF_BEAR

    # 3. Stagflation: elevated CPI + weak manufacturing
    cpi = macro.cpi_yoy or 0.0
    pmi_mfg = macro.pmi_manufacturing or 52.0
    if cpi > 4.0 and pmi_mfg < 50.0:
        return MarketRegime.STAGFLATION

    # 4. Recovery: positive yield curve + improving breadth
    yc_spread = macro.yield_curve_spread or 0.0
    if yc_spread > 0 and above_sma200 > 0.55:
        return MarketRegime.RECOVERY

    # 5. Low volatility
    if vix < 15.0:
        return MarketRegime.LOW_VOLATILITY

    # 6. Risk-on bull
    if bull_frac > 0.55:
        return MarketRegime.RISK_ON_BULL

    return MarketRegime.UNKNOWN


def _classify_from_features_only(
    features_map: dict[str, pd.Series],
) -> MarketRegime:
    """Fallback regime classification without macro data."""
    bull_count, bear_count = _count_regime_labels(features_map)
    total = bull_count + bear_count
    if total == 0:
        return MarketRegime.UNKNOWN
    if bear_count / total > 0.55:
        return MarketRegime.RISK_OFF_BEAR
    if bull_count / total > 0.55:
        return MarketRegime.RISK_ON_BULL
    return MarketRegime.UNKNOWN


def _count_regime_labels(
    features_map: dict[str, pd.Series],
) -> tuple[int, int]:
    """Count how many tickers have bull vs bear market_regime label."""
    bull = 0
    bear = 0
    for feat in features_map.values():
        if "market_regime" in feat.index:
            label = feat["market_regime"]
            if label == "bull":
                bull += 1
            elif label == "bear":
                bear += 1
    return bull, bear


def _fraction_above_sma200(features_map: dict[str, pd.Series]) -> float:
    """Fraction of universe with price_vs_sma200 > 0."""
    if not features_map:
        return 0.5
    above = sum(
        1 for feat in features_map.values()
        if "price_vs_sma200" in feat.index
        and feat["price_vs_sma200"] is not None
        and float(feat.get("price_vs_sma200", -1)) > 0
    )
    return above / len(features_map)


# ---------------------------------------------------------------------------
# ScoringAgent
# ---------------------------------------------------------------------------

class ScoringAgent(BaseAgent):
    """
    Transforms raw market data into composite scores for the full universe.

    Responsibilities:
    • Run FeaturePipeline for every ticker
    • Call CompositeScorer.score_universe()
    • Classify market regime
    • Publish ScoresReadyEvent
    • Update AgentState.scores and AgentState.regime
    """

    name = "scoring_agent"
    description = "Computes composite scores and market regime for the full universe."

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pipeline = FeaturePipeline()
        self._scorer = CompositeScorer(
            weights=self.config.scoring.default_weights,
            regime_aware=self.config.scoring.regime_aware,
        )
        # Store latest snapshot delivered via event (used if state.market_snapshot is None)
        self._latest_snapshot: MarketDataSnapshot | None = None

    # ---------------------------------------------------------------------- #
    # Setup
    # ---------------------------------------------------------------------- #

    async def setup(self) -> None:
        """Subscribe to upstream data events."""
        self.bus.subscribe(DataReadyEvent, self._on_data_ready)
        self.bus.subscribe(ThesesUpdatedEvent, self._on_theses_updated)
        self.log.info("scoring_agent.setup_complete")

    # ---------------------------------------------------------------------- #
    # Event handlers
    # ---------------------------------------------------------------------- #

    async def _on_data_ready(self, event: DataReadyEvent) -> None:
        """Cache the latest snapshot from the data agent."""
        if event.snapshot is not None:
            self._latest_snapshot = event.snapshot
            self.log.info(
                "scoring_agent.data_received",
                universe_size=len(event.snapshot.universe),
                data_quality_avg=round(event.data_quality_avg, 3),
            )

    async def _on_theses_updated(self, event: ThesesUpdatedEvent) -> None:
        """
        Called when the research agent refreshes investment theses.
        Triggers a re-score of updated tickers in the background (if a
        snapshot is available). This is a lightweight incremental re-score;
        the full universe score runs during the next orchestrator cycle.
        """
        if not event.tickers_updated and not event.tickers_added:
            return
        self.log.info(
            "scoring_agent.theses_updated",
            updated=len(event.tickers_updated),
            added=len(event.tickers_added),
        )

    # ---------------------------------------------------------------------- #
    # Main run
    # ---------------------------------------------------------------------- #

    async def run(self, state: AgentState) -> AgentState:
        """
        Execute full scoring cycle.

        Steps:
        1. Resolve the market snapshot from state or cached event snapshot
        2. Run FeaturePipeline for each ticker (errors isolated per ticker)
        3. Classify market regime
        4. Run CompositeScorer.score_universe()
        5. Publish ScoresReadyEvent
        6. Update state.scores and state.regime
        7. Return updated state
        """
        start = self._begin_run(state.correlation_id)

        try:
            snapshot = self._resolve_snapshot(state)
            if snapshot is None:
                state.add_warning(self.name, "No market snapshot available; skipping scoring.")
                self.log.warning("scoring_agent.no_snapshot")
                return state

            # ---------------------------------------------------------------- #
            # Step 1 — compute features for each ticker
            # ---------------------------------------------------------------- #
            features_map: dict[str, pd.Series | None] = {}
            failed_tickers: list[str] = []

            for ticker in snapshot.universe:
                ohlcv = snapshot.ohlcv.get(ticker)
                if ohlcv is None or ohlcv.empty:
                    features_map[ticker] = None
                    state.add_warning(self.name, f"{ticker}: no OHLCV data")
                    continue

                try:
                    feature_df = self._pipeline.compute(
                        ohlcv=ohlcv,
                        fundamentals=snapshot.fundamentals.get(ticker),
                        macro=snapshot.macro,
                    )
                    # Take the latest row (most recent trading day)
                    latest_row = feature_df.iloc[-1]
                    features_map[ticker] = latest_row
                except ValueError as exc:
                    # Insufficient history or missing columns — skip gracefully
                    features_map[ticker] = None
                    failed_tickers.append(ticker)
                    self.log.warning(
                        "scoring_agent.feature_pipeline_skip",
                        ticker=ticker,
                        reason=str(exc),
                    )
                except Exception as exc:
                    features_map[ticker] = None
                    failed_tickers.append(ticker)
                    self.log.error(
                        "scoring_agent.feature_pipeline_error",
                        ticker=ticker,
                        error=str(exc),
                        exc_info=True,
                    )

            if failed_tickers:
                state.add_warning(
                    self.name,
                    f"{len(failed_tickers)} tickers had feature pipeline errors: "
                    + ", ".join(failed_tickers[:10])
                    + ("..." if len(failed_tickers) > 10 else ""),
                )

            # ---------------------------------------------------------------- #
            # Step 2 — classify market regime
            # ---------------------------------------------------------------- #
            valid_features: dict[str, pd.Series] = {
                sym: feat
                for sym, feat in features_map.items()
                if feat is not None
            }
            regime = classify_regime(snapshot.macro, valid_features)

            self.log.info(
                "scoring_agent.regime_classified",
                regime=regime.value,
                tickers_with_features=len(valid_features),
            )

            # ---------------------------------------------------------------- #
            # Step 3 — score full universe
            # ---------------------------------------------------------------- #
            scores: dict[str, CompositeScore] = self._scorer.score_universe(
                universe=snapshot.universe,
                fundamentals_map={
                    sym: snapshot.fundamentals.get(sym)
                    for sym in snapshot.universe
                },
                features_map=features_map,
                news_map=snapshot.news,
                analyst_estimates_map=snapshot.analyst_estimates,
                insider_map=snapshot.insider_activity,
                macro=snapshot.macro,
                regime=regime,
            )

            # ---------------------------------------------------------------- #
            # Step 4 — compute summary statistics for event
            # ---------------------------------------------------------------- #
            composite_values = [s.composite for s in scores.values()]
            avg_composite = (
                sum(composite_values) / len(composite_values) if composite_values else 50.0
            )
            dispersion = (
                statistics.stdev(composite_values) if len(composite_values) > 1 else 0.0
            )

            # ---------------------------------------------------------------- #
            # Step 5 — publish ScoresReadyEvent
            # ---------------------------------------------------------------- #
            await self.bus.publish(
                ScoresReadyEvent(
                    source_agent=self.name,
                    correlation_id=state.correlation_id or __import__("uuid").uuid4(),
                    scores=scores,
                    regime=regime,
                    universe_size=len(scores),
                    avg_composite_score=round(avg_composite, 2),
                    score_dispersion=round(dispersion, 2),
                )
            )

            # ---------------------------------------------------------------- #
            # Step 6 — update AgentState
            # ---------------------------------------------------------------- #
            state.scores = scores  # type: ignore[assignment]
            state.regime = regime.value

            self.log.info(
                "scoring_agent.run_complete",
                scored=len(scores),
                regime=regime.value,
                avg_score=round(avg_composite, 2),
                dispersion=round(dispersion, 2),
            )

        except Exception as exc:
            error_msg = f"Unhandled scoring error: {exc!r}"
            state.add_error(self.name, error_msg)
            self._record_error(error_msg)
            self.log.error("scoring_agent.fatal_error", error=str(exc), exc_info=True)

        finally:
            self._end_run(start, state.correlation_id)

        return state

    # ---------------------------------------------------------------------- #
    # Helpers
    # ---------------------------------------------------------------------- #

    def _resolve_snapshot(self, state: AgentState) -> MarketDataSnapshot | None:
        """
        Return the market snapshot from AgentState if present,
        falling back to the most recently cached event snapshot.
        """
        if state.market_snapshot is not None:
            return state.market_snapshot  # type: ignore[return-value]
        return self._latest_snapshot
