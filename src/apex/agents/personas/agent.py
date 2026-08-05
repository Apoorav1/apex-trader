"""
PersonaLayerAgent — runs 5 investor persona agents in parallel.

For each ticker in the universe (that has a CompositeScore), this agent:
1. Fires all 5 personas concurrently via asyncio.gather
2. Collects PersonaView results
3. Synthesizes them into a PersonaConsensus
4. Stores the consensus in state.persona_signals[ticker]

Exceptions are caught per-ticker and per-persona — a single failure
never crashes the cycle.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import structlog

from apex.agents.personas.base import BasePersona
from apex.agents.personas.cathie_wood import CathieWoodPersona
from apex.agents.personas.michael_burry import MichaelBurryPersona
from apex.agents.personas.nassim_taleb import NassimTalebPersona
from apex.agents.personas.stanley_druckenmiller import StanleyDruckenmillerPersona
from apex.agents.personas.synthesizer import synthesize_persona_signals_async
from apex.agents.personas.warren_buffett import WarrenBuffettPersona
from apex.core.agent import AgentState, BaseAgent
from apex.core.types import (
    CompositeScore,
    InvestmentThesis,
    PersonaConsensus,
    PersonaSignal,
    PersonaView,
)

log = structlog.get_logger(__name__)


class PersonaLayerAgent(BaseAgent):
    """
    Runs 5 legendary investor personas in parallel for every scored ticker.

    Personas:
      - Warren Buffett   (quality at fair price)
      - Stanley Druckenmiller (macro + momentum)
      - Michael Burry    (deep contrarian value)
      - Cathie Wood      (disruptive innovation)
      - Nassim Taleb     (tail risk / antifragility)

    Input:  state.scores, state.theses (optional), state.regime
    Output: state.persona_signals populated with PersonaConsensus per ticker
    """

    name = "persona_layer"
    description = "Runs 5 investor persona agents in parallel to generate signals for each ticker"

    _personas: list[BasePersona]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Pre-initialize so run() is safe even if initialize() was skipped
        self._personas = []

    async def setup(self) -> None:
        """Initialize all 5 persona instances."""
        self._personas = [
            WarrenBuffettPersona(config=self.config),
            StanleyDruckenmillerPersona(config=self.config),
            MichaelBurryPersona(config=self.config),
            CathieWoodPersona(config=self.config),
            NassimTalebPersona(config=self.config),
        ]
        self.log.info(
            "persona_layer.setup_complete",
            personas=[p.persona_name for p in self._personas],
        )

    async def run(self, state: AgentState) -> AgentState:
        """
        Execute persona analysis for all scored tickers in parallel.

        Steps:
        1. Resolve tickers, scores, theses, and regime from state
        2. For each ticker, run all 5 personas concurrently
        3. Synthesize results → PersonaConsensus
        4. Store in state.persona_signals
        5. Log aggregate summary
        """
        start = self._begin_run(state.correlation_id)

        try:
            snapshot = state.market_snapshot
            if snapshot is None:
                state.add_warning(self.name, "No market snapshot — skipping persona layer.")
                self._end_run(start, state.correlation_id)
                return state

            tickers: list[str] = snapshot.universe
            scores: dict[str, CompositeScore] = state.scores or {}
            theses: dict[str, InvestmentThesis] = getattr(state, "theses", {}) or {}
            regime: str = getattr(state, "regime", "unknown") or "unknown"

            if not state.persona_signals:
                state.persona_signals = {}

            # Filter to tickers that have scores
            scored_tickers = [t for t in tickers if t in scores]
            if not scored_tickers:
                state.add_warning(self.name, "No scored tickers found — skipping persona layer.")
                self._end_run(start, state.correlation_id)
                return state

            if not self._personas:
                state.add_error(self.name, "Persona layer not initialized — call initialize() before run(). Skipping.")
                log.error("persona_layer.not_initialized")
                self._end_run(start, state.correlation_id)
                return state

            # Bug 5 fix: cap persona analysis to top N tickers by score.
            # Running all 105 tickers x 5 personas = 525 API calls per cycle.
            # We only need persona signals for tickers the portfolio might trade.
            MAX_PERSONA_TICKERS = 30
            if len(scored_tickers) > MAX_PERSONA_TICKERS:
                scored_tickers = sorted(
                    scored_tickers,
                    key=lambda t: scores[t].composite_score,
                    reverse=True,
                )[:MAX_PERSONA_TICKERS]
                log.info(
                    "persona_layer.capped",
                    original=len(tickers),
                    capped_to=MAX_PERSONA_TICKERS,
                )

            log.info(
                "persona_layer.start",
                total_universe=len(tickers),
                scored_tickers=len(scored_tickers),
                regime=regime,
            )

            # Process top tickers concurrently
            ticker_tasks = [
                self._analyze_ticker(
                    ticker=ticker,
                    score=scores[ticker],
                    thesis=theses.get(ticker),
                    regime=regime,
                )
                for ticker in scored_tickers
            ]
            results: list[tuple[str, PersonaConsensus | None]] = await asyncio.gather(
                *ticker_tasks, return_exceptions=False
            )

            total_bull = total_bear = total_neutral = 0
            for ticker, consensus in results:
                if consensus is not None:
                    state.persona_signals[ticker] = consensus
                    total_bull += consensus.bull_count
                    total_bear += consensus.bear_count
                    total_neutral += consensus.neutral_count

            log.info(
                "persona_layer.complete",
                tickers_processed=len([r for r in results if r[1] is not None]),
                total_bull_signals=total_bull,
                total_bear_signals=total_bear,
                total_neutral_signals=total_neutral,
                regime=regime,
            )

        except Exception as exc:
            self._record_error(str(exc))
            state.add_error(self.name, str(exc))
            log.exception("persona_layer.unexpected_error")

        self._end_run(start, state.correlation_id)
        return state

    # ------------------------------------------------------------------
    # Per-ticker orchestration
    # ------------------------------------------------------------------

    async def _analyze_ticker(
        self,
        ticker: str,
        score: CompositeScore,
        thesis: InvestmentThesis | None,
        regime: str,
    ) -> tuple[str, PersonaConsensus | None]:
        """
        Run all 5 personas in parallel for a single ticker.

        Returns (ticker, PersonaConsensus) or (ticker, None) on failure.
        """
        try:
            persona_tasks = [
                self._safe_persona_analyze(persona, ticker, score, thesis, regime)
                for persona in self._personas
            ]
            views: list[PersonaView] = await asyncio.gather(*persona_tasks)
            # Filter out any None results (shouldn't happen — personas return neutral on failure)
            valid_views = [v for v in views if v is not None]

            consensus = await synthesize_persona_signals_async(
                ticker=ticker,
                views=valid_views,
                as_of=datetime.utcnow(),
            )

            log.debug(
                "persona_layer.ticker_complete",
                ticker=ticker,
                bull=consensus.bull_count,
                bear=consensus.bear_count,
                neutral=consensus.neutral_count,
                weighted_signal=consensus.weighted_signal,
                consensus=consensus.consensus.value,
            )
            return ticker, consensus

        except Exception as exc:
            log.warning(
                "persona_layer.ticker_failed",
                ticker=ticker,
                error=str(exc),
            )
            return ticker, None

    async def _safe_persona_analyze(
        self,
        persona: BasePersona,
        ticker: str,
        score: CompositeScore,
        thesis: InvestmentThesis | None,
        regime: str,
    ) -> PersonaView:
        """
        Run a single persona's analyze() with full exception isolation.

        On any exception, logs a warning and returns a neutral fallback view.
        The cycle must never be interrupted by a single persona failure.
        """
        try:
            return await persona.analyze(ticker, score, thesis, regime)
        except Exception as exc:
            log.warning(
                "persona_layer.persona_failed",
                persona=persona.persona_name,
                ticker=ticker,
                error=str(exc),
            )
            return PersonaView(
                persona=persona.persona_name,
                signal=PersonaSignal.NEUTRAL,
                confidence=0.1,
                reasoning=f"Persona analysis failed: {exc}",
                key_factors=["error_fallback"],
            )
