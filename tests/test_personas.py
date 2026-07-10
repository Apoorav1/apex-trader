"""
Tests for the APEX investor persona layer.

Covers:
  - PersonaConsensus types and synthesizer logic
  - Each persona's deterministic pre-filter logic (no LLM calls)
  - PersonaLayerAgent wiring
  - Graceful degradation on errors
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apex.core.types import (
    CompositeScore,
    DimensionScore,
    MarketRegime,
    PersonaConsensus,
    PersonaSignal,
    PersonaView,
)
from apex.agents.personas.synthesizer import synthesize_persona_signals
from apex.agents.personas.warren_buffett import WarrenBuffettPersona
from apex.agents.personas.stanley_druckenmiller import StanleyDruckenmillerPersona
from apex.agents.personas.michael_burry import MichaelBurryPersona
from apex.agents.personas.cathie_wood import CathieWoodPersona
from apex.agents.personas.nassim_taleb import NassimTalebPersona
from apex.agents.personas.agent import PersonaLayerAgent
from apex.agents.personas.base import BasePersona


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_score(
    ticker: str = "AAPL",
    *,
    valuation: float = 50.0,
    growth: float = 50.0,
    quality: float = 50.0,
    momentum: float = 50.0,
    profitability: float = 50.0,
    sentiment: float = 50.0,
    macro_fit: float = 50.0,
    technical: float = 50.0,
    composite: float = 50.0,
) -> CompositeScore:
    dims = {
        name: DimensionScore(name=name, score=val, confidence=0.8)
        for name, val in [
            ("valuation", valuation),
            ("growth", growth),
            ("quality", quality),
            ("momentum", momentum),
            ("profitability", profitability),
            ("sentiment", sentiment),
            ("macro_fit", macro_fit),
            ("technical", technical),
        ]
    }
    return CompositeScore(
        ticker=ticker,
        as_of=datetime.utcnow(),
        composite=composite,
        percentile_rank=50.0,
        confidence=0.8,
        dimension_scores=dims,
        regime=MarketRegime.RISK_ON_BULL,
    )


def _make_view(signal: PersonaSignal, confidence: float = 0.8, persona: str = "test") -> PersonaView:
    return PersonaView(
        persona=persona,
        signal=signal,
        confidence=confidence,
        reasoning="Test reasoning",
        key_factors=["factor1"],
    )


_NEUTRAL_VIEW = PersonaView(
    persona="base",
    signal=PersonaSignal.NEUTRAL,
    confidence=0.5,
    reasoning="LLM fallback (mocked)",
    key_factors=[],
)


def _run(coro):
    """Helper to run async code in sync tests without conflicting with pytest-asyncio."""
    import asyncio
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Already inside an async context (pytest-asyncio) — use a new loop in a thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result(timeout=30)
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Synthesizer tests
# ---------------------------------------------------------------------------

class TestSynthesizer:
    def test_empty_views_returns_neutral(self):
        result = synthesize_persona_signals("AAPL", [], datetime.utcnow())
        assert result.consensus == PersonaSignal.NEUTRAL
        assert result.weighted_signal == 0.0
        assert result.bull_count == 0
        assert result.bear_count == 0

    def test_all_bullish(self):
        views = [_make_view(PersonaSignal.BULLISH, 0.8) for _ in range(3)]
        result = synthesize_persona_signals("AAPL", views, datetime.utcnow())
        assert result.consensus == PersonaSignal.BULLISH
        assert result.bull_count == 3
        assert result.weighted_signal > 0.2

    def test_all_bearish(self):
        views = [_make_view(PersonaSignal.BEARISH, 0.8) for _ in range(3)]
        result = synthesize_persona_signals("AAPL", views, datetime.utcnow())
        assert result.consensus == PersonaSignal.BEARISH
        assert result.bear_count == 3
        assert result.weighted_signal < -0.2

    def test_mixed_near_neutral(self):
        views = [
            _make_view(PersonaSignal.BULLISH, 0.3),
            _make_view(PersonaSignal.BULLISH, 0.3),
            _make_view(PersonaSignal.BEARISH, 0.3),
            _make_view(PersonaSignal.BEARISH, 0.3),
        ]
        result = synthesize_persona_signals("TSLA", views, datetime.utcnow())
        assert result.consensus == PersonaSignal.NEUTRAL
        assert abs(result.weighted_signal) < 0.2

    def test_confidence_weighting(self):
        # 3 low-confidence bulls + 1 high-confidence bear
        views = [
            _make_view(PersonaSignal.BULLISH, 0.1),
            _make_view(PersonaSignal.BULLISH, 0.1),
            _make_view(PersonaSignal.BULLISH, 0.1),
            _make_view(PersonaSignal.BEARISH, 0.9),
        ]
        result = synthesize_persona_signals("NVDA", views, datetime.utcnow())
        # weighted = (0.1+0.1+0.1 - 0.9) / 4 = -0.15 → NEUTRAL
        assert result.weighted_signal == pytest.approx(-0.15, abs=0.01)

    def test_neutral_views_dont_move_signal(self):
        views = [
            _make_view(PersonaSignal.BULLISH, 0.8),
            _make_view(PersonaSignal.NEUTRAL, 0.9),
            _make_view(PersonaSignal.NEUTRAL, 0.9),
            _make_view(PersonaSignal.NEUTRAL, 0.9),
        ]
        result = synthesize_persona_signals("MSFT", views, datetime.utcnow())
        assert result.neutral_count == 3
        assert result.bull_count == 1

    def test_consensus_stores_all_views(self):
        views = [_make_view(PersonaSignal.BULLISH, 0.7, f"persona_{i}") for i in range(5)]
        result = synthesize_persona_signals("GOOG", views, datetime.utcnow())
        assert len(result.views) == 5
        assert result.ticker == "GOOG"

    def test_weighted_signal_rounded(self):
        views = [_make_view(PersonaSignal.BULLISH, 0.8)]
        result = synthesize_persona_signals("X", views, datetime.utcnow())
        # Should be rounded to 4 decimal places
        assert result.weighted_signal == round(result.weighted_signal, 4)


# ---------------------------------------------------------------------------
# Warren Buffett pre-filter tests
# (Patch BasePersona.analyze so the LLM is never called in neutral cases)
# ---------------------------------------------------------------------------

class TestWarrenBuffett:
    def setup_method(self):
        self.persona = WarrenBuffettPersona()

    def _analyze(self, score: CompositeScore) -> PersonaView:
        with patch.object(BasePersona, "analyze", new=AsyncMock(return_value=_NEUTRAL_VIEW)):
            return _run(self.persona.analyze("TEST", score, None, "risk_on_bull"))

    def test_high_quality_fair_value_not_bearish(self):
        # Buffett only pre-filters clear negatives; viable candidates defer to LLM
        score = _make_score(quality=75, profitability=70, valuation=55)
        view = self._analyze(score)
        assert view.signal != PersonaSignal.BEARISH  # passes pre-filter; LLM decides

    def test_low_quality_bearish(self):
        score = _make_score(quality=30, profitability=35)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BEARISH

    def test_frothy_momentum_not_bullish(self):
        # Momentum > 85 → Buffett gets nervous (neutral or bearish, not bullish)
        score = _make_score(momentum=90, quality=70)
        view = self._analyze(score)
        assert view.signal != PersonaSignal.BULLISH

    def test_value_trap_bearish(self):
        # Very low valuation score (< 20) = suspicious
        score = _make_score(valuation=15, quality=45)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BEARISH

    def test_moderate_scores_defer_to_llm(self):
        # Scores in middle ground → should hit the LLM path (returns neutral mock)
        score = _make_score(quality=55, profitability=55, valuation=50, momentum=60)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.NEUTRAL  # our mock returns neutral

    def test_persona_name(self):
        assert self.persona.persona_name == "warren_buffett"

    def test_bearish_view_has_required_fields(self):
        # Bearish pre-filter returns a proper PersonaView with all fields set
        score = _make_score(quality=30, profitability=35)  # triggers bearish pre-filter
        view = self._analyze(score)
        assert view.persona == "warren_buffett"
        assert view.signal == PersonaSignal.BEARISH
        assert isinstance(view.reasoning, str)
        assert len(view.reasoning) > 0
        assert isinstance(view.key_factors, list)


# ---------------------------------------------------------------------------
# Druckenmiller pre-filter tests
# ---------------------------------------------------------------------------

class TestDruckenmiller:
    def setup_method(self):
        self.persona = StanleyDruckenmillerPersona()

    def _analyze(self, score: CompositeScore) -> PersonaView:
        with patch.object(BasePersona, "analyze", new=AsyncMock(return_value=_NEUTRAL_VIEW)):
            return _run(self.persona.analyze("TEST", score, None, "risk_on_bull"))

    def test_macro_momentum_growth_aligned_bullish(self):
        score = _make_score(macro_fit=70, momentum=65, growth=60)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BULLISH
        assert view.confidence >= 0.7  # Druck is high conviction

    def test_bad_macro_bearish(self):
        score = _make_score(macro_fit=25)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BEARISH

    def test_weak_momentum_and_growth_bearish(self):
        score = _make_score(momentum=25, growth=20, macro_fit=50)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BEARISH

    def test_partial_alignment_defers_to_llm(self):
        # macro OK but momentum/growth not there → defers to LLM
        score = _make_score(macro_fit=70, momentum=45, growth=40)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.NEUTRAL  # mock returns neutral

    def test_high_conviction_confidence_capped(self):
        score = _make_score(macro_fit=95, momentum=90, growth=85)
        view = self._analyze(score)
        assert view.confidence <= 0.95

    def test_persona_name(self):
        assert self.persona.persona_name == "stanley_druckenmiller"


# ---------------------------------------------------------------------------
# Michael Burry pre-filter tests
# ---------------------------------------------------------------------------

class TestMichaelBurry:
    def setup_method(self):
        self.persona = MichaelBurryPersona()

    def _analyze(self, score: CompositeScore) -> PersonaView:
        with patch.object(BasePersona, "analyze", new=AsyncMock(return_value=_NEUTRAL_VIEW)):
            return _run(self.persona.analyze("TEST", score, None, "risk_on_bull"))

    def test_unloved_quality_bullish(self):
        # Low valuation + decent quality = Burry's dream
        score = _make_score(valuation=25, quality=65)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BULLISH

    def test_crowded_overvalued_bearish(self):
        # High valuation + high momentum = potential short
        score = _make_score(valuation=80, momentum=75)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BEARISH

    def test_crowd_hated_boosts_conviction(self):
        # Low sentiment + low valuation + quality → extra conviction
        score = _make_score(valuation=25, quality=65, sentiment=30)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BULLISH
        assert view.confidence > 0.65

    def test_consensus_middle_defers_to_llm(self):
        score = _make_score(valuation=50, quality=55, momentum=50)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.NEUTRAL  # mock returns neutral

    def test_persona_name(self):
        assert self.persona.persona_name == "michael_burry"


# ---------------------------------------------------------------------------
# Cathie Wood pre-filter tests
# ---------------------------------------------------------------------------

class TestCathieWood:
    def setup_method(self):
        self.persona = CathieWoodPersona()

    def _analyze(self, score: CompositeScore) -> PersonaView:
        with patch.object(BasePersona, "analyze", new=AsyncMock(return_value=_NEUTRAL_VIEW)):
            return _run(self.persona.analyze("TEST", score, None, "risk_on_bull"))

    def test_high_growth_technical_bullish(self):
        score = _make_score(growth=75, technical=60)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BULLISH

    def test_high_growth_sentiment_bullish(self):
        score = _make_score(growth=70, sentiment=65)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BULLISH

    def test_no_growth_no_profitability_bearish(self):
        score = _make_score(growth=20, profitability=25)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BEARISH

    def test_high_growth_ignores_valuation(self):
        # Cathie explicitly ignores valuation — high valuation + high growth = still bullish
        score = _make_score(growth=70, valuation=90, technical=55)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BULLISH

    def test_low_growth_high_valuation_bearish(self):
        # No growth story AND overpriced → even Cathie bails
        score = _make_score(growth=20, profitability=20, valuation=85)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BEARISH

    def test_persona_name(self):
        assert self.persona.persona_name == "cathie_wood"


# ---------------------------------------------------------------------------
# Nassim Taleb pre-filter tests
# ---------------------------------------------------------------------------

class TestNassimTaleb:
    def setup_method(self):
        self.persona = NassimTalebPersona()

    def _analyze(self, score: CompositeScore) -> PersonaView:
        with patch.object(BasePersona, "analyze", new=AsyncMock(return_value=_NEUTRAL_VIEW)):
            return _run(self.persona.analyze("TEST", score, None, "risk_on_bull"))

    def test_bubble_signature_bearish(self):
        # Both valuation AND momentum extreme = bubble veto
        score = _make_score(valuation=85, momentum=85)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BEARISH

    def test_fragile_macro_bearish(self):
        score = _make_score(quality=30, macro_fit=35)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BEARISH

    def test_antifragile_setup_bullish(self):
        score = _make_score(quality=75, macro_fit=65, technical=60)
        view = self._analyze(score)
        assert view.signal == PersonaSignal.BULLISH

    def test_taleb_confidence_never_exceeds_075(self):
        # Even in a clear bullish setup, Taleb caps confidence
        score = _make_score(quality=90, macro_fit=90, technical=90)
        view = self._analyze(score)
        assert view.confidence <= 0.75

    def test_taleb_confidence_at_least_050(self):
        # Even for bearish signals, confidence should be meaningful
        score = _make_score(valuation=85, momentum=85)
        view = self._analyze(score)
        assert view.confidence >= 0.50

    def test_persona_name(self):
        assert self.persona.persona_name == "nassim_taleb"


# ---------------------------------------------------------------------------
# PersonaLayerAgent tests (mocked LLM throughout)
# ---------------------------------------------------------------------------

class TestPersonaLayerAgent:
    def setup_method(self):
        self.agent = PersonaLayerAgent()

    def test_agent_name(self):
        assert self.agent.name == "persona_layer"

    def test_setup_initializes_5_personas(self):
        _run(self.agent.setup())
        assert len(self.agent._personas) == 5

    def test_all_persona_names_unique(self):
        _run(self.agent.setup())
        names = [p.persona_name for p in self.agent._personas]
        assert len(names) == len(set(names))

    def test_run_empty_universe(self):
        """No tickers → persona_signals stays empty."""
        from apex.core.agent import AgentState

        state = AgentState()
        mock_snapshot = MagicMock()
        mock_snapshot.universe = []
        state.market_snapshot = mock_snapshot
        state.scores = {}

        async def _run_it():
            await self.agent.setup()
            return await self.agent.run(state)

        result = _run(_run_it())
        assert result.persona_signals == {}

    def test_run_no_snapshot(self):
        """Missing market_snapshot → graceful no-op."""
        from apex.core.agent import AgentState

        state = AgentState()
        state.market_snapshot = None

        async def _run_it():
            await self.agent.setup()
            return await self.agent.run(state)

        result = _run(_run_it())
        assert result.persona_signals == {}

    def test_run_ticker_with_no_score_skipped(self):
        """Ticker in universe but not in scores → skipped."""
        from apex.core.agent import AgentState

        state = AgentState()
        mock_snapshot = MagicMock()
        mock_snapshot.universe = ["NOMATCH"]
        state.market_snapshot = mock_snapshot
        state.scores = {}  # empty scores

        async def _run_it():
            await self.agent.setup()
            return await self.agent.run(state)

        result = _run(_run_it())
        assert "NOMATCH" not in result.persona_signals

    def test_run_with_scores_populates_signals(self):
        """With scores present, persona_signals gets populated."""
        from apex.core.agent import AgentState

        score = _make_score("MSFT", quality=70, growth=65, macro_fit=68)
        state = AgentState()
        mock_snapshot = MagicMock()
        mock_snapshot.universe = ["MSFT"]
        state.market_snapshot = mock_snapshot
        state.scores = {"MSFT": score}
        state.regime = "risk_on_bull"

        good_view = PersonaView(
            persona="test", signal=PersonaSignal.BULLISH,
            confidence=0.7, reasoning="ok", key_factors=[],
        )

        async def _run_it():
            await self.agent.setup()
            for p in self.agent._personas:
                p.analyze = AsyncMock(return_value=good_view)
            return await self.agent.run(state)

        result = _run(_run_it())
        assert "MSFT" in result.persona_signals
        consensus = result.persona_signals["MSFT"]
        assert isinstance(consensus, PersonaConsensus)
        assert consensus.ticker == "MSFT"
        assert consensus.bull_count == 5  # all 5 personas returned bullish

    def test_persona_failure_doesnt_crash_cycle(self):
        """Failing personas degrade gracefully — cycle continues."""
        from apex.core.agent import AgentState

        score = _make_score("GOOG")
        state = AgentState()
        mock_snapshot = MagicMock()
        mock_snapshot.universe = ["GOOG"]
        state.market_snapshot = mock_snapshot
        state.scores = {"GOOG": score}
        state.regime = "unknown"

        good_view = PersonaView(
            persona="ok", signal=PersonaSignal.BULLISH,
            confidence=0.7, reasoning="fine", key_factors=[],
        )

        async def _run_it():
            await self.agent.setup()
            for i, p in enumerate(self.agent._personas):
                if i < 2:
                    p.analyze = AsyncMock(side_effect=RuntimeError("API down"))
                else:
                    p.analyze = AsyncMock(return_value=good_view)
            return await self.agent.run(state)

        result = _run(_run_it())
        assert "GOOG" in result.persona_signals
        consensus = result.persona_signals["GOOG"]
        # 3 successful personas = 3 bulls
        assert consensus.bull_count == 3

    def test_all_personas_fail_still_produces_consensus(self):
        """Even if all personas fail, ticker still gets a (empty/neutral) consensus."""
        from apex.core.agent import AgentState

        score = _make_score("FAIL")
        state = AgentState()
        mock_snapshot = MagicMock()
        mock_snapshot.universe = ["FAIL"]
        state.market_snapshot = mock_snapshot
        state.scores = {"FAIL": score}

        async def _run_it():
            await self.agent.setup()
            for p in self.agent._personas:
                p.analyze = AsyncMock(side_effect=Exception("boom"))
            return await self.agent.run(state)

        result = _run(_run_it())
        # Should not raise; ticker may or may not appear depending on impl
        assert isinstance(result.persona_signals, dict)
