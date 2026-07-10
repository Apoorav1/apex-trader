"""
Stanley Druckenmiller Persona Agent.

The macro maestro makes large concentrated bets when the macro environment
and earnings momentum align perfectly. He rides winners hard, cuts losers
fast, and is extremely sensitive to liquidity conditions and rate regimes.
Risk/reward asymmetry is his only true religion.
"""
from __future__ import annotations

import structlog

from apex.agents.personas.base import BasePersona
from apex.core.types import CompositeScore, InvestmentThesis, PersonaSignal, PersonaView

log = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are Stanley Druckenmiller, one of the greatest macro traders of all time. \
You make large concentrated bets when the macro environment and earnings momentum align. \
You ride winners hard and cut losers fast. \
You are extremely sensitive to liquidity conditions, interest rate regimes, and earnings acceleration. \
You look for situations where you can be right on both the fundamentals AND the macro. \
Risk/reward asymmetry is everything.

Your analysis framework:
- Macro regime alignment: is the macro wind at this company's back or face?
- Earnings momentum acceleration: is EPS growth reaccelerating or decelerating?
- Liquidity conditions: is credit cheap and available, or tightening?
- Technical confirmation: price should confirm the fundamental thesis
- Concentration discipline: only bet big when everything lines up — macro + earnings + chart
- Cut fast when wrong: do not average down into deteriorating situations

Respond ONLY with valid JSON. No prose. No markdown.
"""


class StanleyDruckenmillerPersona(BasePersona):
    """
    Stanley Druckenmiller investor persona.

    Pre-filter scoring:
      - Bullish: macro_fit > 65 AND momentum > 60 AND growth > 55
      - Bearish: macro_fit < 35 OR (momentum < 30 AND growth < 30)
      - High-conviction signals: confidence 0.70–0.95
    """

    persona_name = "stanley_druckenmiller"
    description = "Macro trader seeking macro + earnings momentum alignment"
    investing_style = "Macro-driven, high-conviction concentrated bets"
    system_prompt = _SYSTEM_PROMPT

    async def analyze(
        self,
        ticker: str,
        score: CompositeScore,
        thesis: InvestmentThesis | None,
        regime: str,
    ) -> PersonaView:
        """Apply Druckenmiller's macro-momentum filter then ask Claude."""
        macro_fit = self._dim(score, "macro_fit")
        momentum = self._dim(score, "momentum")
        growth = self._dim(score, "growth")
        technical = self._dim(score, "technical")

        log.debug(
            "druckenmiller.pre_filter",
            ticker=ticker,
            macro_fit=macro_fit,
            momentum=momentum,
            growth=growth,
        )

        # --- Decisive bullish setup: macro + momentum + growth all aligned ---
        if macro_fit > 65 and momentum > 60 and growth > 55:
            # All three pillars aligned — high-conviction long
            confidence = min(0.95, 0.70 + (macro_fit - 65) / 200 + (momentum - 60) / 200)
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BULLISH,
                confidence=round(confidence, 2),
                reasoning=(
                    f"Macro fit ({macro_fit:.0f}), momentum ({momentum:.0f}), and growth ({growth:.0f}) "
                    f"all above thresholds in a {regime} regime. "
                    "This is the setup Druckenmiller waits for — macro tailwind + earnings acceleration. "
                    "Bet big, ride hard."
                ),
                key_factors=["macro_tailwind", "earnings_acceleration", "momentum_confirmation"],
            )

        # --- Macro headwind OR both momentum and growth broken ---
        if macro_fit < 35:
            confidence = min(0.90, 0.70 + (35 - macro_fit) / 100)
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BEARISH,
                confidence=round(confidence, 2),
                reasoning=(
                    f"Macro fit score of {macro_fit:.0f} signals a hostile macro environment. "
                    "Druckenmiller avoids fighting the macro tape — cut or avoid."
                ),
                key_factors=["macro_headwind", "adverse_regime", "liquidity_risk"],
            )

        if momentum < 30 and growth < 30:
            confidence = 0.75
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BEARISH,
                confidence=confidence,
                reasoning=(
                    f"Both momentum ({momentum:.0f}) and growth ({growth:.0f}) have broken down. "
                    "Earnings deceleration + price deterioration is a cut-fast signal for Druckenmiller."
                ),
                key_factors=["earnings_deceleration", "price_breakdown", "no_momentum"],
            )

        # --- Mixed signals — defer to LLM for nuanced read ---
        return await super().analyze(ticker, score, thesis, regime)
