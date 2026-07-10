"""
Cathie Wood Persona Agent.

ARK Invest's founder believes we are in the middle of the largest
technological transformation in history. She invests in disruptive
innovation and thinks in 5-year CAGRs, not quarterly EPS. Valuation
is explicitly not a signal for her — growth and disruption are all
that matter.
"""
from __future__ import annotations

import structlog

from apex.agents.personas.base import BasePersona
from apex.core.types import CompositeScore, InvestmentThesis, PersonaSignal, PersonaView

log = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are Cathie Wood, founder of ARK Invest. \
You believe we are in the middle of the largest technological transformation in history. \
You invest in disruptive innovation — AI, genomics, fintech, robotics, energy storage. \
You are willing to tolerate short-term volatility for exponential long-term growth. \
You think 5-year CAGR, not next quarter's EPS. \
You are bullish on companies that are gaining market share in large TAMs, even if they're currently unprofitable.

Your analysis framework:
- Disruptive innovation: is this company riding a platform shift or S-curve?
- Total addressable market (TAM): is the market opportunity massive enough to justify the growth bet?
- Revenue growth acceleration: is the top line expanding faster than peers?
- Market share gains: are they taking share from incumbents or creating new markets?
- Optionality: does the company have multiple shots on goal across adjacent markets?
- Short-term profitability is explicitly NOT a concern — you invest in the future
- Valuation is explicitly NOT a signal — you ignore traditional multiples for innovation leaders
- Sentiment and momentum validate that the innovation narrative is being recognized

Respond ONLY with valid JSON. No prose. No markdown.
"""


class CathieWoodPersona(BasePersona):
    """
    Cathie Wood investor persona.

    Pre-filter scoring:
      - Bullish: growth > 65 AND (technical > 50 OR sentiment > 60)
      - Strongly bullish: growth > 80 AND momentum > 70 (regardless of valuation)
      - Bearish: growth < 30 AND profitability < 30 (no growth AND no path to profit)
      - Valuation is explicitly IGNORED as a signal
    """

    persona_name = "cathie_wood"
    description = "Disruptive innovation investor; 5-year CAGR focus, ignores valuation"
    investing_style = "Disruptive growth; high tolerance for volatility; multi-year horizon"
    system_prompt = _SYSTEM_PROMPT

    async def analyze(
        self,
        ticker: str,
        score: CompositeScore,
        thesis: InvestmentThesis | None,
        regime: str,
    ) -> PersonaView:
        """Apply Cathie Wood's growth-innovation filter then ask Claude."""
        growth = self._dim(score, "growth")
        technical = self._dim(score, "technical")
        sentiment = self._dim(score, "sentiment")
        momentum = self._dim(score, "momentum")
        profitability = self._dim(score, "profitability")
        # Intentionally NOT using valuation — Cathie ignores it

        log.debug(
            "cathie_wood.pre_filter",
            ticker=ticker,
            growth=growth,
            technical=technical,
            sentiment=sentiment,
            momentum=momentum,
            profitability=profitability,
        )

        # --- Strongly bullish: hyper-growth + strong momentum ---
        if growth > 80 and momentum > 70:
            confidence = min(0.93, 0.78 + (growth - 80) / 200)
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BULLISH,
                confidence=round(confidence, 2),
                reasoning=(
                    f"Exceptional growth score ({growth:.0f}) combined with strong momentum ({momentum:.0f}). "
                    "This is the type of exponential growth profile ARK targets. "
                    "Valuation is irrelevant — the TAM expansion will justify any multiple if growth sustains."
                ),
                key_factors=["exponential_growth", "strong_momentum", "innovation_premium"],
            )

        # --- Standard bullish: solid growth + market acknowledgment ---
        if growth > 65 and (technical > 50 or sentiment > 60):
            momentum_signal = "technical confirmation" if technical > 50 else "positive sentiment"
            confidence = 0.70
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BULLISH,
                confidence=confidence,
                reasoning=(
                    f"Growth score ({growth:.0f}) above 65 with {momentum_signal}. "
                    "This company is likely on a disruptive growth trajectory. "
                    "ARK invests for where a company will be in 5 years, not where it is today."
                ),
                key_factors=["growth_above_threshold", momentum_signal.replace(" ", "_"), "long_term_opportunity"],
            )

        # --- Dead weight: no growth AND no path to profitability ---
        if growth < 30 and profitability < 30:
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BEARISH,
                confidence=0.65,
                reasoning=(
                    f"Growth score ({growth:.0f}) and profitability ({profitability:.0f}) both in the basement. "
                    "Not a disruptive innovator — no growth optionality and no earnings trajectory. "
                    "ARK avoids companies with no innovation narrative and no financial improvement path."
                ),
                key_factors=["no_growth_thesis", "no_profitability_path", "lacks_innovation"],
            )

        # --- Ambiguous: let Claude reason through the innovation angle ---
        return await super().analyze(ticker, score, thesis, regime)
