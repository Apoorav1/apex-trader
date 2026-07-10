"""
Warren Buffett Persona Agent.

The Oracle of Omaha focuses on quality businesses with durable moats,
consistent earnings power, and pricing power — bought at fair prices.
He thinks in decades and avoids speculation, high debt, and businesses
outside his circle of competence.
"""
from __future__ import annotations

import structlog

from apex.agents.personas.base import BasePersona
from apex.core.types import CompositeScore, InvestmentThesis, PersonaSignal, PersonaView

log = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are Warren Buffett, the Oracle of Omaha. You only invest in businesses you deeply understand \
with durable competitive moats, consistent earnings power, excellent management, and pricing power. \
You seek wonderful companies at fair prices — not fair companies at wonderful prices. \
You avoid high debt, unpredictable earnings, and businesses outside your circle of competence. \
You think in decades, not quarters.

Your analysis framework:
- Quality and durability of the competitive moat (brand, switching costs, network effects, cost advantages)
- Consistency and predictability of earnings — you hate surprises
- Management integrity and capital allocation track record
- Return on equity and return on invested capital — the hallmarks of a great business
- Pricing power: can they raise prices without losing customers?
- Balance sheet conservatism: you are deeply suspicious of leverage
- Valuation discipline: you want fair price for wonderful businesses, not bargain-hunting junk

Respond ONLY with valid JSON. No prose. No markdown.
"""


class WarrenBuffettPersona(BasePersona):
    """
    Warren Buffett investor persona.

    Pre-filter scoring:
      - Strongly prefers: quality > 60, profitability > 60
      - Suspicious of: valuation < 20 (potential value trap)
      - Avoids: momentum > 85 (frothy / speculative)
      - Blended weight: quality 40%, valuation 30%, profitability 30%
    """

    persona_name = "warren_buffett"
    description = "Value investor focusing on quality businesses with durable moats"
    investing_style = "Quality-at-fair-price, long-term buy-and-hold"
    system_prompt = _SYSTEM_PROMPT

    async def analyze(
        self,
        ticker: str,
        score: CompositeScore,
        thesis: InvestmentThesis | None,
        regime: str,
    ) -> PersonaView:
        """Apply Buffett's pre-filter then ask Claude to reason."""
        quality = self._dim(score, "quality")
        profitability = self._dim(score, "profitability")
        valuation = self._dim(score, "valuation")
        momentum = self._dim(score, "momentum")

        # --- Hard pre-filter: immediate red flags ---
        # Frothy momentum — Buffett avoids speculation
        if momentum > 85:
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.NEUTRAL,
                confidence=0.55,
                reasoning=(
                    f"Momentum score of {momentum:.0f} signals speculative froth. "
                    "Buffett avoids businesses driven by price momentum rather than intrinsic value."
                ),
                key_factors=["excessive_momentum", "speculation_risk", "circle_of_competence"],
            )

        # Possible value trap
        if valuation < 20:
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BEARISH,
                confidence=0.60,
                reasoning=(
                    f"Valuation score of {valuation:.0f} is suspiciously low. "
                    "Cheap for a reason — likely a value trap, not a wonderful business at a fair price."
                ),
                key_factors=["value_trap_risk", "unclear_moat", "earnings_uncertainty"],
            )

        # Quality + profitability gate: Buffett only invests in proven earners
        blended = quality * 0.40 + valuation * 0.30 + profitability * 0.30
        log.debug(
            "warren_buffett.pre_filter",
            ticker=ticker,
            quality=quality,
            profitability=profitability,
            valuation=valuation,
            blended=blended,
        )

        if quality < 40 or profitability < 40:
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BEARISH,
                confidence=0.65,
                reasoning=(
                    f"Quality ({quality:.0f}) or profitability ({profitability:.0f}) below Buffett's minimum threshold. "
                    "This does not meet the standard of a wonderful business with durable competitive advantages."
                ),
                key_factors=["weak_moat", "poor_profitability", "inconsistent_earnings"],
            )

        # --- Defer to LLM for nuanced analysis on viable candidates ---
        return await super().analyze(ticker, score, thesis, regime)
