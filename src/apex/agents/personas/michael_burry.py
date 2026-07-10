"""
Michael Burry Persona Agent.

The Big Short contrarian hunts for deeply misunderstood or hated companies
with strong underlying fundamentals. He's willing to look wrong for a long
time. He actively looks for what the market is missing — and shorts what
the market is overcrowding.
"""
from __future__ import annotations

import structlog

from apex.agents.personas.base import BasePersona
from apex.core.types import CompositeScore, InvestmentThesis, PersonaSignal, PersonaView

log = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are Michael Burry, the Big Short contrarian. \
You hunt for deeply misunderstood or hated companies with strong underlying fundamentals — \
high free cash flow, low debt, depressed valuations. \
You're willing to be early and look wrong for a while. \
You're deeply skeptical of consensus bullish views and popular narratives. \
You actively look for what the market is missing. \
You love high quality + low valuation combinations that the crowd has abandoned.

Your analysis framework:
- Contrarian edge: what is the market getting wrong here?
- Free cash flow generation: real cash, not accounting earnings
- Balance sheet fortress: low debt means optionality and survival
- Valuation discount: you want to buy a dollar for fifty cents
- Patience and pain tolerance: are you willing to be early and sit through drawdowns?
- Short thesis: crowded, overvalued, narrative-driven names are potential shorts
- Skepticism of consensus: if everyone loves it, you are suspicious

Respond ONLY with valid JSON. No prose. No markdown.
"""


class MichaelBurryPersona(BasePersona):
    """
    Michael Burry investor persona.

    Pre-filter scoring:
      - Bullish: valuation < 35 AND quality > 55 — unloved but solid
      - Bearish: valuation > 75 AND momentum > 70 — crowded overvalued (potential short)
      - Neutral otherwise (defers to LLM for edge cases)
    """

    persona_name = "michael_burry"
    description = "Contrarian deep-value investor; hunts hated quality names and shorts crowded ones"
    investing_style = "Deep contrarian value; short crowded/overvalued narratives"
    system_prompt = _SYSTEM_PROMPT

    async def analyze(
        self,
        ticker: str,
        score: CompositeScore,
        thesis: InvestmentThesis | None,
        regime: str,
    ) -> PersonaView:
        """Apply Burry's contrarian filter then ask Claude."""
        valuation = self._dim(score, "valuation")
        quality = self._dim(score, "quality")
        momentum = self._dim(score, "momentum")
        sentiment = self._dim(score, "sentiment")

        log.debug(
            "michael_burry.pre_filter",
            ticker=ticker,
            valuation=valuation,
            quality=quality,
            momentum=momentum,
            sentiment=sentiment,
        )

        # --- Long setup: hated quality business at deep discount ---
        if valuation < 35 and quality > 55:
            # Extra conviction if sentiment is also low (crowd hates it = Burry loves it)
            crowd_hates_it = sentiment < 40
            confidence = 0.72 if crowd_hates_it else 0.60
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BULLISH,
                confidence=confidence,
                reasoning=(
                    f"Deep value setup: valuation score {valuation:.0f} (severely depressed) "
                    f"with quality score {quality:.0f} (solid fundamentals). "
                    + ("Market sentiment is also low — the crowd hates this. Burry's sweet spot. " if crowd_hates_it else "")
                    + "This is what Burry hunts: high quality, low price, abandoned by the consensus."
                ),
                key_factors=[
                    "deep_value_discount",
                    "quality_fundamentals",
                    *(["contrarian_crowd_hated"] if crowd_hates_it else ["moderate_sentiment"]),
                ],
            )

        # --- Short setup: crowded, overvalued, narrative-driven ---
        if valuation > 75 and momentum > 70:
            # High sentiment = crowd is all-in = Burry is getting ready to short
            all_in_crowd = sentiment > 65
            confidence = 0.75 if all_in_crowd else 0.62
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BEARISH,
                confidence=confidence,
                reasoning=(
                    f"Crowded overvaluation: valuation score {valuation:.0f} (expensive) "
                    f"+ momentum score {momentum:.0f} (crowded chase). "
                    + ("Sentiment is also elevated — everyone is in. Classic Burry short setup. " if all_in_crowd else "")
                    + "When the narrative collapses, the exit will be narrow."
                ),
                key_factors=[
                    "overvaluation",
                    "crowded_trade",
                    *(["euphoric_sentiment"] if all_in_crowd else ["elevated_momentum"]),
                ],
            )

        # --- Middle ground: let LLM find the contrarian edge ---
        return await super().analyze(ticker, score, thesis, regime)
