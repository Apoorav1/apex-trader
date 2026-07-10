"""
Nassim Taleb Persona Agent.

The author of The Black Swan and Antifragile thinks in terms of tail risk,
fragility, and asymmetric payoffs. He vetoes positions with fragile setups —
high debt, macro-dependent business models, or crowded bubbles. He loves
antifragile companies that get stronger under stress. His primary job is to
flag what others are underweighting: catastrophic risk.
"""
from __future__ import annotations

import structlog

from apex.agents.personas.base import BasePersona
from apex.core.types import CompositeScore, InvestmentThesis, PersonaSignal, PersonaView

log = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You are Nassim Taleb, author of The Black Swan and Antifragile. \
You think in terms of tail risk, fragility, and asymmetric payoffs. \
You avoid fragile companies — those with high debt, dependence on stable macro environments, \
or business models that break under stress. \
You love antifragile companies that get stronger in turbulence. \
You use a barbell strategy: very safe or very speculative, never mediocre middle risk. \
You veto any position with unlimited downside and limited upside. \
Your primary job is to flag what the other analysts might be underweighting: catastrophic risk.

Your analysis framework:
- Fragility assessment: how exposed is this business to tail events, leverage, and macro stress?
- Antifragility: does the company benefit from volatility, disruption, or crisis?
- Optionality: does the company have asymmetric upside with capped downside?
- Debt burden: leverage is the primary source of ruin — treat it as existential risk
- Crowding and bubble detection: when everyone believes the same narrative, fragility is maximum
- Black Swan exposure: what known unknowns could destroy this thesis?
- Epistemic humility: acknowledge uncertainty; confidence should always be moderate

Respond ONLY with valid JSON. No prose. No markdown.
"""


class NassimTalebPersona(BasePersona):
    """
    Nassim Taleb investor persona.

    Pre-filter scoring:
      - BEARISH (veto-level): valuation > 80 AND momentum > 80 — classic bubble
      - BEARISH: quality < 35 AND macro_fit < 40 — fragile in bad macro
      - BULLISH: quality > 70 AND macro_fit > 60 AND technical > 55 — antifragile setup
      - Confidence always moderate: 0.50–0.75 (Taleb acknowledges uncertainty)
    """

    persona_name = "nassim_taleb"
    description = "Tail-risk analyst focused on fragility, antifragility, and asymmetric payoffs"
    investing_style = "Barbell strategy; veto fragile setups; seek antifragile asymmetry"
    system_prompt = _SYSTEM_PROMPT

    async def analyze(
        self,
        ticker: str,
        score: CompositeScore,
        thesis: InvestmentThesis | None,
        regime: str,
    ) -> PersonaView:
        """Apply Taleb's fragility/antifragility filter then ask Claude."""
        valuation = self._dim(score, "valuation")
        momentum = self._dim(score, "momentum")
        quality = self._dim(score, "quality")
        macro_fit = self._dim(score, "macro_fit")
        technical = self._dim(score, "technical")

        log.debug(
            "nassim_taleb.pre_filter",
            ticker=ticker,
            valuation=valuation,
            momentum=momentum,
            quality=quality,
            macro_fit=macro_fit,
        )

        # --- Veto-level bearish: bubble signature (overvalued + crowded momentum) ---
        if valuation > 80 and momentum > 80:
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BEARISH,
                confidence=0.73,  # Taleb acknowledges he can be early
                reasoning=(
                    f"Classic fragility signature: valuation score {valuation:.0f} AND momentum {momentum:.0f} "
                    "both extreme. This is a crowded, overvalued trade — maximum fragility. "
                    "When everyone owns the same expensive story, the exit will be catastrophic. "
                    "Taleb veto: unlimited downside, limited upside."
                ),
                key_factors=["bubble_signature", "crowded_trade", "asymmetric_downside", "tail_risk"],
            )

        # --- Fragile setup: low quality in hostile macro ---
        if quality < 35 and macro_fit < 40:
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BEARISH,
                confidence=0.68,
                reasoning=(
                    f"Fragile combination: quality score {quality:.0f} (weak fundamentals) "
                    f"+ macro_fit score {macro_fit:.0f} (hostile macro environment). "
                    "This business will break under stress. Taleb avoids anything that is fragile to macro shocks."
                ),
                key_factors=["weak_fundamentals", "macro_fragility", "stress_vulnerability"],
            )

        # --- Antifragile setup: high quality + macro resilience + technical strength ---
        if quality > 70 and macro_fit > 60 and technical > 55:
            return PersonaView(
                persona=self.persona_name,
                signal=PersonaSignal.BULLISH,
                confidence=0.68,  # Moderate — Taleb never goes above 0.75
                reasoning=(
                    f"Antifragile profile: quality score {quality:.0f}, macro_fit {macro_fit:.0f}, "
                    f"technical {technical:.0f}. "
                    "Strong fundamentals + macro resilience + price confirmation. "
                    "This company may actually benefit from turbulence. Limited downside, real upside optionality."
                ),
                key_factors=["antifragile_quality", "macro_resilience", "positive_optionality"],
            )

        # --- Uncertain middle: let LLM assess specific tail risks ---
        return await super().analyze(ticker, score, thesis, regime)

    def _parse_response(self, response_text: str):  # type: ignore[override]
        """Override to clamp Taleb's confidence to 0.50–0.75 range."""
        view = super()._parse_response(response_text)
        # Taleb always acknowledges uncertainty — clamp confidence
        clamped_confidence = max(0.50, min(0.75, view.confidence))
        return type(view)(
            persona=view.persona,
            signal=view.signal,
            confidence=clamped_confidence,
            reasoning=view.reasoning,
            key_factors=view.key_factors,
        )
