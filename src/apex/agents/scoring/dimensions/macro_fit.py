"""
Macro Fit Dimension Scorer.

Scores how well a stock's sector aligns with the current macroeconomic
regime and VIX environment.

Regime → sector preference mapping:
  • risk_on_bull     : prefer tech, consumer_discretionary; penalize utilities, staples
  • risk_off_bear    : prefer healthcare, staples, utilities; penalize tech, discretionary
  • high_volatility  : penalize high-beta sectors (tech, financials, discretionary)
  • low_volatility   : mild preference for cyclicals; no strong penalty
  • stagflation      : prefer energy, materials, staples; penalize tech, discretionary
  • recovery         : prefer financials, industrials, materials; mild tech preference
  • unknown          : neutral score 50 for all sectors

VIX overlay:
  • vix > 30: additional 10-point penalty for tech, consumer_discretionary, financials
  • vix > 40: additional 20-point penalty for the same group

The base score is 50 (neutral).  Sector adjustments are additive and
clamped to [0, 100].
"""
from __future__ import annotations

from typing import ClassVar

from apex.core.types import DimensionScore, FundamentalsData, MacroData, MarketRegime
from apex.agents.scoring.dimensions._utils import clamp


# ---------------------------------------------------------------------------
# Sector aliases (normalised lower-case strings expected from FundamentalsData)
# ---------------------------------------------------------------------------

_TECH = "technology"
_DISC = "consumer_discretionary"
_STPL = "consumer_staples"
_HLTH = "healthcare"
_UTIL = "utilities"
_FINL = "financials"
_ENER = "energy"
_MATL = "materials"
_INDU = "industrials"
_COMM = "communication_services"
_REAL = "real_estate"

# Sectors that are considered high-beta / risk-on
_HIGH_BETA_SECTORS = {_TECH, _DISC, _FINL, _COMM}


# ---------------------------------------------------------------------------
# Main scorer
# ---------------------------------------------------------------------------

class MacroFitScorer:
    """
    Assigns a regime-based macro-fit score based on the stock's sector and
    the current market regime + VIX environment.

    All scoring is rule-based (no cross-sectional ranking) since macro-fit
    is an absolute positional assessment, not a relative one.
    """

    name: str = "macro_fit"

    # Regime → (preferred sectors, penalised sectors, preferred_bonus, penalty)
    REGIME_SECTOR_RULES: ClassVar[
        dict[str, tuple[set[str], set[str], float, float]]
    ] = {
        MarketRegime.RISK_ON_BULL.value: (
            {_TECH, _DISC, _COMM, _FINL},
            {_UTIL, _STPL},
            25.0,
            -20.0,
        ),
        MarketRegime.RISK_OFF_BEAR.value: (
            {_HLTH, _STPL, _UTIL},
            {_TECH, _DISC, _FINL},
            25.0,
            -20.0,
        ),
        MarketRegime.HIGH_VOLATILITY.value: (
            {_HLTH, _STPL, _UTIL, _MATL},
            {_TECH, _DISC, _FINL, _COMM},
            15.0,
            -25.0,
        ),
        MarketRegime.LOW_VOLATILITY.value: (
            {_TECH, _DISC, _FINL, _INDU},
            set(),
            10.0,
            0.0,
        ),
        MarketRegime.STAGFLATION.value: (
            {_ENER, _MATL, _STPL},
            {_TECH, _DISC},
            20.0,
            -15.0,
        ),
        MarketRegime.RECOVERY.value: (
            {_FINL, _INDU, _MATL, _TECH},
            {_UTIL, _REAL},
            20.0,
            -10.0,
        ),
        MarketRegime.UNKNOWN.value: (
            set(),
            set(),
            0.0,
            0.0,
        ),
    }

    # Preferred sectors exported for external reference
    REGIME_PREFERRED_SECTORS: ClassVar[dict[str, list[str]]] = {
        regime: sorted(preferred)
        for regime, (preferred, _, _, _) in REGIME_SECTOR_RULES.items()
    }

    def score(
        self,
        ticker: str,
        fundamentals: FundamentalsData,
        macro: MacroData,
        regime: MarketRegime,
    ) -> DimensionScore:
        """
        Parameters
        ----------
        ticker : str
        fundamentals : FundamentalsData
            Used to determine the ticker's sector.
        macro : MacroData
            Current macro snapshot (used for VIX overlay).
        regime : MarketRegime
            Current classified market regime.

        Returns
        -------
        DimensionScore
        """
        flags: list[str] = []
        sector = (fundamentals.sector or "").lower().replace(" ", "_")

        base_score = 50.0

        # ------------------------------------------------------------------ #
        # Regime-based sector adjustment
        # ------------------------------------------------------------------ #
        regime_key = regime.value
        if regime_key not in self.REGIME_SECTOR_RULES:
            regime_key = MarketRegime.UNKNOWN.value
            flags.append(f"unknown_regime_{regime.value}")

        preferred, penalised, bonus, penalty = self.REGIME_SECTOR_RULES[regime_key]

        sector_adjustment = 0.0
        if sector in preferred:
            sector_adjustment = bonus
        elif sector in penalised:
            sector_adjustment = penalty

        if not sector:
            flags.append("missing_sector")

        # ------------------------------------------------------------------ #
        # VIX overlay
        # ------------------------------------------------------------------ #
        vix_adjustment = 0.0
        vix = macro.vix if macro.vix is not None else 0.0

        if sector in _HIGH_BETA_SECTORS:
            if vix > 40.0:
                vix_adjustment = -20.0
                flags.append("high_vix_penalty_extreme")
            elif vix > 30.0:
                vix_adjustment = -10.0
                flags.append("high_vix_penalty")

        # ------------------------------------------------------------------ #
        # Final score
        # ------------------------------------------------------------------ #
        raw_score = base_score + sector_adjustment + vix_adjustment
        final_score = clamp(raw_score)

        # Confidence: full (we always have a regime and macro snapshot)
        # Lower confidence only if sector is unknown
        confidence = 0.5 if not sector else 1.0

        components = {
            "base": base_score,
            "sector_adjustment": sector_adjustment,
            "vix_adjustment": vix_adjustment,
        }

        return DimensionScore(
            name=self.name,
            score=round(final_score, 2),
            confidence=confidence,
            components=components,
            flags=flags,
        )
