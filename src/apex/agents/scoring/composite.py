"""
APEX Composite Scorer.

Combines all eight scoring dimensions into a single 0–100 composite score
with optional regime-aware weight adjustment and universe-relative
percentile ranking.

Dimension scorers:
  ┌─────────────────────┬────────────────────────────────────────────────────┐
  │ Dimension           │ Scorer class                                       │
  ├─────────────────────┼────────────────────────────────────────────────────┤
  │ valuation           │ ValuationScorer                                    │
  │ growth              │ GrowthScorer                                       │
  │ quality             │ QualityScorer                                      │
  │ momentum            │ MomentumScorer                                     │
  │ profitability       │ ProfitabilityScorer                                │
  │ sentiment           │ SentimentScorer                                    │
  │ macro_fit           │ MacroFitScorer                                     │
  │ technical           │ TechnicalScorer                                    │
  │ capital_efficiency  │ CapitalEfficiencyScorer                            │
  └─────────────────────┴────────────────────────────────────────────────────┘

Regime weight overrides:
  - RISK_OFF_BEAR / HIGH_VOLATILITY: shift weight toward quality + valuation
  - RISK_ON_BULL / RECOVERY: increase momentum + growth weight

Percentile ranks are computed after all tickers in the universe are scored
so that each ticker's rank is relative to its peers in the same cycle.
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import pandas as pd

from apex.core.config import ScoringWeights
from apex.core.types import (
    AnalystEstimates,
    CompositeScore,
    DimensionScore,
    FundamentalsData,
    InsiderTransaction,
    MacroData,
    MarketRegime,
    NewsItem,
)
from apex.agents.scoring.dimensions.capital_efficiency import CapitalEfficiencyScorer
from apex.agents.scoring.dimensions.growth import GrowthScorer
from apex.agents.scoring.dimensions.macro_fit import MacroFitScorer
from apex.agents.scoring.dimensions.momentum import MomentumScorer
from apex.agents.scoring.dimensions.profitability import ProfitabilityScorer
from apex.agents.scoring.dimensions.quality import QualityScorer
from apex.agents.scoring.dimensions.sentiment import SentimentScorer
from apex.agents.scoring.dimensions.technical import TechnicalScorer
from apex.agents.scoring.dimensions.valuation import ValuationScorer
from apex.agents.scoring.dimensions._utils import percentile_rank, weighted_avg


# ---------------------------------------------------------------------------
# Regime weight overrides
# ---------------------------------------------------------------------------

# Each entry: dimension → multiplier applied to the base weight in that regime.
# Multipliers are then renormalized so they sum to 1.0.
_REGIME_WEIGHT_MULTIPLIERS: dict[str, dict[str, float]] = {
    MarketRegime.RISK_OFF_BEAR.value: {
        "quality":    2.0,
        "valuation":  1.5,
        "momentum":   0.5,
        "sentiment":  0.5,
        "growth":     0.7,
    },
    MarketRegime.HIGH_VOLATILITY.value: {
        "quality":    1.8,
        "valuation":  1.5,
        "macro_fit":  1.5,
        "momentum":   0.6,
        "technical":  0.6,
    },
    MarketRegime.RISK_ON_BULL.value: {
        "momentum":   1.5,
        "growth":     1.5,
        "quality":    0.8,
        "valuation":  0.7,
    },
    MarketRegime.RECOVERY.value: {
        "growth":     1.5,
        "momentum":   1.3,
        "quality":    1.2,
        "valuation":  0.8,
    },
    MarketRegime.STAGFLATION.value: {
        "valuation":  1.5,
        "quality":    1.5,
        "macro_fit":  2.0,
        "growth":     0.5,
        "momentum":   0.7,
    },
    MarketRegime.LOW_VOLATILITY.value: {
        "momentum":   1.2,
        "technical":  1.2,
        "profitability": 1.2,
    },
}


def _apply_regime_weights(
    base_weights: ScoringWeights,
    regime: MarketRegime,
) -> dict[str, float]:
    """
    Apply regime-based multipliers to base scoring weights and renormalize
    so that the result always sums to 1.0.

    Returns a plain dict mapping dimension name → weight.
    """
    weights = {
        "valuation":          base_weights.valuation,
        "growth":             base_weights.growth,
        "quality":            base_weights.quality,
        "momentum":           base_weights.momentum,
        "profitability":      base_weights.profitability,
        "sentiment":          base_weights.sentiment,
        "macro_fit":          base_weights.macro_fit,
        "technical":          base_weights.technical,
        "capital_efficiency": base_weights.capital_efficiency,
    }

    multipliers = _REGIME_WEIGHT_MULTIPLIERS.get(regime.value, {})
    if multipliers:
        for dim, mult in multipliers.items():
            if dim in weights:
                weights[dim] *= mult

    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}

    return weights


# ---------------------------------------------------------------------------
# CompositeScorer
# ---------------------------------------------------------------------------

class CompositeScorer:
    """
    Orchestrates all dimension scorers and combines their outputs into a
    single CompositeScore per ticker, including universe-relative percentile
    ranking.

    Parameters
    ----------
    weights : ScoringWeights
        Base dimension weights (from system config).
    regime_aware : bool
        If True, weights are dynamically adjusted based on current MarketRegime.
    """

    def __init__(
        self,
        weights: ScoringWeights,
        regime_aware: bool = True,
    ) -> None:
        self._base_weights = weights
        self._regime_aware = regime_aware

        # Instantiate scorers once
        self._valuation = ValuationScorer()
        self._growth = GrowthScorer()
        self._quality = QualityScorer()
        self._momentum = MomentumScorer()
        self._profitability = ProfitabilityScorer()
        self._sentiment = SentimentScorer()
        self._macro_fit = MacroFitScorer()
        self._technical = TechnicalScorer()
        self._capital_efficiency = CapitalEfficiencyScorer()

    # ---------------------------------------------------------------------- #
    # Public API
    # ---------------------------------------------------------------------- #

    def score_ticker(
        self,
        ticker: str,
        fundamentals: FundamentalsData | None,
        features: pd.Series | None,
        news: list[NewsItem],
        analyst_estimates: AnalystEstimates | None,
        insider_activity: list[InsiderTransaction],
        macro: MacroData | None,
        regime: MarketRegime,
        universe_fundamentals: dict[str, FundamentalsData],
        universe_features: dict[str, pd.Series],
    ) -> CompositeScore:
        """
        Score a single ticker.

        Note: `percentile_rank` will be 50.0 (neutral) until the caller
        invokes `score_universe()` which computes the cross-sectional rank.

        Parameters
        ----------
        ticker : str
        fundamentals : FundamentalsData | None
        features : pd.Series | None
            Latest row of the FeaturePipeline output; None disables momentum
            and technical dimensions.
        news : list[NewsItem]
        analyst_estimates : AnalystEstimates | None
        insider_activity : list[InsiderTransaction]
        macro : MacroData | None
        regime : MarketRegime
        universe_fundamentals : dict[str, FundamentalsData]
        universe_features : dict[str, pd.Series]

        Returns
        -------
        CompositeScore
        """
        now = datetime.utcnow()
        dimension_scores: dict[str, DimensionScore] = {}
        data_quality_flags: list[str] = []

        # ------------------------------------------------------------------ #
        # 1. Valuation
        # ------------------------------------------------------------------ #
        if fundamentals is not None:
            try:
                dim = self._valuation.score(ticker, fundamentals, universe_fundamentals)
                dimension_scores["valuation"] = dim
            except Exception as exc:
                data_quality_flags.append(f"valuation_error:{exc!r}")
        else:
            data_quality_flags.append("missing_fundamentals_valuation")

        # ------------------------------------------------------------------ #
        # 2. Growth
        # ------------------------------------------------------------------ #
        if fundamentals is not None:
            try:
                dim = self._growth.score(
                    ticker, fundamentals, analyst_estimates, universe_fundamentals
                )
                dimension_scores["growth"] = dim
            except Exception as exc:
                data_quality_flags.append(f"growth_error:{exc!r}")
        else:
            data_quality_flags.append("missing_fundamentals_growth")

        # ------------------------------------------------------------------ #
        # 3. Quality
        # ------------------------------------------------------------------ #
        if fundamentals is not None:
            try:
                dim = self._quality.score(ticker, fundamentals, universe_fundamentals)
                dimension_scores["quality"] = dim
            except Exception as exc:
                data_quality_flags.append(f"quality_error:{exc!r}")
        else:
            data_quality_flags.append("missing_fundamentals_quality")

        # ------------------------------------------------------------------ #
        # 4. Momentum
        # ------------------------------------------------------------------ #
        if features is not None and len(universe_features) > 0:
            try:
                dim = self._momentum.score(ticker, features, universe_features)
                dimension_scores["momentum"] = dim
            except Exception as exc:
                data_quality_flags.append(f"momentum_error:{exc!r}")
        else:
            data_quality_flags.append("missing_features_momentum")

        # ------------------------------------------------------------------ #
        # 5. Profitability
        # ------------------------------------------------------------------ #
        if fundamentals is not None:
            try:
                dim = self._profitability.score(ticker, fundamentals, universe_fundamentals)
                dimension_scores["profitability"] = dim
            except Exception as exc:
                data_quality_flags.append(f"profitability_error:{exc!r}")
        else:
            data_quality_flags.append("missing_fundamentals_profitability")

        # ------------------------------------------------------------------ #
        # 6. Sentiment
        # ------------------------------------------------------------------ #
        try:
            dim = self._sentiment.score(ticker, news, analyst_estimates, insider_activity)
            dimension_scores["sentiment"] = dim
        except Exception as exc:
            data_quality_flags.append(f"sentiment_error:{exc!r}")

        # ------------------------------------------------------------------ #
        # 7. Macro Fit
        # ------------------------------------------------------------------ #
        if fundamentals is not None and macro is not None:
            try:
                dim = self._macro_fit.score(ticker, fundamentals, macro, regime)
                dimension_scores["macro_fit"] = dim
            except Exception as exc:
                data_quality_flags.append(f"macro_fit_error:{exc!r}")
        else:
            data_quality_flags.append("missing_macro_or_fundamentals_macro_fit")

        # ------------------------------------------------------------------ #
        # 8. Technical
        # ------------------------------------------------------------------ #
        if features is not None and len(universe_features) > 0:
            try:
                dim = self._technical.score(ticker, features, universe_features)
                dimension_scores["technical"] = dim
            except Exception as exc:
                data_quality_flags.append(f"technical_error:{exc!r}")
        else:
            data_quality_flags.append("missing_features_technical")

        # ------------------------------------------------------------------ #
        # 9. Capital Efficiency
        # ------------------------------------------------------------------ #
        if fundamentals is not None:
            try:
                dim = self._capital_efficiency.score(
                    ticker, fundamentals, universe_fundamentals
                )
                dimension_scores["capital_efficiency"] = dim
            except Exception as exc:
                data_quality_flags.append(f"capital_efficiency_error:{exc!r}")
        else:
            data_quality_flags.append("missing_fundamentals_capital_efficiency")

        # ------------------------------------------------------------------ #
        # Composite calculation
        # ------------------------------------------------------------------ #
        composite, confidence = self._compute_composite(dimension_scores, regime)

        return CompositeScore(
            ticker=ticker,
            as_of=now,
            composite=round(composite, 2),
            percentile_rank=50.0,   # updated after universe scoring
            confidence=round(confidence, 4),
            dimension_scores=dimension_scores,
            regime=regime,
            data_quality_flags=data_quality_flags,
        )

    def score_universe(
        self,
        universe: list[str],
        fundamentals_map: dict[str, FundamentalsData | None],
        features_map: dict[str, pd.Series | None],
        news_map: dict[str, list[NewsItem]],
        analyst_estimates_map: dict[str, AnalystEstimates | None],
        insider_map: dict[str, list[InsiderTransaction]],
        macro: MacroData | None,
        regime: MarketRegime,
    ) -> dict[str, CompositeScore]:
        """
        Score every ticker in `universe` and compute cross-sectional
        percentile ranks.

        Parameters
        ----------
        universe : list[str]
            Tickers to score.
        fundamentals_map : dict[str, FundamentalsData | None]
        features_map : dict[str, pd.Series | None]
        news_map : dict[str, list[NewsItem]]
        analyst_estimates_map : dict[str, AnalystEstimates | None]
        insider_map : dict[str, list[InsiderTransaction]]
        macro : MacroData | None
        regime : MarketRegime

        Returns
        -------
        dict[str, CompositeScore]
            Mapping ticker → CompositeScore with `percentile_rank` populated.
        """
        # Build non-None universe slices for cross-sectional ranking
        universe_fundamentals: dict[str, FundamentalsData] = {
            sym: fd for sym, fd in fundamentals_map.items() if fd is not None
        }
        universe_features: dict[str, pd.Series] = {
            sym: feat for sym, feat in features_map.items() if feat is not None
        }

        # Score every ticker
        raw_scores: dict[str, CompositeScore] = {}
        for sym in universe:
            raw_scores[sym] = self.score_ticker(
                ticker=sym,
                fundamentals=fundamentals_map.get(sym),
                features=features_map.get(sym),
                news=news_map.get(sym, []),
                analyst_estimates=analyst_estimates_map.get(sym),
                insider_activity=insider_map.get(sym, []),
                macro=macro,
                regime=regime,
                universe_fundamentals=universe_fundamentals,
                universe_features=universe_features,
            )

        # Compute cross-sectional percentile ranks
        composite_values = [s.composite for s in raw_scores.values()]

        final_scores: dict[str, CompositeScore] = {}
        for sym, cs in raw_scores.items():
            pct_rank = percentile_rank(cs.composite, composite_values) * 100.0

            # Replace percentile_rank in immutable dataclass by reconstructing
            final_scores[sym] = CompositeScore(
                ticker=cs.ticker,
                as_of=cs.as_of,
                composite=cs.composite,
                percentile_rank=round(pct_rank, 2),
                confidence=cs.confidence,
                dimension_scores=cs.dimension_scores,
                score_delta_7d=cs.score_delta_7d,
                score_delta_30d=cs.score_delta_30d,
                regime=cs.regime,
                data_quality_flags=cs.data_quality_flags,
            )

        return final_scores

    # ---------------------------------------------------------------------- #
    # Private helpers
    # ---------------------------------------------------------------------- #

    def _compute_composite(
        self,
        dimension_scores: dict[str, DimensionScore],
        regime: MarketRegime,
    ) -> tuple[float, float]:
        """
        Compute weighted composite score and confidence.

        Returns
        -------
        (composite_score, confidence) both in [0, 1] or [0, 100] as applicable.
        """
        if self._regime_aware:
            weights = _apply_regime_weights(self._base_weights, regime)
        else:
            weights = {
                "valuation":          self._base_weights.valuation,
                "growth":             self._base_weights.growth,
                "quality":            self._base_weights.quality,
                "momentum":           self._base_weights.momentum,
                "profitability":      self._base_weights.profitability,
                "sentiment":          self._base_weights.sentiment,
                "macro_fit":          self._base_weights.macro_fit,
                "technical":          self._base_weights.technical,
                "capital_efficiency": self._base_weights.capital_efficiency,
            }

        # Build score dict from dimension_scores
        score_dict = {name: ds.score for name, ds in dimension_scores.items()}

        composite, _, _ = weighted_avg(score_dict, weights)

        # Confidence: weighted average of dimension confidences
        conf_dict = {name: ds.confidence for name, ds in dimension_scores.items()}
        confidence, _, _ = weighted_avg(conf_dict, weights)

        return composite, confidence
