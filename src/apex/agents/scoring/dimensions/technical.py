"""
Technical Dimension Scorer.

Scores technical posture using four price/volume indicators from the
FeaturePipeline output:

  • price_vs_sma50    (weight 0.30) — distance above/below 50-day SMA; ranked vs universe
  • price_vs_sma200   (weight 0.30) — distance above/below 200-day SMA; ranked vs universe
  • rsi_14            (weight 0.20) — RSI neutrality: 40–60 = 50 score; extremes penalized
  • volume_ratio      (weight 0.20) — confirming volume; ranked vs universe

The RSI component uses an inverted-V scoring curve instead of a raw
percentile rank: RSI near 50 is "ideal" (mean-reverting neutral), very
overbought or oversold RSI is penalized.
"""
from __future__ import annotations

import math

import pandas as pd

from apex.core.types import DimensionScore
from apex.agents.scoring.dimensions._utils import (
    clamp,
    pct_rank_score,
    weighted_avg,
)


# ---------------------------------------------------------------------------
# Component weights
# ---------------------------------------------------------------------------

_WEIGHTS: dict[str, float] = {
    "price_vs_sma50":  0.30,
    "price_vs_sma200": 0.30,
    "rsi_14":          0.20,
    "volume_ratio":    0.20,
}


def _rsi_neutrality_score(rsi: float) -> float:
    """
    Map RSI to a 0–100 score where:
      RSI = 50 → 100 (perfectly neutral, no overbought/oversold extreme)
      RSI = 40 or 60 → ~50
      RSI ≤ 20 or ≥ 80 → 0 (extreme; likely to mean-revert adversely)

    Uses a symmetric triangle (tent) function centred on RSI = 50.
    """
    # Distance from the ideal neutral point (50)
    dist = abs(rsi - 50.0)
    # Normalize: at dist=0 score=100, at dist=50 (extreme) score=0
    score = clamp(100.0 - 2.0 * dist)
    return score


class TechnicalScorer:
    """
    Scores the technical setup of a ticker based on trend strength relative
    to its moving averages plus volume confirmation and RSI position.
    """

    name: str = "technical"

    def score(
        self,
        ticker: str,
        features: pd.Series,
        universe_features: dict[str, pd.Series],
    ) -> DimensionScore:
        """
        Parameters
        ----------
        ticker : str
        features : pd.Series
            Latest feature row for `ticker`.
        universe_features : dict[str, pd.Series]
            Latest feature rows for all tickers.

        Returns
        -------
        DimensionScore
        """
        # Build universe arrays
        univ_sma50: list[float] = []
        univ_sma200: list[float] = []
        univ_volr: list[float] = []

        for feat in universe_features.values():
            self._collect(univ_sma50, feat, "price_vs_sma50")
            self._collect(univ_sma200, feat, "price_vs_sma200")
            self._collect(univ_volr, feat, "volume_ratio")

        flags: list[str] = []
        components: dict[str, float] = {}

        # ------------------------------------------------------------------ #
        # 1. Price vs SMA50 (ranked vs universe)
        # ------------------------------------------------------------------ #
        sma50 = self._get(features, "price_vs_sma50")
        if not math.isnan(sma50):
            components["price_vs_sma50"] = pct_rank_score(
                sma50, univ_sma50, higher_is_better=True
            )
        else:
            flags.append("missing_price_vs_sma50")

        # ------------------------------------------------------------------ #
        # 2. Price vs SMA200 (ranked vs universe)
        # ------------------------------------------------------------------ #
        sma200 = self._get(features, "price_vs_sma200")
        if not math.isnan(sma200):
            components["price_vs_sma200"] = pct_rank_score(
                sma200, univ_sma200, higher_is_better=True
            )
        else:
            flags.append("missing_price_vs_sma200")

        # ------------------------------------------------------------------ #
        # 3. RSI — inverted-V neutrality score (not a universe rank)
        # ------------------------------------------------------------------ #
        rsi = self._get(features, "rsi_14")
        if not math.isnan(rsi):
            components["rsi_14"] = _rsi_neutrality_score(rsi)
        else:
            flags.append("missing_rsi_14")

        # ------------------------------------------------------------------ #
        # 4. Volume ratio (ranked vs universe)
        # ------------------------------------------------------------------ #
        volr = self._get(features, "volume_ratio")
        if not math.isnan(volr):
            # Cap at 5× to avoid outlier distortion
            volr_capped = min(volr, 5.0)
            univ_volr_capped = [min(v, 5.0) for v in univ_volr]
            components["volume_ratio"] = pct_rank_score(
                volr_capped, univ_volr_capped, higher_is_better=True
            )
        else:
            flags.append("missing_volume_ratio")

        # ------------------------------------------------------------------ #
        # Composite
        # ------------------------------------------------------------------ #
        composite, confidence, missing = weighted_avg(components, _WEIGHTS)
        for m in missing:
            flag = f"missing_{m}"
            if flag not in flags:
                flags.append(flag)

        return DimensionScore(
            name=self.name,
            score=round(composite, 2),
            confidence=round(confidence, 4),
            components=components,
            flags=flags,
        )

    # ---------------------------------------------------------------------- #
    # Helpers
    # ---------------------------------------------------------------------- #

    @staticmethod
    def _get(features: pd.Series, col: str) -> float:
        if col not in features.index:
            return math.nan
        val = features[col]
        if val is None:
            return math.nan
        try:
            f = float(val)
            return f if math.isfinite(f) else math.nan
        except (TypeError, ValueError):
            return math.nan

    @staticmethod
    def _collect(lst: list[float], features: pd.Series, col: str) -> None:
        if col not in features.index:
            return
        try:
            f = float(features[col])
            if math.isfinite(f):
                lst.append(f)
        except (TypeError, ValueError):
            pass
