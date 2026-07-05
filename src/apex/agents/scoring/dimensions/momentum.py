"""
Momentum Dimension Scorer.

Scores a stock's price momentum using six components derived from the
FeaturePipeline output:

  • momentum_12_1          (weight 0.35) — 12-month ex-1-month return; higher = better
  • ret_1d (negated)       (weight 0.10) — short-term mean-reversion signal
                                           low recent return → contrarian buy signal
  • rsi_14 normalized      (weight 0.15) — RSI mapped linearly 0→0 score, 100→100 score
  • price_vs_sma200        (weight 0.20) — above SMA200 = bullish trend context
  • volume_ratio           (weight 0.10) — confirming volume with trend
  • mom_zscore             (weight 0.20) — z-score of 12-1 momentum vs rolling window

Note: weights sum to 1.10 which is intentional per spec (momentum_12_1 and
mom_zscore are both included for different reasons). The weighted_avg utility
renormalizes internally.

All components are percentile-ranked against universe_features peers.
"""
from __future__ import annotations

import math

import pandas as pd

from apex.core.types import DimensionScore
from apex.agents.scoring.dimensions._utils import (
    is_valid,
    pct_rank_score,
    safe_float,
    weighted_avg,
)


# ---------------------------------------------------------------------------
# Component weights
# ---------------------------------------------------------------------------

_WEIGHTS: dict[str, float] = {
    "momentum_12_1":  0.35,
    "ret_1d_rev":    -0.10,   # negative weight: contrarian reversal
    "rsi_14":         0.15,
    "price_vs_sma200": 0.20,
    "volume_ratio":   0.10,
    "mom_zscore":     0.20,
}

# For weighted_avg we need positive weights; handle the reversal sign separately
_POSITIVE_WEIGHTS: dict[str, float] = {
    "momentum_12_1":   0.35,
    "rsi_14":          0.15,
    "price_vs_sma200": 0.20,
    "volume_ratio":    0.10,
    "mom_zscore":      0.20,
    "ret_1d_rev":      0.10,   # treated as 0.10 weight; score is inverted below
}


class MomentumScorer:
    """
    Scores price momentum by combining trend strength, reversal adjustment,
    RSI level, trend context, and volume confirmation.
    """

    name: str = "momentum"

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
            Latest feature row for `ticker` (output of FeaturePipeline.compute().iloc[-1]).
        universe_features : dict[str, pd.Series]
            Latest feature rows for all tickers in the universe.

        Returns
        -------
        DimensionScore
        """
        # Build universe arrays for each feature
        univ_mom: list[float] = []
        univ_ret1d: list[float] = []
        univ_rsi: list[float] = []
        univ_sma200: list[float] = []
        univ_volr: list[float] = []
        univ_momz: list[float] = []

        for sym, feat in universe_features.items():
            self._collect(univ_mom, feat, "momentum_12_1")
            self._collect(univ_ret1d, feat, "ret_1d")
            self._collect(univ_rsi, feat, "rsi_14")
            self._collect(univ_sma200, feat, "price_vs_sma200")
            self._collect(univ_volr, feat, "volume_ratio")
            self._collect(univ_momz, feat, "mom_zscore")

        flags: list[str] = []
        components: dict[str, float] = {}

        # ------------------------------------------------------------------ #
        # 1. 12-1 momentum
        # ------------------------------------------------------------------ #
        mom = self._get(features, "momentum_12_1")
        if not math.isnan(mom):
            components["momentum_12_1"] = pct_rank_score(mom, univ_mom, higher_is_better=True)
        else:
            flags.append("missing_momentum_12_1")

        # ------------------------------------------------------------------ #
        # 2. Short-term reversal (ret_1d negated)
        #    Low recent return → score 100 (expect reversal upward)
        #    High recent return → score 0 (expect mean-reversion downward)
        # ------------------------------------------------------------------ #
        ret1d = self._get(features, "ret_1d")
        if not math.isnan(ret1d):
            # Invert: lower ret_1d → higher reversal score
            rev_score = pct_rank_score(ret1d, univ_ret1d, higher_is_better=False)
            components["ret_1d_rev"] = rev_score
        else:
            flags.append("missing_ret_1d_rev")

        # ------------------------------------------------------------------ #
        # 3. RSI normalized 0→0 score, 100→100 score (linear pass-through)
        #    RSI already in [0,100]; rank vs universe RSI values
        # ------------------------------------------------------------------ #
        rsi = self._get(features, "rsi_14")
        if not math.isnan(rsi):
            # Rank RSI: higher RSI → stronger upward momentum → higher score
            components["rsi_14"] = pct_rank_score(rsi, univ_rsi, higher_is_better=True)
        else:
            flags.append("missing_rsi_14")

        # ------------------------------------------------------------------ #
        # 4. Price vs SMA200 (above = bullish trend context)
        # ------------------------------------------------------------------ #
        sma200 = self._get(features, "price_vs_sma200")
        if not math.isnan(sma200):
            components["price_vs_sma200"] = pct_rank_score(
                sma200, univ_sma200, higher_is_better=True
            )
        else:
            flags.append("missing_price_vs_sma200")

        # ------------------------------------------------------------------ #
        # 5. Volume ratio (high volume with momentum = stronger conviction)
        # ------------------------------------------------------------------ #
        volr = self._get(features, "volume_ratio")
        if not math.isnan(volr):
            components["volume_ratio"] = pct_rank_score(volr, univ_volr, higher_is_better=True)
        else:
            flags.append("missing_volume_ratio")

        # ------------------------------------------------------------------ #
        # 6. Mom z-score
        # ------------------------------------------------------------------ #
        momz = self._get(features, "mom_zscore")
        if not math.isnan(momz):
            components["mom_zscore"] = pct_rank_score(momz, univ_momz, higher_is_better=True)
        else:
            flags.append("missing_mom_zscore")

        # ------------------------------------------------------------------ #
        # Composite — use positive weights (ret_1d_rev already inverted above)
        # ------------------------------------------------------------------ #
        composite, confidence, missing = weighted_avg(components, _POSITIVE_WEIGHTS)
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
        """Safely extract a float from a pd.Series; return NaN if missing."""
        if col not in features.index:
            return math.nan
        val = features[col]
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return math.nan
        try:
            return float(val)
        except (TypeError, ValueError):
            return math.nan

    @staticmethod
    def _collect(lst: list[float], features: pd.Series, col: str) -> None:
        """Append feature value to list if valid."""
        if col not in features.index:
            return
        val = features[col]
        if val is None:
            return
        try:
            f = float(val)
            if math.isfinite(f):
                lst.append(f)
        except (TypeError, ValueError):
            pass
