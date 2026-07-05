"""
Sentiment Dimension Scorer.

Combines three sentiment signals into a 0–100 score:

  • News sentiment       (weight 0.40) — mean of NewsItem.sentiment_score ∈ [-1, +1]
                                         mapped to 0–100 linearly
  • Analyst consensus    (weight 0.35) — buy→100, hold→50, sell→0
  • Insider buying       (weight 0.25) — net purchase ratio → 70–90 (buys) / 20–40 (sells)

Missing signals reduce weights proportionally.  A ticker with no news and
no analyst coverage receives a confidence of 0 and a neutral score of 50.
"""
from __future__ import annotations

import math
from typing import Sequence

from apex.core.types import (
    AnalystEstimates,
    DimensionScore,
    InsiderTransaction,
    NewsItem,
)
from apex.agents.scoring.dimensions._utils import (
    clamp,
    is_valid,
    safe_float,
    weighted_avg,
)


# ---------------------------------------------------------------------------
# Component weights
# ---------------------------------------------------------------------------

_WEIGHTS: dict[str, float] = {
    "news_sentiment":    0.40,
    "analyst_consensus": 0.35,
    "insider_buying":    0.25,
}

# Analyst consensus map
_CONSENSUS_MAP: dict[str, float] = {
    "strong_buy": 90.0,
    "buy":        70.0,
    "hold":       50.0,
    "sell":       30.0,
    "strong_sell": 10.0,
}


class SentimentScorer:
    """
    Aggregates news, analyst, and insider signals into a single
    sentiment dimension score.

    All scoring is absolute (not relative to universe) because sentiment
    is inherently ticker-specific rather than a cross-sectional rank.
    """

    name: str = "sentiment"

    def score(
        self,
        ticker: str,
        news: list[NewsItem],
        analyst_estimates: AnalystEstimates | None,
        insider_activity: list[InsiderTransaction],
    ) -> DimensionScore:
        """
        Parameters
        ----------
        ticker : str
        news : list[NewsItem]
            Recent news items for this ticker.  May be empty.
        analyst_estimates : AnalystEstimates | None
            Current analyst consensus.
        insider_activity : list[InsiderTransaction]
            Recent insider transactions for this ticker.  May be empty.

        Returns
        -------
        DimensionScore
        """
        flags: list[str] = []
        components: dict[str, float] = {}

        # ------------------------------------------------------------------ #
        # 1. News Sentiment
        #    Average sentiment_score ∈ [-1, +1] → linearly mapped to [0, 100]
        #    Only use items with relevance_score ≥ 0.3 to filter noise.
        # ------------------------------------------------------------------ #
        relevant_news = [
            item for item in news
            if is_valid(item.relevance_score) and item.relevance_score >= 0.3
            and is_valid(item.sentiment_score)
        ]

        if relevant_news:
            avg_sentiment = sum(item.sentiment_score for item in relevant_news) / len(relevant_news)
            # Map [-1, +1] → [0, 100]
            news_score = clamp((avg_sentiment + 1.0) / 2.0 * 100.0)
            components["news_sentiment"] = news_score
        else:
            flags.append("missing_news_sentiment")

        # ------------------------------------------------------------------ #
        # 2. Analyst Consensus
        #    Map consensus recommendation string to a score.
        # ------------------------------------------------------------------ #
        if analyst_estimates is not None:
            consensus = analyst_estimates.consensus_recommendation
            consensus_score = _CONSENSUS_MAP.get(consensus, 50.0)
            components["analyst_consensus"] = consensus_score
        else:
            flags.append("missing_analyst_consensus")

        # ------------------------------------------------------------------ #
        # 3. Insider Buying
        #    Score based on the ratio of purchase vs total transactions.
        #    Transactions of type "grant" are excluded (not informative).
        # ------------------------------------------------------------------ #
        tradeable = [
            t for t in insider_activity
            if t.transaction_type in ("purchase", "sale")
        ]

        if tradeable:
            purchases = sum(1 for t in tradeable if t.transaction_type == "purchase")
            sales = sum(1 for t in tradeable if t.transaction_type == "sale")
            total = purchases + sales

            if total > 0:
                buy_frac = purchases / total
                # Map buy_frac to score:
                #   buy_frac ≥ 0.7 → score 80–90 (strong insider buy signal)
                #   buy_frac ≈ 0.5 → score 50 (mixed)
                #   buy_frac ≤ 0.3 → score 20–30 (heavy selling)
                if buy_frac >= 0.7:
                    insider_score = clamp(70.0 + buy_frac * 20.0)   # 70–90
                elif buy_frac >= 0.5:
                    insider_score = clamp(50.0 + (buy_frac - 0.5) * 100.0)  # 50–70
                elif buy_frac >= 0.3:
                    insider_score = clamp(30.0 + (buy_frac - 0.3) * 100.0)  # 30–50
                else:
                    insider_score = clamp(20.0 + buy_frac * 33.0)   # 20–30

                components["insider_buying"] = round(insider_score, 2)
            else:
                flags.append("missing_insider_buying")
        else:
            flags.append("missing_insider_buying")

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
