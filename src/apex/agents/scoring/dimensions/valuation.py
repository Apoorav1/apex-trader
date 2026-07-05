"""
Valuation Dimension Scorer.

Scores a stock's cheapness relative to its sector peers on five multiples:
  • Forward P/E          (weight 0.30)
  • EV/EBITDA            (weight 0.25)
  • Price-to-FCF         (weight 0.25)  derived as 1 / fcf_yield
  • Price-to-Book        (weight 0.10)
  • Dividend Yield       (weight 0.10)  — higher yield = cheaper, NOT inverted

Score = 100 × (1 – percentile_rank) for each multiple so that
lower multiples produce higher scores (better value).
Dividend yield is an exception: higher yield → higher score (not inverted).

Missing fields reduce the weights proportionally; confidence reflects
the fraction of total weight actually available.
"""
from __future__ import annotations

import math

from apex.core.types import DimensionScore, FundamentalsData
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
    "forward_pe":  0.30,
    "ev_ebitda":   0.25,
    "price_to_fcf": 0.25,
    "pb_ratio":    0.10,
    "div_yield":   0.10,
}


class ValuationScorer:
    """
    Scores a ticker's valuation relative to its sector peers.

    Lower multiples ⟹ higher score (cheaper is better).
    Dividend yield is the exception: higher yield ⟹ higher score.
    """

    name: str = "valuation"

    def score(
        self,
        ticker: str,
        fundamentals: FundamentalsData,
        universe_fundamentals: dict[str, FundamentalsData],
    ) -> DimensionScore:
        """
        Parameters
        ----------
        ticker : str
        fundamentals : FundamentalsData
            Point-in-time fundamentals for `ticker`.
        universe_fundamentals : dict[str, FundamentalsData]
            Fundamentals for all tickers in the scoring universe.
            Used to build the peer group for percentile ranking.

        Returns
        -------
        DimensionScore with score ∈ [0, 100], confidence ∈ [0, 1].
        """
        sector = fundamentals.sector

        # Build sector-filtered peer lists (include the ticker itself so we
        # always have at least one element, avoiding divide-by-zero)
        peers = {
            sym: fd
            for sym, fd in universe_fundamentals.items()
            if fd.sector == sector or sector is None
        }
        if ticker not in peers:
            peers[ticker] = fundamentals

        # Extract raw metric values for the ticker
        ticker_values = self._extract_metrics(fundamentals)

        # Build universe arrays per metric
        universe_arrays: dict[str, list[float]] = {
            metric: [] for metric in _WEIGHTS
        }
        for fd in peers.values():
            peer_vals = self._extract_metrics(fd)
            for metric, val in peer_vals.items():
                if not math.isnan(val):
                    universe_arrays[metric].append(val)

        # Score each metric
        component_scores: dict[str, float] = {}
        components_detail: dict[str, float] = {}
        flags: list[str] = []

        for metric, raw_val in ticker_values.items():
            if math.isnan(raw_val):
                flags.append(f"missing_{metric}")
                continue

            univ = universe_arrays[metric]
            if len(univ) < 2:
                # Only one peer (the ticker itself) → neutral score
                component_scores[metric] = 50.0
                components_detail[metric] = 50.0
                continue

            if metric == "div_yield":
                # Higher yield is better → do NOT invert
                sc = pct_rank_score(raw_val, univ, higher_is_better=True)
            else:
                # Lower multiple is better → invert
                sc = pct_rank_score(raw_val, univ, higher_is_better=False)

            component_scores[metric] = sc
            components_detail[metric] = sc

        composite, confidence, missing = weighted_avg(component_scores, _WEIGHTS)

        for m in missing:
            if f"missing_{m}" not in flags:
                flags.append(f"missing_{m}")

        return DimensionScore(
            name=self.name,
            score=round(composite, 2),
            confidence=round(confidence, 4),
            components=components_detail,
            flags=flags,
        )

    # ---------------------------------------------------------------------- #
    # Metric extraction
    # ---------------------------------------------------------------------- #

    def _extract_metrics(self, fd: FundamentalsData) -> dict[str, float]:
        """
        Extract and derive the five valuation multiples from a FundamentalsData.

        price_to_fcf is derived as 1 / fcf_yield (since fcf_yield = FCF/market_cap).
        Both large multiples (≥ 200) and negative multiples are replaced with NaN
        because they are uninformative for ranking purposes.
        """
        forward_pe = safe_float(fd.pe_ratio)
        ev_ebitda = safe_float(fd.ev_ebitda)
        pb_ratio = safe_float(fd.pb_ratio)
        div_yield = safe_float(fd.dividend_yield)

        # Derive price-to-FCF from FCF yield
        fcf_yield = safe_float(fd.fcf_yield)
        if not math.isnan(fcf_yield) and fcf_yield > 0:
            price_to_fcf = 1.0 / fcf_yield
        else:
            price_to_fcf = math.nan

        # Sanitize: negative or extreme multiples are uninformative
        def sanitize_multiple(v: float) -> float:
            if math.isnan(v) or v <= 0 or v > 500:
                return math.nan
            return v

        return {
            "forward_pe":   sanitize_multiple(forward_pe),
            "ev_ebitda":    sanitize_multiple(ev_ebitda),
            "price_to_fcf": sanitize_multiple(price_to_fcf),
            "pb_ratio":     sanitize_multiple(pb_ratio),
            "div_yield":    div_yield if not math.isnan(div_yield) and div_yield >= 0 else math.nan,
        }
