"""
Capital Efficiency Dimension Scorer.

Scores how efficiently a company deploys its capital using three components,
each equally weighted:

  • Asset turnover         (weight 1/3) — how much revenue per $ of assets.
                                          Proxy: operating_cash_flow / market_cap
                                          (revenue not directly available in FundamentalsData)
  • ROIC (capital rate)    (weight 1/3) — return on invested capital interpreted as
                                          the "return rate" on deployed capital.
  • OCF-to-market-cap      (weight 1/3) — operating cash flow yield: how much operating
                                          cash flow the business generates per $ of
                                          market value (proxy for capex efficiency).

All three components are percentile-ranked against the full universe.
Missing fields reduce weights proportionally.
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
# Component weights (equal thirds)
# ---------------------------------------------------------------------------

_W = 1.0 / 3.0
_WEIGHTS: dict[str, float] = {
    "asset_turnover":    _W,
    "roic_rate":         _W,
    "ocf_to_market_cap": _W,
}


def _ocf_to_mktcap(fd: FundamentalsData) -> float:
    """
    Compute operating cash flow as a fraction of market cap.

    Returns NaN if either field is missing / non-positive market cap.
    """
    ocf = safe_float(fd.operating_cash_flow)
    mktcap = safe_float(fd.market_cap)
    if math.isnan(ocf) or math.isnan(mktcap) or mktcap <= 0:
        return math.nan
    return ocf / mktcap


class CapitalEfficiencyScorer:
    """
    Scores capital efficiency relative to the full scoring universe.

    All three components are ranked 0–100 vs universe; higher = more efficient.
    """

    name: str = "capital_efficiency"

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
        universe_fundamentals : dict[str, FundamentalsData]

        Returns
        -------
        DimensionScore
        """
        # Build universe arrays
        univ_at: list[float] = []   # asset turnover proxy
        univ_roic: list[float] = []
        univ_ocf: list[float] = []

        for fd in universe_fundamentals.values():
            # Asset turnover proxy: operating_cash_flow / market_cap
            at_val = _ocf_to_mktcap(fd)
            if not math.isnan(at_val):
                univ_at.append(at_val)

            if is_valid(fd.roic):
                univ_roic.append(float(fd.roic))  # type: ignore[arg-type]

            ocf_val = _ocf_to_mktcap(fd)
            if not math.isnan(ocf_val):
                univ_ocf.append(ocf_val)

        flags: list[str] = []
        components: dict[str, float] = {}

        # ------------------------------------------------------------------ #
        # 1. Asset turnover proxy (OCF / market cap — same calculation,
        #    but framed as "how efficiently assets generate cash flow")
        # ------------------------------------------------------------------ #
        at_ticker = _ocf_to_mktcap(fundamentals)
        if not math.isnan(at_ticker):
            components["asset_turnover"] = pct_rank_score(
                at_ticker, univ_at, higher_is_better=True
            )
        else:
            flags.append("missing_asset_turnover")

        # ------------------------------------------------------------------ #
        # 2. ROIC rate (capital deployment efficiency)
        # ------------------------------------------------------------------ #
        roic = safe_float(fundamentals.roic)
        if not math.isnan(roic):
            components["roic_rate"] = pct_rank_score(roic, univ_roic, higher_is_better=True)
        else:
            flags.append("missing_roic_rate")

        # ------------------------------------------------------------------ #
        # 3. Operating cash flow yield (OCF / market cap)
        # ------------------------------------------------------------------ #
        ocf_yield = _ocf_to_mktcap(fundamentals)
        if not math.isnan(ocf_yield):
            components["ocf_to_market_cap"] = pct_rank_score(
                ocf_yield, univ_ocf, higher_is_better=True
            )
        else:
            flags.append("missing_ocf_to_market_cap")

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
