"""
Profitability Dimension Scorer.

Scores a stock's margin profile relative to its sector peers on three components:

  • Gross margin      (weight 1/3) — higher is better
  • Operating margin  (weight 1/3) — higher is better
  • Net margin        (weight 1/3) — higher is better

All components are percentile-ranked against sector peers (same sector in
the universe); missing fields reduce weights proportionally.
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
# Component weights (equal)
# ---------------------------------------------------------------------------

_W = 1.0 / 3.0
_WEIGHTS: dict[str, float] = {
    "gross_margin":     _W,
    "operating_margin": _W,
    "net_margin":       _W,
}


class ProfitabilityScorer:
    """
    Scores profitability (margin quality) relative to sector peers.

    All three margin components are equally weighted; missing fields are
    handled with proportional weight reduction.
    """

    name: str = "profitability"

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
            Full scoring universe; sector peers are extracted internally.

        Returns
        -------
        DimensionScore
        """
        sector = fundamentals.sector

        # Filter to sector peers (fall back to full universe if sector unknown)
        peers = {
            sym: fd
            for sym, fd in universe_fundamentals.items()
            if sector is None or fd.sector == sector
        }
        if ticker not in peers:
            peers[ticker] = fundamentals

        # Build peer arrays
        univ_gross: list[float] = []
        univ_oper: list[float] = []
        univ_net: list[float] = []

        for fd in peers.values():
            if is_valid(fd.gross_margin):
                univ_gross.append(float(fd.gross_margin))  # type: ignore[arg-type]
            if is_valid(fd.operating_margin):
                univ_oper.append(float(fd.operating_margin))  # type: ignore[arg-type]
            if is_valid(fd.net_margin):
                univ_net.append(float(fd.net_margin))  # type: ignore[arg-type]

        flags: list[str] = []
        components: dict[str, float] = {}

        # ------------------------------------------------------------------ #
        # 1. Gross Margin
        # ------------------------------------------------------------------ #
        gm = safe_float(fundamentals.gross_margin)
        if not math.isnan(gm):
            components["gross_margin"] = pct_rank_score(gm, univ_gross, higher_is_better=True)
        else:
            flags.append("missing_gross_margin")

        # ------------------------------------------------------------------ #
        # 2. Operating Margin
        # ------------------------------------------------------------------ #
        om = safe_float(fundamentals.operating_margin)
        if not math.isnan(om):
            components["operating_margin"] = pct_rank_score(om, univ_oper, higher_is_better=True)
        else:
            flags.append("missing_operating_margin")

        # ------------------------------------------------------------------ #
        # 3. Net Margin
        # ------------------------------------------------------------------ #
        nm = safe_float(fundamentals.net_margin)
        if not math.isnan(nm):
            components["net_margin"] = pct_rank_score(nm, univ_net, higher_is_better=True)
        else:
            flags.append("missing_net_margin")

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
