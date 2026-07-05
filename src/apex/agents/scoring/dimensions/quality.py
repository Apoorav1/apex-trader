"""
Quality Dimension Scorer.

Scores a stock's balance-sheet and earnings quality using six components:

  • ROE                   (weight 0.25) — ranked vs universe, higher is better
  • ROIC                  (weight 0.25) — ranked vs universe, higher is better
  • Gross margin          (weight 0.15) — proxy for margin stability; higher is better
  • Debt-to-Equity inv.   (weight 0.15) — lower D/E = better quality score
  • Earnings quality      (weight 0.10) — FCF yield proxy; higher is better
  • Current ratio         (weight 0.10) — liquidity; higher is better (up to ~3×)

All components are percentile-ranked against the full scoring universe.
Missing fields reduce weights proportionally; confidence reflects fraction
of total weight available.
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
    "roe":               0.25,
    "roic":              0.25,
    "gross_margin":      0.15,
    "debt_to_equity":    0.15,
    "earnings_quality":  0.10,
    "current_ratio":     0.10,
}


class QualityScorer:
    """
    Scores capital-allocation quality and balance-sheet strength relative
    to the full universe.
    """

    name: str = "quality"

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
            All tickers in the scoring universe.

        Returns
        -------
        DimensionScore
        """
        # Build universe arrays
        univ: dict[str, list[float]] = {k: [] for k in _WEIGHTS}

        for fd in universe_fundamentals.values():
            self._append_if_valid(univ["roe"], fd.roe)
            self._append_if_valid(univ["roic"], fd.roic)
            self._append_if_valid(univ["gross_margin"], fd.gross_margin)
            self._append_if_valid(univ["debt_to_equity"], fd.debt_to_equity)
            self._append_if_valid(univ["earnings_quality"], fd.fcf_yield)
            self._append_if_valid(univ["current_ratio"], fd.current_ratio)

        flags: list[str] = []
        components: dict[str, float] = {}

        # ------------------------------------------------------------------ #
        # 1. ROE
        # ------------------------------------------------------------------ #
        roe = safe_float(fundamentals.roe)
        if not math.isnan(roe):
            components["roe"] = pct_rank_score(roe, univ["roe"], higher_is_better=True)
        else:
            flags.append("missing_roe")

        # ------------------------------------------------------------------ #
        # 2. ROIC
        # ------------------------------------------------------------------ #
        roic = safe_float(fundamentals.roic)
        if not math.isnan(roic):
            components["roic"] = pct_rank_score(roic, univ["roic"], higher_is_better=True)
        else:
            flags.append("missing_roic")

        # ------------------------------------------------------------------ #
        # 3. Gross Margin stability (proxy: current gross margin level)
        # ------------------------------------------------------------------ #
        gross_margin = safe_float(fundamentals.gross_margin)
        if not math.isnan(gross_margin):
            components["gross_margin"] = pct_rank_score(
                gross_margin, univ["gross_margin"], higher_is_better=True
            )
        else:
            flags.append("missing_gross_margin")

        # ------------------------------------------------------------------ #
        # 4. Debt-to-Equity (inverted: lower D/E = better)
        # ------------------------------------------------------------------ #
        dte = safe_float(fundamentals.debt_to_equity)
        if not math.isnan(dte) and dte >= 0:
            # higher_is_better=False → lower D/E ranks higher
            components["debt_to_equity"] = pct_rank_score(
                dte, univ["debt_to_equity"], higher_is_better=False
            )
        else:
            flags.append("missing_debt_to_equity")

        # ------------------------------------------------------------------ #
        # 5. Earnings quality: FCF yield as proxy (higher FCF yield = real earnings)
        # ------------------------------------------------------------------ #
        fcf_yield = safe_float(fundamentals.fcf_yield)
        if not math.isnan(fcf_yield):
            components["earnings_quality"] = pct_rank_score(
                fcf_yield, univ["earnings_quality"], higher_is_better=True
            )
        else:
            flags.append("missing_earnings_quality")

        # ------------------------------------------------------------------ #
        # 6. Current Ratio (liquidity; penalise extreme values > 5 via cap)
        # ------------------------------------------------------------------ #
        cr = safe_float(fundamentals.current_ratio)
        if not math.isnan(cr) and cr > 0:
            # Cap at 5.0 to avoid outlier distortion
            cr_capped = min(cr, 5.0)
            univ_cr_capped = [min(v, 5.0) for v in univ["current_ratio"]]
            components["current_ratio"] = pct_rank_score(
                cr_capped, univ_cr_capped, higher_is_better=True
            )
        else:
            flags.append("missing_current_ratio")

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
    def _append_if_valid(lst: list[float], value: float | None) -> None:
        """Append to list only if value is not None and finite."""
        if is_valid(value):
            lst.append(float(value))  # type: ignore[arg-type]
