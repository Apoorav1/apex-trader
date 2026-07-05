"""
Growth Dimension Scorer.

Scores a stock's growth profile using five components:

  • Revenue growth YoY        (weight 0.30) — ranked vs full universe
  • EPS growth YoY            (weight 0.25) — ranked vs full universe
  • EPS estimate revision 30d (weight 0.20) — analyst_estimates.eps_next_yr vs median
  • Revenue estimate revision (weight 0.15) — analyst_estimates.revenue_next_yr vs median
  • Guidance / buy ratio      (weight 0.10) — analyst buy_count / total as proxy

All components are ranked 0–100 vs universe peers; higher = better growth.
Missing components reduce the weight proportionally; confidence reflects
the fraction of total weight actually available.
"""
from __future__ import annotations

import math
import statistics

from apex.core.types import AnalystEstimates, DimensionScore, FundamentalsData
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
    "revenue_growth_yoy":   0.30,
    "eps_growth_yoy":       0.25,
    "eps_revision":         0.20,
    "rev_revision":         0.15,
    "guidance_beat":        0.10,
}


class GrowthScorer:
    """
    Scores a ticker's growth outlook relative to the full universe.

    Estimate revision scores compare the ticker's absolute estimate level
    against the universe distribution (since point-in-time prior values
    are unavailable, this is the best proxy from a single-snapshot).

    Higher score always means better (faster growth or more positive revisions).
    """

    name: str = "growth"

    def score(
        self,
        ticker: str,
        fundamentals: FundamentalsData,
        analyst_estimates: AnalystEstimates | None,
        universe_fundamentals: dict[str, FundamentalsData],
    ) -> DimensionScore:
        """
        Parameters
        ----------
        ticker : str
        fundamentals : FundamentalsData
        analyst_estimates : AnalystEstimates | None
            Latest sell-side consensus for `ticker`.
        universe_fundamentals : dict[str, FundamentalsData]
            All peers in the scoring universe (used for percentile ranking).

        Returns
        -------
        DimensionScore
        """
        # Build universe distributions
        univ_rev_growth: list[float] = []
        univ_eps_growth: list[float] = []

        for fd in universe_fundamentals.values():
            if is_valid(fd.revenue_growth_yoy):
                univ_rev_growth.append(fd.revenue_growth_yoy)  # type: ignore[arg-type]
            if is_valid(fd.eps_growth_yoy):
                univ_eps_growth.append(fd.eps_growth_yoy)  # type: ignore[arg-type]

        flags: list[str] = []
        components: dict[str, float] = {}

        # ------------------------------------------------------------------ #
        # 1. Revenue growth YoY
        # ------------------------------------------------------------------ #
        rev_growth = safe_float(fundamentals.revenue_growth_yoy)
        if not math.isnan(rev_growth):
            components["revenue_growth_yoy"] = pct_rank_score(
                rev_growth, univ_rev_growth, higher_is_better=True
            )
        else:
            flags.append("missing_revenue_growth_yoy")

        # ------------------------------------------------------------------ #
        # 2. EPS growth YoY
        # ------------------------------------------------------------------ #
        eps_growth = safe_float(fundamentals.eps_growth_yoy)
        if not math.isnan(eps_growth):
            components["eps_growth_yoy"] = pct_rank_score(
                eps_growth, univ_eps_growth, higher_is_better=True
            )
        else:
            flags.append("missing_eps_growth_yoy")

        # ------------------------------------------------------------------ #
        # 3. EPS estimate revision (proxy: eps_next_yr vs universe distribution)
        # ------------------------------------------------------------------ #
        if analyst_estimates is not None and is_valid(analyst_estimates.eps_next_yr):
            eps_est = analyst_estimates.eps_next_yr  # type: ignore[assignment]
            # Collect universe eps estimates
            univ_eps_est: list[float] = []
            # We only have access to this ticker's estimates here; caller may
            # aggregate across universe externally. Use universe_fundamentals
            # eps_growth as a proxy distribution if no cross-ticker estimates.
            # Best available: rank against eps_growth_yoy universe as magnitude proxy.
            univ_eps_est = [v for v in univ_eps_growth if not math.isnan(v)]
            if univ_eps_est:
                # Use eps_next_yr sign/magnitude vs eps_growth distribution
                components["eps_revision"] = pct_rank_score(
                    eps_est, univ_eps_est, higher_is_better=True
                )
            else:
                components["eps_revision"] = 50.0
        else:
            flags.append("missing_eps_revision")

        # ------------------------------------------------------------------ #
        # 4. Revenue estimate revision (proxy: revenue_next_yr vs universe)
        # ------------------------------------------------------------------ #
        if analyst_estimates is not None and is_valid(analyst_estimates.revenue_next_yr):
            rev_est = analyst_estimates.revenue_next_yr  # type: ignore[assignment]
            univ_rev_est = [v for v in univ_rev_growth if not math.isnan(v)]
            if univ_rev_est:
                components["rev_revision"] = pct_rank_score(
                    rev_est, univ_rev_est, higher_is_better=True
                )
            else:
                components["rev_revision"] = 50.0
        else:
            flags.append("missing_rev_revision")

        # ------------------------------------------------------------------ #
        # 5. Guidance / analyst buy ratio
        # ------------------------------------------------------------------ #
        if analyst_estimates is not None:
            total = (
                analyst_estimates.buy_count
                + analyst_estimates.hold_count
                + analyst_estimates.sell_count
            )
            if total > 0:
                buy_ratio = analyst_estimates.buy_count / total
                # buy_ratio 0→0 score, 1→100 score (linear)
                components["guidance_beat"] = buy_ratio * 100.0
            else:
                flags.append("missing_guidance_beat")
        else:
            flags.append("missing_guidance_beat")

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
