"""
APEX Stress Testing Module

Simulates portfolio losses under historical market crisis scenarios.
Each scenario captures the key parameters of a major market event:
  - Market-wide SPY return during the stress period
  - Volatility multiplier (how much volatility increased vs baseline)
  - Duration in trading days

Methodology:
  Portfolio impact = Σ w_i × β_i × SPY_return
  This is a beta-adjusted linear approximation.

Limitations:
  - Linear beta model underestimates tail risk (no fat tails / jump risk)
  - Does not model correlation breakdown (which typically increases in crises)
  - No account for liquidity premium / fire-sale dynamics
  These are known limitations; use alongside historical VaR for full picture.
"""
from __future__ import annotations

import structlog

log = structlog.get_logger(__name__)

# ── Historical stress scenarios ──────────────────────────────────────────────

STRESS_SCENARIOS: dict[str, dict] = {
    "gfc_2008": {
        "label": "Global Financial Crisis 2008–2009",
        "spy_return": -0.57,          # S&P 500 peak-to-trough
        "vol_multiplier": 4.0,        # VIX peaked at ~80 vs ~15 baseline
        "duration_days": 365,
        "description": "Lehman Brothers collapse; credit markets froze",
        "peak_vix": 80.86,
    },
    "covid_2020": {
        "label": "COVID-19 Crash 2020",
        "spy_return": -0.34,          # Feb 19 – Mar 23, 2020
        "vol_multiplier": 5.0,        # fastest 30% drawdown in history
        "duration_days": 30,
        "description": "Pandemic-driven liquidity shock; fastest bear market",
        "peak_vix": 82.69,
    },
    "rate_hike_2022": {
        "label": "Fed Rate Hike Cycle 2022",
        "spy_return": -0.25,          # Jan – Oct 2022
        "vol_multiplier": 2.0,
        "duration_days": 250,
        "description": "Inflation spike; Fed hiking cycle; growth stocks punished",
        "peak_vix": 34.53,
    },
    "dot_com_2000": {
        "label": "Dot-Com Bust 2000–2002",
        "spy_return": -0.49,          # March 2000 – Oct 2002
        "vol_multiplier": 2.5,
        "duration_days": 730,
        "description": "Tech bubble burst; prolonged multi-year bear market",
        "peak_vix": 45.08,
    },
    "black_monday_1987": {
        "label": "Black Monday October 1987",
        "spy_return": -0.22,          # single-day Oct 19 1987
        "vol_multiplier": 8.0,        # extreme intraday volatility
        "duration_days": 1,
        "description": "Portfolio insurance cascade; single worst daily loss",
        "peak_vix": None,             # VIX didn't exist then
    },
    "taper_tantrum_2013": {
        "label": "Taper Tantrum 2013",
        "spy_return": -0.06,          # mild equity impact; bonds -5%
        "vol_multiplier": 1.5,
        "duration_days": 60,
        "description": "Fed signals QE tapering; emerging markets and bonds sold off",
        "peak_vix": 21.91,
    },
    "russia_ukraine_2022": {
        "label": "Russia-Ukraine Invasion Feb 2022",
        "spy_return": -0.12,          # coincided with broader Feb 2022 selloff
        "vol_multiplier": 1.8,
        "duration_days": 30,
        "description": "Geopolitical shock; commodity spike; energy sector dislocations",
        "peak_vix": 37.79,
    },
}


class StressTester:
    """
    Portfolio stress tester using historical scenario shocks.

    Applies beta-adjusted SPY return as a first-order portfolio impact estimate.
    """

    def run_all(
        self,
        weights: dict[str, float],
        betas: dict[str, float],
    ) -> dict[str, float]:
        """
        Run all defined stress scenarios and return portfolio loss estimates.

        Args:
            weights: Portfolio weights dict (ticker → weight, sum ≤ 1.0)
            betas:   Per-ticker beta vs SPY (ticker → beta float)

        Returns:
            dict mapping scenario_name → estimated portfolio return (negative = loss)
            e.g. {"gfc_2008": -0.42, "covid_2020": -0.31, ...}
        """
        if not weights:
            log.warning("stress.empty_weights")
            return {name: 0.0 for name in STRESS_SCENARIOS}

        results: dict[str, float] = {}

        for scenario_name, params in STRESS_SCENARIOS.items():
            spy_return = params["spy_return"]
            try:
                impact = self.estimate_spy_impact(weights, betas, spy_return)
                results[scenario_name] = impact
                log.debug(
                    "stress.scenario_complete",
                    scenario=scenario_name,
                    spy_return=spy_return,
                    portfolio_impact=round(impact, 4),
                )
            except Exception as exc:
                log.error(
                    "stress.scenario_error",
                    scenario=scenario_name,
                    error=str(exc),
                )
                results[scenario_name] = spy_return  # default to market return

        return results

    def estimate_spy_impact(
        self,
        weights: dict[str, float],
        betas: dict[str, float],
        spy_return: float,
    ) -> float:
        """
        Estimate portfolio return given a SPY return.

        Formula:
            portfolio_impact = Σ w_i × β_i × spy_return

        This is a linear beta approximation. In a crisis, correlations typically
        increase toward 1.0, so actual losses often exceed this estimate.

        Args:
            weights:    Portfolio weights (may not sum to exactly 1.0 — normalized internally)
            betas:      Per-ticker beta vs SPY
            spy_return: SPY return during the scenario (negative for market decline)

        Returns:
            Estimated portfolio return (negative = loss)
        """
        if not weights:
            return 0.0

        total_weight = sum(weights.values())
        if total_weight <= 0:
            return 0.0

        # Compute weighted portfolio beta
        portfolio_beta = 0.0
        for ticker, weight in weights.items():
            normalized_w = weight / total_weight
            beta_i = betas.get(ticker, 1.0)  # assume market beta if unknown
            portfolio_beta += normalized_w * beta_i

        impact = portfolio_beta * spy_return
        return float(impact)

    def run_scenario(
        self,
        scenario_name: str,
        weights: dict[str, float],
        betas: dict[str, float],
    ) -> dict:
        """
        Run a single named scenario and return detailed results.

        Args:
            scenario_name: Key in STRESS_SCENARIOS
            weights:       Portfolio weights
            betas:         Per-ticker betas

        Returns:
            dict with scenario metadata + estimated impact
        """
        if scenario_name not in STRESS_SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{scenario_name}'. "
                f"Available: {list(STRESS_SCENARIOS.keys())}"
            )

        params = STRESS_SCENARIOS[scenario_name]
        spy_return = params["spy_return"]
        impact = self.estimate_spy_impact(weights, betas, spy_return)

        # Compute per-ticker contributions for attribution
        total_w = sum(weights.values())
        contributions: dict[str, float] = {}
        if total_w > 0:
            for ticker, weight in weights.items():
                norm_w = weight / total_w
                beta_i = betas.get(ticker, 1.0)
                contributions[ticker] = norm_w * beta_i * spy_return

        return {
            "scenario": scenario_name,
            "label": params["label"],
            "description": params["description"],
            "spy_return": spy_return,
            "duration_days": params["duration_days"],
            "vol_multiplier": params["vol_multiplier"],
            "estimated_portfolio_return": impact,
            "estimated_portfolio_loss_pct": abs(impact) if impact < 0 else 0.0,
            "ticker_contributions": contributions,
        }

    def worst_scenario(
        self,
        weights: dict[str, float],
        betas: dict[str, float],
    ) -> tuple[str, float]:
        """
        Find the scenario with the worst estimated portfolio impact.

        Returns:
            (scenario_name, estimated_return)  — return is negative for loss
        """
        results = self.run_all(weights, betas)
        if not results:
            return ("none", 0.0)

        worst_name = min(results, key=lambda k: results[k])
        return (worst_name, results[worst_name])

    def average_tail_loss(
        self,
        weights: dict[str, float],
        betas: dict[str, float],
        n_worst: int = 3,
    ) -> float:
        """
        Average loss across the N worst scenarios (stress CVaR).

        Useful as a supplementary aggregate risk measure.

        Args:
            weights:  Portfolio weights
            betas:    Per-ticker betas
            n_worst:  Number of worst scenarios to average

        Returns:
            Average scenario loss (positive number = loss)
        """
        results = self.run_all(weights, betas)
        sorted_impacts = sorted(results.values())  # ascending, worst first
        tail = sorted_impacts[:n_worst]
        if not tail:
            return 0.0
        avg = sum(tail) / len(tail)
        return abs(avg) if avg < 0 else 0.0

    def to_summary_dict(
        self,
        scenario_results: dict[str, float],
    ) -> dict[str, dict]:
        """
        Annotate raw scenario results with scenario metadata.

        Args:
            scenario_results: Output of run_all()

        Returns:
            dict of scenario_name → {label, spy_return, portfolio_impact, ...}
        """
        annotated: dict[str, dict] = {}
        for name, impact in scenario_results.items():
            params = STRESS_SCENARIOS.get(name, {})
            annotated[name] = {
                "label": params.get("label", name),
                "spy_return": params.get("spy_return"),
                "duration_days": params.get("duration_days"),
                "portfolio_impact": impact,
                "loss_pct": abs(impact) if impact < 0 else 0.0,
            }
        return annotated
