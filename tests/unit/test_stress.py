"""
Tests for apex.agents.risk.stress — StressTester.
"""
from __future__ import annotations

import pytest

from apex.agents.risk.stress import StressTester, STRESS_SCENARIOS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tester():
    return StressTester()


WEIGHTS_SIMPLE = {"AAPL": 0.5, "MSFT": 0.3, "GOOGL": 0.2}
BETAS_SIMPLE = {"AAPL": 1.2, "MSFT": 0.9, "GOOGL": 1.1}

WEIGHTS_HIGH_BETA = {"TSLA": 0.6, "NVDA": 0.4}
BETAS_HIGH_BETA = {"TSLA": 2.5, "NVDA": 2.0}


# ---------------------------------------------------------------------------
# STRESS_SCENARIOS constant
# ---------------------------------------------------------------------------

class TestStressScenariosConstant:
    def test_all_expected_scenarios_present(self):
        expected = {
            "gfc_2008", "covid_2020", "rate_hike_2022", "dot_com_2000",
            "black_monday_1987", "taper_tantrum_2013", "russia_ukraine_2022",
        }
        assert expected.issubset(set(STRESS_SCENARIOS.keys()))

    def test_each_scenario_has_required_fields(self):
        for name, params in STRESS_SCENARIOS.items():
            assert "spy_return" in params, f"{name} missing spy_return"
            assert "vol_multiplier" in params, f"{name} missing vol_multiplier"
            assert "duration_days" in params, f"{name} missing duration_days"

    def test_spy_returns_are_negative(self):
        for name, params in STRESS_SCENARIOS.items():
            assert params["spy_return"] < 0, f"{name} SPY return should be negative"


# ---------------------------------------------------------------------------
# estimate_spy_impact
# ---------------------------------------------------------------------------

class TestEstimateSpyImpact:
    def test_zero_weights_returns_zero(self, tester):
        assert tester.estimate_spy_impact({}, {}, spy_return=-0.30) == 0.0

    def test_zero_total_weight_returns_zero(self, tester):
        result = tester.estimate_spy_impact({"AAPL": 0.0}, {}, spy_return=-0.30)
        assert result == 0.0

    def test_unit_beta_impact_equals_spy_return(self, tester):
        weights = {"A": 0.5, "B": 0.5}
        betas = {"A": 1.0, "B": 1.0}
        result = tester.estimate_spy_impact(weights, betas, spy_return=-0.20)
        assert abs(result - (-0.20)) < 1e-9

    def test_high_beta_amplifies_impact(self, tester):
        weights = {"X": 1.0}
        betas = {"X": 2.0}
        spy_return = -0.10
        result = tester.estimate_spy_impact(weights, betas, spy_return=spy_return)
        assert abs(result - (-0.20)) < 1e-9

    def test_zero_beta_cushions_impact(self, tester):
        weights = {"X": 1.0}
        betas = {"X": 0.0}
        result = tester.estimate_spy_impact(weights, betas, spy_return=-0.30)
        assert result == 0.0

    def test_missing_beta_defaults_to_market(self, tester):
        weights = {"UNKNOWN": 1.0}
        betas = {}  # no beta for UNKNOWN
        result = tester.estimate_spy_impact(weights, betas, spy_return=-0.10)
        assert abs(result - (-0.10)) < 1e-9

    def test_normalization_with_unequal_weights(self, tester):
        # Portfolio with weights summing to 2.0 should behave same as 0.5/0.5
        weights = {"A": 1.0, "B": 1.0}  # sum = 2.0
        betas = {"A": 1.0, "B": 1.0}
        result = tester.estimate_spy_impact(weights, betas, spy_return=-0.20)
        assert abs(result - (-0.20)) < 1e-9


# ---------------------------------------------------------------------------
# run_all
# ---------------------------------------------------------------------------

class TestRunAll:
    def test_returns_all_scenarios(self, tester):
        results = tester.run_all(WEIGHTS_SIMPLE, BETAS_SIMPLE)
        assert set(results.keys()) == set(STRESS_SCENARIOS.keys())

    def test_all_values_are_floats(self, tester):
        results = tester.run_all(WEIGHTS_SIMPLE, BETAS_SIMPLE)
        for name, val in results.items():
            assert isinstance(val, float), f"{name} not a float"

    def test_empty_weights_returns_zeros(self, tester):
        results = tester.run_all({}, {})
        assert all(v == 0.0 for v in results.values())

    def test_high_beta_portfolio_loses_more(self, tester):
        normal_results = tester.run_all(WEIGHTS_SIMPLE, BETAS_SIMPLE)
        high_beta_results = tester.run_all(WEIGHTS_HIGH_BETA, BETAS_HIGH_BETA)
        # GFC loss should be larger for high-beta portfolio
        assert high_beta_results["gfc_2008"] < normal_results["gfc_2008"]

    def test_covid_loss_negative(self, tester):
        results = tester.run_all(WEIGHTS_SIMPLE, BETAS_SIMPLE)
        assert results["covid_2020"] < 0.0


# ---------------------------------------------------------------------------
# run_scenario
# ---------------------------------------------------------------------------

class TestRunScenario:
    def test_known_scenario(self, tester):
        result = tester.run_scenario("gfc_2008", WEIGHTS_SIMPLE, BETAS_SIMPLE)
        assert result["scenario"] == "gfc_2008"
        assert "estimated_portfolio_return" in result
        assert "ticker_contributions" in result
        assert result["estimated_portfolio_return"] < 0.0

    def test_unknown_scenario_raises(self, tester):
        with pytest.raises(ValueError, match="Unknown scenario"):
            tester.run_scenario("fake_scenario_2099", WEIGHTS_SIMPLE, BETAS_SIMPLE)

    def test_contributions_sum_to_impact(self, tester):
        result = tester.run_scenario("gfc_2008", WEIGHTS_SIMPLE, BETAS_SIMPLE)
        contributions_sum = sum(result["ticker_contributions"].values())
        impact = result["estimated_portfolio_return"]
        assert abs(contributions_sum - impact) < 1e-9

    def test_loss_pct_is_absolute(self, tester):
        result = tester.run_scenario("gfc_2008", WEIGHTS_SIMPLE, BETAS_SIMPLE)
        # loss_pct should be the absolute value (positive)
        assert result["estimated_portfolio_loss_pct"] >= 0.0

    def test_metadata_present(self, tester):
        result = tester.run_scenario("covid_2020", WEIGHTS_SIMPLE, BETAS_SIMPLE)
        assert "label" in result
        assert "description" in result
        assert "spy_return" in result
        assert "duration_days" in result
        assert "vol_multiplier" in result


# ---------------------------------------------------------------------------
# worst_scenario
# ---------------------------------------------------------------------------

class TestWorstScenario:
    def test_returns_tuple(self, tester):
        name, val = tester.worst_scenario(WEIGHTS_SIMPLE, BETAS_SIMPLE)
        assert isinstance(name, str)
        assert isinstance(val, float)

    def test_worst_is_most_negative(self, tester):
        results = tester.run_all(WEIGHTS_SIMPLE, BETAS_SIMPLE)
        worst_name, worst_val = tester.worst_scenario(WEIGHTS_SIMPLE, BETAS_SIMPLE)
        assert worst_val == min(results.values())
        assert worst_name == min(results, key=lambda k: results[k])


# ---------------------------------------------------------------------------
# average_tail_loss
# ---------------------------------------------------------------------------

class TestAverageTailLoss:
    def test_positive_result(self, tester):
        result = tester.average_tail_loss(WEIGHTS_SIMPLE, BETAS_SIMPLE, n_worst=3)
        assert result >= 0.0

    def test_more_scenarios_gives_smaller_tail_loss(self, tester):
        tail_3 = tester.average_tail_loss(WEIGHTS_SIMPLE, BETAS_SIMPLE, n_worst=3)
        tail_5 = tester.average_tail_loss(WEIGHTS_SIMPLE, BETAS_SIMPLE, n_worst=5)
        # Averaging more scenarios dilutes the worst — so tail_5 <= tail_3
        assert tail_5 <= tail_3 + 1e-9


# ---------------------------------------------------------------------------
# to_summary_dict
# ---------------------------------------------------------------------------

class TestToSummaryDict:
    def test_annotates_results(self, tester):
        raw = tester.run_all(WEIGHTS_SIMPLE, BETAS_SIMPLE)
        annotated = tester.to_summary_dict(raw)
        for name, info in annotated.items():
            assert "label" in info
            assert "spy_return" in info
            assert "portfolio_impact" in info
            assert "loss_pct" in info
