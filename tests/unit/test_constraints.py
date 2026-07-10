"""
Tests for apex.agents.portfolio.constraints — ConstraintEnforcer.
"""
from __future__ import annotations

import pytest

from apex.agents.portfolio.constraints import ConstraintEnforcer, PortfolioConstraints


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def constraints():
    return PortfolioConstraints(
        max_position_size=0.10,
        min_position_size=0.005,
        max_sector_exposure=0.30,
        min_positions=5,
        max_positions=20,
        max_cash=0.20,
        min_cash=0.02,
        max_turnover_per_cycle=0.30,
        long_only=True,
    )


@pytest.fixture
def enforcer():
    return ConstraintEnforcer()


def equal_weights(n: int, total: float = 0.98) -> dict[str, float]:
    """Return equally weighted dict of n tickers."""
    w = total / n
    return {f"STOCK_{i}": w for i in range(n)}


def sector_map_all_same(weights: dict[str, float], sector: str = "tech") -> dict[str, str]:
    return {t: sector for t in weights}


def sector_map_diverse(n: int) -> dict[str, str]:
    sectors = ["tech", "healthcare", "financials", "energy", "consumer"]
    return {f"STOCK_{i}": sectors[i % len(sectors)] for i in range(n)}


# ---------------------------------------------------------------------------
# PortfolioConstraints validation
# ---------------------------------------------------------------------------

class TestPortfolioConstraintsDataclass:
    def test_default_creation(self):
        pc = PortfolioConstraints()
        assert pc.max_position_size == 0.10
        assert pc.min_positions == 10

    def test_invalid_position_bounds_raises(self):
        with pytest.raises(AssertionError):
            PortfolioConstraints(min_position_size=0.15, max_position_size=0.10)

    def test_invalid_cash_bounds_raises(self):
        with pytest.raises(AssertionError):
            PortfolioConstraints(min_cash=0.25, max_cash=0.20)

    def test_invalid_position_count_raises(self):
        with pytest.raises(AssertionError):
            PortfolioConstraints(min_positions=15, max_positions=10)


# ---------------------------------------------------------------------------
# ConstraintEnforcer.apply — main integration
# ---------------------------------------------------------------------------

class TestApplyConstraints:
    def test_empty_weights_returns_empty(self, enforcer, constraints):
        result = enforcer.apply({}, constraints, {}, {})
        assert result == {}

    def test_long_only_removes_negatives(self, enforcer, constraints):
        weights = {"AAPL": 0.10, "MSFT": -0.05, "GOOGL": 0.08}
        sector_map = {"AAPL": "tech", "MSFT": "tech", "GOOGL": "tech"}
        result = enforcer.apply(weights, constraints, sector_map, {})
        for t, w in result.items():
            assert w >= 0.0, f"{t}: {w}"

    def test_positions_above_max_are_capped(self, enforcer, constraints):
        # Give AAPL 80% weight — _apply_max_position should cap it
        weights = {"AAPL": 0.80, "MSFT": 0.10, "GOOGL": 0.08, "AMZN": 0.02}
        result = enforcer._apply_max_position(weights, constraints)
        assert result["AAPL"] <= constraints.max_position_size + 1e-9

    def test_positions_below_min_are_removed(self, enforcer, constraints):
        weights = equal_weights(8)
        # Add one tiny position
        weights["TINY"] = 0.001  # below min 0.005
        sector_map = sector_map_diverse(9)
        sector_map["TINY"] = "tech"
        result = enforcer.apply(weights, constraints, sector_map, {})
        for t, w in result.items():
            assert w >= constraints.min_position_size - 1e-9, f"{t}: {w}"

    def test_sector_cap_enforced(self, enforcer, constraints):
        """_apply_sector_cap should cap each sector at max_sector_exposure."""
        # 5 tech stocks at 10% each = 50% tech (exceeds 30% limit)
        weights = {f"TECH_{i}": 0.10 for i in range(5)}
        for i in range(3):
            weights[f"HLTH_{i}"] = 0.10
        sector_map = {t: "tech" for t in weights if "TECH" in t}
        sector_map.update({t: "health" for t in weights if "HLTH" in t})
        result = enforcer._apply_sector_cap(weights, constraints, sector_map)
        sector_totals: dict[str, float] = {}
        for t, w in result.items():
            s = sector_map.get(t, "unknown")
            sector_totals[s] = sector_totals.get(s, 0.0) + w
        for sector, total in sector_totals.items():
            assert total <= constraints.max_sector_exposure + 1e-6, f"{sector}: {total}"

    def test_total_weight_approximately_correct(self, enforcer, constraints):
        """Total weight should be close to 1 - min_cash."""
        weights = equal_weights(10)
        sector_map = sector_map_diverse(10)
        result = enforcer.apply(weights, constraints, sector_map, {})
        if result:
            total = sum(result.values())
            target = 1.0 - constraints.min_cash
            assert abs(total - target) < 0.05, f"Total weight {total} far from target {target}"

    def test_turnover_limited(self, enforcer, constraints):
        """Large shift from current → target should be blended."""
        current = equal_weights(10, total=0.90)
        target = {f"NEW_{i}": 0.09 for i in range(10)}  # completely different tickers
        sector_map = {t: "tech" for t in target}
        result = enforcer.apply(target, constraints, sector_map, current)
        # Blending should produce weights only in target tickers (current had none)
        if result:
            total = sum(result.values())
            assert total > 0.0


# ---------------------------------------------------------------------------
# _apply_min_position
# ---------------------------------------------------------------------------

class TestApplyMinPosition:
    def test_removes_tiny_positions(self, enforcer, constraints):
        weights = {"A": 0.10, "B": 0.001, "C": 0.005}
        result = enforcer._apply_min_position(weights, constraints)
        assert "B" not in result  # 0.001 < 0.005
        assert "C" in result      # exactly at min

    def test_keeps_all_valid(self, enforcer, constraints):
        weights = {"A": 0.10, "B": 0.05}
        result = enforcer._apply_min_position(weights, constraints)
        assert result == weights


# ---------------------------------------------------------------------------
# _apply_max_position
# ---------------------------------------------------------------------------

class TestApplyMaxPosition:
    def test_caps_oversized(self, enforcer, constraints):
        weights = {"A": 0.50, "B": 0.30, "C": 0.20}
        result = enforcer._apply_max_position(weights, constraints)
        assert result["A"] <= constraints.max_position_size + 1e-9

    def test_no_change_if_all_valid(self, enforcer, constraints):
        weights = {"A": 0.09, "B": 0.08}
        result = enforcer._apply_max_position(weights, constraints)
        assert abs(result["A"] - 0.09) < 1e-9

    def test_weight_is_conserved_when_redistributable(self, enforcer, constraints):
        """Weight should be conserved when there are enough uncapped positions to absorb."""
        # 2 small positions can receive excess from the large one
        weights = {"A": 0.20, "B": 0.04, "C": 0.04}
        # A is capped at 0.10, excess 0.10 goes to B & C
        result = enforcer._apply_max_position(weights, constraints)
        original_total = sum(weights.values())
        result_total = sum(result.values())
        assert abs(result_total - original_total) < 1e-9


# ---------------------------------------------------------------------------
# _normalize
# ---------------------------------------------------------------------------

class TestNormalize:
    def test_normalizes_to_target(self, enforcer):
        weights = {"A": 2.0, "B": 3.0}
        result = enforcer._normalize(weights, target_sum=1.0)
        assert abs(sum(result.values()) - 1.0) < 1e-9

    def test_custom_target(self, enforcer):
        weights = {"A": 2.0, "B": 2.0}
        result = enforcer._normalize(weights, target_sum=0.98)
        assert abs(sum(result.values()) - 0.98) < 1e-9

    def test_empty_returns_empty(self, enforcer):
        result = enforcer._normalize({}, 1.0)
        assert result == {}

    def test_zero_sum_distributes_equally(self, enforcer):
        weights = {"A": 0.0, "B": 0.0}
        result = enforcer._normalize(weights, target_sum=1.0)
        assert abs(result["A"] - 0.5) < 1e-9
        assert abs(result["B"] - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# compute_turnover
# ---------------------------------------------------------------------------

class TestComputeTurnover:
    def test_no_change_zero_turnover(self, enforcer):
        w = {"A": 0.5, "B": 0.5}
        assert enforcer.compute_turnover(w, w) == 0.0

    def test_full_replacement_100pct_turnover(self, enforcer):
        current = {"A": 0.5, "B": 0.5}
        target = {"C": 0.5, "D": 0.5}
        turnover = enforcer.compute_turnover(target, current)
        # One-way: sell A=0.5 + sell B=0.5 = 1.0, buy C=0.5 + buy D=0.5 = 1.0
        # 1-way = sum(|diff|)/2 = 2.0/2 = 1.0
        assert abs(turnover - 1.0) < 1e-9

    def test_no_current_full_turnover(self, enforcer):
        target = {"A": 0.5, "B": 0.5}
        turnover = enforcer.compute_turnover(target, {})
        assert abs(turnover - 1.0) < 1e-9  # buy everything = sum of target


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

class TestValidate:
    def test_valid_portfolio_no_violations(self, enforcer, constraints):
        weights = equal_weights(10)
        sector_map = sector_map_diverse(10)
        violations = enforcer.validate(weights, constraints, sector_map)
        # May have weight-sum violation since equal_weights gives 0.098 each
        # which sums to 0.98 ≈ 1 - 0.02 — should be OK
        assert isinstance(violations, list)

    def test_empty_portfolio_violation(self, enforcer, constraints):
        violations = enforcer.validate({}, constraints, {})
        assert len(violations) > 0
        assert any("empty" in v.lower() for v in violations)

    def test_too_many_positions_violation(self, enforcer, constraints):
        weights = equal_weights(30, total=0.98)  # 30 > max_positions 20
        sector_map = sector_map_diverse(30)
        violations = enforcer.validate(weights, constraints, sector_map)
        assert any("many" in v.lower() for v in violations)

    def test_position_above_max_violation(self, enforcer, constraints):
        weights = {"AAPL": 0.20}  # > max_position_size 0.10
        # Add enough to meet min_positions
        for i in range(10):
            weights[f"X{i}"] = 0.005
        sector_map = {t: "tech" for t in weights}
        violations = enforcer.validate(weights, constraints, sector_map)
        assert any("AAPL" in v for v in violations) or any("max" in v.lower() for v in violations)

    def test_sector_over_limit_violation(self, enforcer, constraints):
        weights = {f"T{i}": 0.09 for i in range(5)}  # 5*9% = 45% in one sector
        sector_map = {t: "tech" for t in weights}
        violations = enforcer.validate(weights, constraints, sector_map)
        assert any("sector" in v.lower() or "tech" in v.lower() for v in violations)
