"""
Tests for apex.agents.scoring.dimensions._utils — shared scoring utilities.
"""
from __future__ import annotations

import math
import pytest

from apex.agents.scoring.dimensions._utils import (
    clamp,
    is_valid,
    pct_rank_score,
    percentile_rank,
    safe_float,
    weighted_avg,
)


# ---------------------------------------------------------------------------
# percentile_rank
# ---------------------------------------------------------------------------

class TestPercentileRank:
    def test_empty_universe_returns_half(self):
        assert percentile_rank(5.0, []) == 0.5

    def test_solo_element(self):
        # One element — midpoint (0.5)
        assert percentile_rank(5.0, [5.0]) == 0.5

    def test_lowest_in_universe(self):
        result = percentile_rank(1.0, [1.0, 2.0, 3.0, 4.0, 5.0])
        # 0 below + 0.5*(1 equal) / 5 = 0.1
        assert abs(result - 0.1) < 1e-9

    def test_highest_in_universe(self):
        result = percentile_rank(5.0, [1.0, 2.0, 3.0, 4.0, 5.0])
        # 4 below + 0.5 equal / 5 = 0.9
        assert abs(result - 0.9) < 1e-9

    def test_median(self):
        result = percentile_rank(3.0, [1.0, 2.0, 3.0, 4.0, 5.0])
        # 2 below + 0.5 equal / 5 = 0.5
        assert abs(result - 0.5) < 1e-9

    def test_result_in_zero_one(self):
        universe = list(range(100))
        for v in [-1, 0, 50, 99, 100]:
            r = percentile_rank(float(v), universe)
            assert 0.0 <= r <= 1.0


# ---------------------------------------------------------------------------
# pct_rank_score
# ---------------------------------------------------------------------------

class TestPctRankScore:
    def test_higher_is_better_top_score(self):
        score = pct_rank_score(100.0, [10.0, 50.0, 100.0], higher_is_better=True)
        assert score > 70.0  # near top

    def test_lower_is_better_top_score(self):
        # lowest value should get high score when lower_is_better
        score = pct_rank_score(10.0, [10.0, 50.0, 100.0], higher_is_better=False)
        assert score > 50.0

    def test_score_in_range_0_100(self):
        universe = list(range(1, 11))
        for v in universe:
            s = pct_rank_score(float(v), universe)
            assert 0.0 <= s <= 100.0


# ---------------------------------------------------------------------------
# weighted_avg
# ---------------------------------------------------------------------------

class TestWeightedAvg:
    def test_all_present(self):
        scores = {"a": 80.0, "b": 60.0}
        weights = {"a": 0.6, "b": 0.4}
        composite, confidence, missing = weighted_avg(scores, weights)
        assert abs(composite - 72.0) < 1e-9
        assert confidence == 1.0
        assert missing == []

    def test_missing_component(self):
        scores = {"a": 80.0}  # b missing
        weights = {"a": 0.5, "b": 0.5}
        composite, confidence, missing = weighted_avg(scores, weights)
        assert composite == 80.0          # only a contributes
        assert confidence == 0.5          # only 50% weight available
        assert "b" in missing

    def test_all_missing_returns_default(self):
        scores = {}
        weights = {"a": 0.5, "b": 0.5}
        composite, confidence, missing = weighted_avg(scores, weights)
        assert composite == 50.0
        assert confidence == 0.0

    def test_nan_values_treated_as_missing(self):
        scores = {"a": float("nan"), "b": 70.0}
        weights = {"a": 0.5, "b": 0.5}
        composite, confidence, missing = weighted_avg(scores, weights)
        assert composite == 70.0
        assert "a" in missing

    def test_different_weights(self):
        scores = {"a": 100.0, "b": 0.0}
        weights = {"a": 0.9, "b": 0.1}
        composite, _, _ = weighted_avg(scores, weights)
        # 100*0.9 / 0.9 = 100 (only a contributes if b=0.0 still present)
        # Wait, b=0.0 is valid: composite = (100*0.9 + 0*0.1) / 1.0 = 90.0
        assert abs(composite - 90.0) < 1e-9


# ---------------------------------------------------------------------------
# safe_float
# ---------------------------------------------------------------------------

class TestSafeFloat:
    def test_none_returns_nan(self):
        assert math.isnan(safe_float(None))

    def test_valid_returns_float(self):
        assert safe_float(3.14) == pytest.approx(3.14)

    def test_inf_returns_nan(self):
        assert math.isnan(safe_float(float("inf")))

    def test_nan_input_returns_nan(self):
        assert math.isnan(safe_float(float("nan")))

    def test_int_coerced(self):
        assert safe_float(5) == 5.0


# ---------------------------------------------------------------------------
# is_valid
# ---------------------------------------------------------------------------

class TestIsValid:
    def test_none_is_invalid(self):
        assert is_valid(None) is False

    def test_nan_is_invalid(self):
        assert is_valid(float("nan")) is False

    def test_inf_is_invalid(self):
        assert is_valid(float("inf")) is False

    def test_finite_is_valid(self):
        assert is_valid(3.14) is True

    def test_zero_is_valid(self):
        assert is_valid(0.0) is True


# ---------------------------------------------------------------------------
# clamp
# ---------------------------------------------------------------------------

class TestClamp:
    def test_within_range(self):
        assert clamp(50.0) == 50.0

    def test_below_lo(self):
        assert clamp(-5.0) == 0.0

    def test_above_hi(self):
        assert clamp(105.0) == 100.0

    def test_custom_bounds(self):
        assert clamp(0.5, lo=0.0, hi=1.0) == 0.5
        assert clamp(-1.0, lo=0.0, hi=1.0) == 0.0
        assert clamp(2.0, lo=0.0, hi=1.0) == 1.0
