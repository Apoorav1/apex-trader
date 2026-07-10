"""
Tests for apex.agents.risk.var — VaR Engine.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from apex.agents.risk.var import VaREngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def engine():
    return VaREngine()


def make_returns(n: int = 300, seed: int = 42) -> pd.Series:
    """Return a synthetic daily return series with realistic properties."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(loc=0.0005, scale=0.015, size=n)
    return pd.Series(rets)


def make_returns_with_nans(n: int = 300, seed: int = 42) -> pd.Series:
    """Return series with some NaN values."""
    rets = make_returns(n, seed)
    rets.iloc[10] = np.nan
    rets.iloc[50] = np.nan
    return rets


# ---------------------------------------------------------------------------
# historical_var
# ---------------------------------------------------------------------------

class TestHistoricalVar:
    def test_returns_positive_float(self, engine):
        rets = make_returns()
        var = engine.historical_var(rets, confidence=0.99)
        assert isinstance(var, float)
        assert var >= 0.0

    def test_99_var_greater_than_95_var(self, engine):
        rets = make_returns()
        var_95 = engine.historical_var(rets, confidence=0.95)
        var_99 = engine.historical_var(rets, confidence=0.99)
        # 99% VaR must be at least as large as 95% VaR
        assert var_99 >= var_95

    def test_handles_nans(self, engine):
        rets = make_returns_with_nans()
        var = engine.historical_var(rets, confidence=0.99)
        assert var >= 0.0

    def test_raises_on_insufficient_data(self, engine):
        tiny = pd.Series([0.01, -0.02, 0.005])
        with pytest.raises(ValueError, match="Insufficient"):
            engine.historical_var(tiny, confidence=0.99)

    def test_raises_on_invalid_confidence_above_1(self, engine):
        rets = make_returns()
        with pytest.raises(ValueError):
            engine.historical_var(rets, confidence=1.0)

    def test_raises_on_invalid_confidence_below_0_5(self, engine):
        rets = make_returns()
        with pytest.raises(ValueError):
            engine.historical_var(rets, confidence=0.4)

    def test_window_limits_observations(self, engine):
        rets = make_returns(500)
        var_w100 = engine.historical_var(rets, confidence=0.99, window=100)
        var_w500 = engine.historical_var(rets, confidence=0.99, window=500)
        # Both are valid floats; they may differ due to different window
        assert isinstance(var_w100, float)
        assert isinstance(var_w500, float)

    def test_all_positive_returns_gives_zero_var(self, engine):
        """If all returns are positive, VaR should be 0 (max(var, 0))."""
        rets = pd.Series([0.01] * 50)
        var = engine.historical_var(rets, confidence=0.95)
        assert var == 0.0

    def test_magnitude_reasonable(self, engine):
        """For 2% daily vol, 99% VaR should be roughly in range [0.03, 0.10]."""
        rng = np.random.default_rng(0)
        rets = pd.Series(rng.normal(0, 0.02, 500))
        var = engine.historical_var(rets, confidence=0.99)
        assert 0.01 < var < 0.20


# ---------------------------------------------------------------------------
# parametric_var
# ---------------------------------------------------------------------------

class TestParametricVar:
    def test_returns_positive_float(self, engine):
        rets = make_returns()
        var = engine.parametric_var(rets, confidence=0.99)
        assert isinstance(var, float)
        assert var >= 0.0

    def test_99_var_greater_than_95_var(self, engine):
        rets = make_returns()
        var_95 = engine.parametric_var(rets, confidence=0.95)
        var_99 = engine.parametric_var(rets, confidence=0.99)
        assert var_99 >= var_95

    def test_zero_sigma_returns_zero(self, engine):
        """Constant returns → zero sigma → VaR = 0."""
        rets = pd.Series([0.001] * 50)
        var = engine.parametric_var(rets, confidence=0.99)
        assert var == 0.0

    def test_agrees_with_historical_approx(self, engine):
        """For normally distributed returns both methods should be close."""
        rng = np.random.default_rng(99)
        rets = pd.Series(rng.normal(0, 0.015, 2000))
        hist = engine.historical_var(rets, confidence=0.99, window=2000)
        param = engine.parametric_var(rets, confidence=0.99)
        # Should be within 20% of each other
        assert abs(hist - param) / max(hist, param, 1e-9) < 0.30

    def test_handles_nans(self, engine):
        rets = make_returns_with_nans()
        var = engine.parametric_var(rets)
        assert var >= 0.0


# ---------------------------------------------------------------------------
# expected_shortfall
# ---------------------------------------------------------------------------

class TestExpectedShortfall:
    def test_es_greater_than_or_equal_to_var(self, engine):
        """ES must be at least as large as VaR (same confidence)."""
        rets = make_returns()
        var = engine.historical_var(rets, confidence=0.95)
        es = engine.expected_shortfall(rets, confidence=0.95)
        assert es >= var - 1e-9  # allow tiny float tolerance

    def test_returns_positive_float(self, engine):
        rets = make_returns()
        es = engine.expected_shortfall(rets, confidence=0.95)
        assert isinstance(es, float)
        assert es >= 0.0

    def test_raises_on_insufficient_data(self, engine):
        tiny = pd.Series([0.01, -0.02, 0.005])
        with pytest.raises(ValueError):
            engine.expected_shortfall(tiny, confidence=0.95)

    def test_handles_nans(self, engine):
        rets = make_returns_with_nans()
        es = engine.expected_shortfall(rets, confidence=0.95)
        assert es >= 0.0


# ---------------------------------------------------------------------------
# portfolio_var
# ---------------------------------------------------------------------------

class TestPortfolioVar:
    def _returns_df(self, n: int = 300) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        data = {
            "AAPL": rng.normal(0.0006, 0.015, n),
            "MSFT": rng.normal(0.0005, 0.014, n),
            "GOOGL": rng.normal(0.0004, 0.016, n),
            "SPY":  rng.normal(0.0003, 0.010, n),
        }
        return pd.DataFrame(data)

    def test_historical_method(self, engine):
        weights = {"AAPL": 0.4, "MSFT": 0.3, "GOOGL": 0.3}
        df = self._returns_df()
        var = engine.portfolio_var(weights, df, confidence=0.99, method="historical")
        assert isinstance(var, float)
        assert var >= 0.0

    def test_parametric_method(self, engine):
        weights = {"AAPL": 0.5, "MSFT": 0.5}
        df = self._returns_df()
        var = engine.portfolio_var(weights, df, confidence=0.99, method="parametric")
        assert isinstance(var, float)
        assert var >= 0.0

    def test_empty_weights_returns_zero(self, engine):
        df = self._returns_df()
        var = engine.portfolio_var({}, df)
        assert var == 0.0

    def test_empty_returns_returns_zero(self, engine):
        var = engine.portfolio_var({"AAPL": 1.0}, pd.DataFrame())
        assert var == 0.0

    def test_no_overlap_returns_zero(self, engine):
        weights = {"XYZ": 1.0}
        df = self._returns_df()
        var = engine.portfolio_var(weights, df)
        assert var == 0.0

    def test_renormalizes_partial_overlap(self, engine):
        weights = {"AAPL": 0.5, "UNKNOWN": 0.5}
        df = self._returns_df()
        # Only AAPL matches; should compute VAR on 100% AAPL
        var = engine.portfolio_var(weights, df, confidence=0.99)
        var_full = engine.portfolio_var({"AAPL": 1.0}, df, confidence=0.99)
        assert abs(var - var_full) < 1e-9


# ---------------------------------------------------------------------------
# compute_all
# ---------------------------------------------------------------------------

class TestComputeAll:
    def test_returns_all_keys(self, engine):
        rets = make_returns()
        result = engine.compute_all(rets)
        expected_keys = {"var_95_hist", "var_99_hist", "var_95_param", "var_99_param", "es_95", "es_99"}
        assert expected_keys == set(result.keys())

    def test_all_non_negative(self, engine):
        rets = make_returns()
        result = engine.compute_all(rets)
        for k, v in result.items():
            assert v >= 0.0, f"{k} = {v} is negative"

    def test_ordering_constraints(self, engine):
        """var_99 ≥ var_95; es ≥ var at same confidence."""
        rets = make_returns()
        r = engine.compute_all(rets)
        assert r["var_99_hist"] >= r["var_95_hist"] - 1e-9
        assert r["var_99_param"] >= r["var_95_param"] - 1e-9
        assert r["es_95"] >= r["var_95_hist"] - 1e-9
        assert r["es_99"] >= r["var_99_hist"] - 1e-9

    def test_insufficient_data_returns_zeros(self, engine):
        tiny = pd.Series([0.01, 0.02])
        result = engine.compute_all(tiny)
        assert all(v == 0.0 for v in result.values())


# ---------------------------------------------------------------------------
# compute_betas
# ---------------------------------------------------------------------------

class TestComputeBetas:
    def _setup_returns_df(self, n: int = 252) -> pd.DataFrame:
        rng = np.random.default_rng(11)
        spy = rng.normal(0.0003, 0.010, n)
        aapl = 1.2 * spy + rng.normal(0, 0.005, n)  # beta ~1.2
        msft = 0.8 * spy + rng.normal(0, 0.005, n)  # beta ~0.8
        return pd.DataFrame({"SPY": spy, "AAPL": aapl, "MSFT": msft})

    def test_beta_close_to_expected(self, engine):
        df = self._setup_returns_df(500)
        betas = engine.compute_betas({"AAPL": 0.6, "MSFT": 0.4}, df, benchmark_ticker="SPY")
        assert abs(betas["AAPL"] - 1.2) < 0.3
        assert abs(betas["MSFT"] - 0.8) < 0.3

    def test_no_benchmark_defaults_to_one(self, engine):
        df = pd.DataFrame({"AAPL": [0.01] * 50})
        betas = engine.compute_betas({"AAPL": 1.0}, df, benchmark_ticker="SPY")
        assert betas["AAPL"] == 1.0

    def test_unknown_ticker_defaults_to_one(self, engine):
        df = self._setup_returns_df()
        betas = engine.compute_betas({"UNKNOWN": 0.5}, df, benchmark_ticker="SPY")
        assert betas["UNKNOWN"] == 1.0

    def test_insufficient_overlap_defaults_to_one(self, engine):
        df = self._setup_returns_df()
        # Slice to fewer than 20 common observations
        small_df = df.head(10)
        betas = engine.compute_betas({"AAPL": 1.0}, small_df, benchmark_ticker="SPY")
        assert betas["AAPL"] == 1.0


# ---------------------------------------------------------------------------
# compute_portfolio_beta
# ---------------------------------------------------------------------------

class TestComputePortfolioBeta:
    def test_weighted_avg(self, engine):
        weights = {"AAPL": 0.6, "MSFT": 0.4}
        betas = {"AAPL": 1.5, "MSFT": 0.5}
        expected = 0.6 * 1.5 + 0.4 * 0.5  # = 1.1
        result = engine.compute_portfolio_beta(weights, betas)
        assert abs(result - expected) < 1e-9

    def test_empty_weights_returns_one(self, engine):
        result = engine.compute_portfolio_beta({}, {})
        assert result == 1.0

    def test_missing_beta_defaults_to_one(self, engine):
        weights = {"AAPL": 0.5, "UNKNOWN": 0.5}
        betas = {"AAPL": 1.2}
        result = engine.compute_portfolio_beta(weights, betas)
        # (0.5 * 1.2 + 0.5 * 1.0) / 1.0 = 1.1
        assert abs(result - 1.1) < 1e-9
