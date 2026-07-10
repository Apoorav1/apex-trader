"""
Tests for apex.features.pipeline — FeaturePipeline.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from apex.features.pipeline import FeaturePipeline, _rsi, _atr, _zscore, _safe_div
from apex.core.types import FundamentalsData, MacroData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TODAY = date(2024, 1, 1)


def make_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close_base = 100.0
    returns = rng.normal(0.0003, 0.015, n)
    close = close_base * np.exp(np.cumsum(returns))
    high = close * (1.0 + rng.uniform(0.001, 0.015, n))
    low = close * (1.0 - rng.uniform(0.001, 0.015, n))
    open_ = close * (1.0 + rng.normal(0, 0.005, n))
    volume = rng.integers(100_000, 5_000_000, n).astype(float)
    df = pd.DataFrame({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }, index=dates)
    return df


def make_fundamentals(ticker: str = "AAPL") -> FundamentalsData:
    return FundamentalsData(
        ticker=ticker, as_of=TODAY,
        market_cap=2_000_000.0, pe_ratio=25.0, pe_ratio_ttm=25.0,
        pb_ratio=5.0, ev_ebitda=15.0, fcf_yield=0.04, dividend_yield=0.005,
        price_to_sales=3.0, gross_margin=0.45, operating_margin=0.25, net_margin=0.20,
        roe=0.30, roic=0.20, roa=0.10, revenue_growth_yoy=0.10, eps_growth_yoy=0.12,
        revenue_growth_3yr=0.15, eps_growth_3yr=0.10, debt_to_equity=1.2,
        current_ratio=1.5, cash_per_share=10.0, book_value_per_share=50.0,
        free_cash_flow=80_000.0, operating_cash_flow=80_000.0,
        sector="technology", industry="Software", employee_count=100_000,
    )


def make_macro(vix: float = 18.0) -> MacroData:
    return MacroData(
        as_of=TODAY, vix=vix, fed_funds_rate=5.25, us_10y_yield=4.5,
        us_2y_yield=4.8, yield_curve_spread=-0.3, cpi_yoy=3.5, pce_yoy=3.0,
        unemployment_rate=3.8, pmi_manufacturing=48.0, pmi_services=52.0,
        sp500_pe=21.0, dxy=104.0, gold_price=2000.0, wti_crude=80.0,
    )


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

class TestSafeDiv:
    def test_normal_division(self):
        a = pd.Series([4.0, 6.0, 9.0])
        b = pd.Series([2.0, 3.0, 3.0])
        result = _safe_div(a, b)
        expected = pd.Series([2.0, 2.0, 3.0])
        pd.testing.assert_series_equal(result, expected)

    def test_division_by_zero_gives_nan(self):
        a = pd.Series([1.0, 2.0])
        b = pd.Series([0.0, 2.0])
        result = _safe_div(a, b)
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == 1.0

    def test_fill_value(self):
        a = pd.Series([1.0])
        b = pd.Series([0.0])
        result = _safe_div(a, b, fill=0.0)
        assert result.iloc[0] == 0.0


class TestRsi:
    def test_output_length_matches_input(self):
        close = pd.Series(range(100), dtype=float)
        result = _rsi(close)
        assert len(result) == len(close)

    def test_rsi_in_range_0_100(self):
        rng = np.random.default_rng(0)
        close = pd.Series(100.0 + np.cumsum(rng.normal(0, 1, 200)))
        result = _rsi(close).dropna()
        assert (result >= 0.0).all()
        assert (result <= 100.0).all()

    def test_mostly_up_days_high_rsi(self):
        """Mixed series with strong upward trend should have RSI > 60."""
        rng = np.random.default_rng(0)
        # 90% up days, 10% down
        returns = np.where(rng.random(200) < 0.9, 0.5, -0.1)
        close = pd.Series(100.0 + np.cumsum(returns))
        result = _rsi(close).dropna()
        assert len(result) > 0
        assert result.iloc[-1] > 60.0


class TestAtr:
    def test_output_length(self):
        ohlcv = make_ohlcv(100)
        result = _atr(ohlcv["high"], ohlcv["low"], ohlcv["close"])
        assert len(result) == 100

    def test_atr_positive(self):
        ohlcv = make_ohlcv(100)
        result = _atr(ohlcv["high"], ohlcv["low"], ohlcv["close"]).dropna()
        assert (result > 0).all()


class TestZscore:
    def test_output_length(self):
        s = pd.Series(range(100), dtype=float)
        result = _zscore(s, window=50)  # window must be >= 21
        assert len(result) == 100

    def test_zscore_near_zero_mean(self):
        """Z-score of a stationary series should have mean close to 0."""
        rng = np.random.default_rng(0)
        s = pd.Series(rng.normal(0, 1, 500))
        result = _zscore(s, window=100).dropna()
        assert abs(result.mean()) < 0.5


# ---------------------------------------------------------------------------
# FeaturePipeline
# ---------------------------------------------------------------------------

class TestFeaturePipeline:
    @pytest.fixture
    def pipeline(self):
        return FeaturePipeline()

    def test_compute_returns_dataframe(self, pipeline):
        ohlcv = make_ohlcv(200)
        result = pipeline.compute(ohlcv)
        assert isinstance(result, pd.DataFrame)

    def test_output_index_matches_input(self, pipeline):
        ohlcv = make_ohlcv(200)
        result = pipeline.compute(ohlcv)
        assert len(result) == len(ohlcv)
        pd.testing.assert_index_equal(result.index, ohlcv.index)

    def test_required_feature_columns_present(self, pipeline):
        ohlcv = make_ohlcv(200)
        result = pipeline.compute(ohlcv)
        expected_cols = {
            "ret_1d", "ret_5d", "ret_21d", "ret_63d", "ret_252d",
            "vol_21d", "vol_63d", "atr_14",
            "momentum_12_1", "rsi_14", "mom_zscore",
            "sma_20", "sma_50", "sma_200",
            "price_vs_sma50", "price_vs_sma200",
            "adv_20", "volume_ratio",
            "market_regime",
        }
        assert expected_cols.issubset(set(result.columns))

    def test_first_row_is_nan_no_lookahead(self, pipeline):
        """shift(1) means first row must be NaN for all numeric columns."""
        ohlcv = make_ohlcv(200)
        result = pipeline.compute(ohlcv)
        numeric = result.select_dtypes(include=[np.number])
        for col in numeric.columns:
            assert pd.isna(result[col].iloc[0]), f"Column '{col}': first row should be NaN"

    def test_validate_no_lookahead_passes(self, pipeline):
        ohlcv = make_ohlcv(200)
        result = pipeline.compute(ohlcv)
        report = pipeline.validate_no_lookahead(result)
        assert report["passed"] is True, f"Lookahead issues: {report['issues']}"

    def test_no_infinite_values(self, pipeline):
        ohlcv = make_ohlcv(300)
        result = pipeline.compute(ohlcv)
        numeric = result.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.values).any()

    def test_with_fundamentals(self, pipeline):
        ohlcv = make_ohlcv(200)
        fd = make_fundamentals()
        result = pipeline.compute(ohlcv, fundamentals=fd)
        assert isinstance(result, pd.DataFrame)

    def test_with_macro_adds_vix_regime(self, pipeline):
        ohlcv = make_ohlcv(200)
        macro = make_macro(vix=25.0)
        result = pipeline.compute(ohlcv, macro=macro)
        assert "vix_regime" in result.columns
        # All values should be "medium" (20 <= vix <= 30)
        values = result["vix_regime"].dropna().unique().tolist()
        assert "medium" in values

    def test_with_low_vix(self, pipeline):
        ohlcv = make_ohlcv(200)
        macro = make_macro(vix=15.0)
        result = pipeline.compute(ohlcv, macro=macro)
        assert "vix_regime" in result.columns
        values = result["vix_regime"].dropna().unique().tolist()
        assert "low" in values

    def test_with_high_vix(self, pipeline):
        ohlcv = make_ohlcv(200)
        macro = make_macro(vix=45.0)
        result = pipeline.compute(ohlcv, macro=macro)
        values = result["vix_regime"].dropna().unique().tolist()
        assert "high" in values

    def test_with_none_vix_no_vix_regime_column(self, pipeline):
        """When vix is None, vix_regime column is NOT added to features."""
        ohlcv = make_ohlcv(200)
        macro = MacroData(
            as_of=TODAY, vix=None, fed_funds_rate=5.25, us_10y_yield=4.5,
            us_2y_yield=4.8, yield_curve_spread=-0.3, cpi_yoy=3.5, pce_yoy=3.0,
            unemployment_rate=3.8, pmi_manufacturing=48.0, pmi_services=52.0,
            sp500_pe=21.0, dxy=104.0, gold_price=2000.0, wti_crude=80.0,
        )
        result = pipeline.compute(ohlcv, macro=macro)
        # vix_regime should NOT be in columns since vix is None
        assert "vix_regime" not in result.columns

    def test_missing_columns_raises(self, pipeline):
        """Missing required columns should raise ValueError."""
        ohlcv = make_ohlcv(200).drop(columns=["volume"])
        with pytest.raises(ValueError, match="missing required columns"):
            pipeline.compute(ohlcv)

    def test_non_datetime_index_raises(self, pipeline):
        ohlcv = make_ohlcv(200)
        ohlcv = ohlcv.reset_index(drop=True)  # integer index
        with pytest.raises(TypeError, match="DatetimeIndex"):
            pipeline.compute(ohlcv)

    def test_too_few_bars_raises(self, pipeline):
        ohlcv = make_ohlcv(50)  # MIN_HISTORY = 60
        with pytest.raises(ValueError, match="at least"):
            pipeline.compute(ohlcv)

    def test_market_regime_contains_expected_values(self, pipeline):
        ohlcv = make_ohlcv(300)
        result = pipeline.compute(ohlcv)
        valid_values = {"bull", "bear", "choppy"}
        regimes = set(result["market_regime"].dropna().unique())
        assert regimes.issubset(valid_values)

    def test_ret_1d_approx_daily_return(self, pipeline):
        """ret_1d at row T should equal (close[T-1] / close[T-2] - 1)."""
        ohlcv = make_ohlcv(200)
        result = pipeline.compute(ohlcv)
        # Check row at index 5 (should be based on close[3] and close[4])
        close = ohlcv["close"]
        expected = close.iloc[4] / close.iloc[3] - 1.0
        actual = result["ret_1d"].iloc[5]
        assert abs(actual - expected) < 1e-9

    def test_rsi_values_in_range(self, pipeline):
        ohlcv = make_ohlcv(300)
        result = pipeline.compute(ohlcv)
        rsi = result["rsi_14"].dropna()
        assert (rsi >= 0.0).all()
        assert (rsi <= 100.0).all()
