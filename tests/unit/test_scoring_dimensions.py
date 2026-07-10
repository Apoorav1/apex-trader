"""
Tests for apex.agents.scoring.dimensions — individual dimension scorers.

Covers: ValuationScorer, QualityScorer, MomentumScorer, MacroFitScorer,
        CapitalEfficiencyScorer.
"""
from __future__ import annotations

import math
from datetime import date
from typing import Any

import pandas as pd
import pytest

from apex.core.types import (
    DimensionScore,
    FundamentalsData,
    MacroData,
    MarketRegime,
)
from apex.agents.scoring.dimensions.valuation import ValuationScorer
from apex.agents.scoring.dimensions.quality import QualityScorer
from apex.agents.scoring.dimensions.momentum import MomentumScorer
from apex.agents.scoring.dimensions.macro_fit import MacroFitScorer
from apex.agents.scoring.dimensions.capital_efficiency import CapitalEfficiencyScorer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TODAY = date(2024, 1, 1)


def make_fundamentals(
    ticker: str = "AAPL",
    sector: str = "technology",
    pe_ratio: float | None = 25.0,
    pb_ratio: float | None = 5.0,
    ev_ebitda: float | None = 15.0,
    fcf_yield: float | None = 0.04,
    dividend_yield: float | None = 0.005,
    roe: float | None = 0.30,
    roic: float | None = 0.20,
    gross_margin: float | None = 0.45,
    debt_to_equity: float | None = 1.2,
    current_ratio: float | None = 1.5,
    revenue_growth_yoy: float | None = 0.10,
    market_cap: float | None = 2_000_000.0,
    operating_cash_flow: float | None = 80_000.0,
) -> FundamentalsData:
    return FundamentalsData(
        ticker=ticker,
        as_of=TODAY,
        market_cap=market_cap,
        pe_ratio=pe_ratio,
        pe_ratio_ttm=pe_ratio,
        pb_ratio=pb_ratio,
        ev_ebitda=ev_ebitda,
        fcf_yield=fcf_yield,
        dividend_yield=dividend_yield,
        price_to_sales=3.0,
        gross_margin=gross_margin,
        operating_margin=0.25,
        net_margin=0.20,
        roe=roe,
        roic=roic,
        roa=0.10,
        revenue_growth_yoy=revenue_growth_yoy,
        eps_growth_yoy=0.12,
        revenue_growth_3yr=0.15,
        eps_growth_3yr=0.10,
        debt_to_equity=debt_to_equity,
        current_ratio=current_ratio,
        cash_per_share=10.0,
        book_value_per_share=50.0,
        free_cash_flow=80_000.0,
        operating_cash_flow=operating_cash_flow,
        sector=sector,
        industry="Software",
        employee_count=100_000,
    )


def make_universe(n: int = 10) -> dict[str, FundamentalsData]:
    """Create a universe of n tickers with varying fundamentals."""
    universe = {}
    pe_ratios = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0, 80.0]
    for i in range(n):
        sym = f"STOCK_{i}"
        universe[sym] = make_fundamentals(
            ticker=sym,
            sector="technology",
            pe_ratio=pe_ratios[i % len(pe_ratios)],
            roe=0.05 + 0.05 * i,
            roic=0.05 + 0.04 * i,
        )
    return universe


def make_features(
    momentum_12_1: float = 0.15,
    ret_1d: float = 0.002,
    rsi_14: float = 55.0,
    price_vs_sma200: float = 0.05,
    volume_ratio: float = 1.2,
    mom_zscore: float = 0.8,
    vol_21d: float = 0.20,
) -> pd.Series:
    return pd.Series({
        "momentum_12_1": momentum_12_1,
        "ret_1d": ret_1d,
        "rsi_14": rsi_14,
        "price_vs_sma200": price_vs_sma200,
        "volume_ratio": volume_ratio,
        "mom_zscore": mom_zscore,
        "vol_21d": vol_21d,
    })


def make_universe_features(n: int = 5) -> dict[str, pd.Series]:
    """Create universe feature series."""
    result = {}
    mom_values = [0.05, 0.10, 0.15, 0.20, 0.25]
    for i in range(n):
        sym = f"STOCK_{i}"
        result[sym] = make_features(
            momentum_12_1=mom_values[i % len(mom_values)],
            ret_1d=0.001 * i,
            rsi_14=40.0 + 10.0 * i,
        )
    return result


def make_macro(vix: float | None = 20.0) -> MacroData:
    return MacroData(
        as_of=TODAY,
        vix=vix,
        fed_funds_rate=5.25,
        us_10y_yield=4.5,
        us_2y_yield=4.8,
        yield_curve_spread=-0.3,
        cpi_yoy=3.5,
        pce_yoy=3.0,
        unemployment_rate=3.8,
        pmi_manufacturing=48.0,
        pmi_services=52.0,
        sp500_pe=21.0,
        dxy=104.0,
        gold_price=2000.0,
        wti_crude=80.0,
    )


# ---------------------------------------------------------------------------
# ValuationScorer
# ---------------------------------------------------------------------------

class TestValuationScorer:
    @pytest.fixture
    def scorer(self):
        return ValuationScorer()

    def test_returns_dimension_score(self, scorer):
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, universe)
        assert isinstance(result, DimensionScore)
        assert result.name == "valuation"

    def test_score_in_0_100(self, scorer):
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, universe)
        assert 0.0 <= result.score <= 100.0

    def test_confidence_in_0_1(self, scorer):
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, universe)
        assert 0.0 <= result.confidence <= 1.0

    def test_cheap_stock_scores_higher(self, scorer):
        universe = make_universe(10)
        # cheap: low P/E
        cheap = make_fundamentals(pe_ratio=10.0, ev_ebitda=8.0, fcf_yield=0.08)
        # expensive: high P/E
        expensive = make_fundamentals(pe_ratio=80.0, ev_ebitda=40.0, fcf_yield=0.01)
        score_cheap = scorer.score("CHEAP", cheap, universe)
        score_expensive = scorer.score("EXPENSIVE", expensive, universe)
        assert score_cheap.score >= score_expensive.score

    def test_missing_all_metrics_low_confidence(self, scorer):
        fd = make_fundamentals(
            pe_ratio=None,
            ev_ebitda=None,
            fcf_yield=None,
            pb_ratio=None,
            dividend_yield=None,
        )
        universe = make_universe(5)
        result = scorer.score("EMPTY", fd, universe)
        assert result.confidence == 0.0

    def test_missing_some_metrics_partial_confidence(self, scorer):
        fd = make_fundamentals(pe_ratio=None, pb_ratio=None)
        universe = make_universe(5)
        result = scorer.score("PARTIAL", fd, universe)
        assert 0.0 < result.confidence < 1.0

    def test_solo_universe_neutral_score(self, scorer):
        """Single ticker in universe → neutral score of 50."""
        fd = make_fundamentals()
        result = scorer.score("AAPL", fd, {"AAPL": fd})
        assert abs(result.score - 50.0) < 1.0  # close to neutral

    def test_negative_pe_treated_as_missing(self, scorer):
        """Negative P/E is sanitized to NaN."""
        fd = make_fundamentals(pe_ratio=-5.0)
        universe = make_universe(5)
        result = scorer.score("AAPL", fd, universe)
        assert "missing_forward_pe" in result.flags

    def test_extremely_high_pe_treated_as_missing(self, scorer):
        """P/E > 500 should be treated as missing."""
        fd = make_fundamentals(pe_ratio=999.0)
        universe = make_universe(5)
        result = scorer.score("AAPL", fd, universe)
        assert "missing_forward_pe" in result.flags


# ---------------------------------------------------------------------------
# QualityScorer
# ---------------------------------------------------------------------------

class TestQualityScorer:
    @pytest.fixture
    def scorer(self):
        return QualityScorer()

    def test_returns_dimension_score(self, scorer):
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, universe)
        assert isinstance(result, DimensionScore)
        assert result.name == "quality"

    def test_score_in_0_100(self, scorer):
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, universe)
        assert 0.0 <= result.score <= 100.0

    def test_high_roe_roic_scores_higher(self, scorer):
        universe = make_universe(10)
        high_quality = make_fundamentals(roe=0.50, roic=0.40, gross_margin=0.70, debt_to_equity=0.1)
        low_quality = make_fundamentals(roe=0.05, roic=0.03, gross_margin=0.20, debt_to_equity=3.0)
        score_high = scorer.score("HQ", high_quality, universe)
        score_low = scorer.score("LQ", low_quality, universe)
        assert score_high.score >= score_low.score

    def test_missing_all_fields_zero_confidence(self, scorer):
        fd = make_fundamentals(
            roe=None, roic=None, gross_margin=None,
            debt_to_equity=None, current_ratio=None, fcf_yield=None,
        )
        universe = make_universe(5)
        result = scorer.score("EMPTY", fd, universe)
        assert result.confidence == 0.0

    def test_components_in_result(self, scorer):
        fd = make_fundamentals()
        universe = make_universe(5)
        result = scorer.score("AAPL", fd, universe)
        assert len(result.components) > 0

    def test_negative_dte_treated_as_missing(self, scorer):
        fd = make_fundamentals(debt_to_equity=-1.0)
        universe = make_universe(5)
        result = scorer.score("AAPL", fd, universe)
        assert "missing_debt_to_equity" in result.flags


# ---------------------------------------------------------------------------
# MomentumScorer
# ---------------------------------------------------------------------------

class TestMomentumScorer:
    @pytest.fixture
    def scorer(self):
        return MomentumScorer()

    def test_returns_dimension_score(self, scorer):
        features = make_features()
        universe = make_universe_features(5)
        result = scorer.score("AAPL", features, universe)
        assert isinstance(result, DimensionScore)
        assert result.name == "momentum"

    def test_score_in_0_100(self, scorer):
        features = make_features()
        universe = make_universe_features(5)
        result = scorer.score("AAPL", features, universe)
        assert 0.0 <= result.score <= 100.0

    def test_confidence_in_0_1(self, scorer):
        features = make_features()
        universe = make_universe_features(5)
        result = scorer.score("AAPL", features, universe)
        assert 0.0 <= result.confidence <= 1.0

    def test_strong_momentum_scores_higher(self, scorer):
        """High momentum_12_1 should produce higher score than low."""
        univ = make_universe_features(10)
        # Add more diverse universe
        for i in range(10):
            univ[f"X{i}"] = make_features(momentum_12_1=-0.10 + 0.05 * i, mom_zscore=-1 + 0.3*i)

        high_mom = make_features(momentum_12_1=0.40, mom_zscore=2.0, rsi_14=70.0)
        low_mom = make_features(momentum_12_1=-0.20, mom_zscore=-2.0, rsi_14=30.0)
        score_high = scorer.score("HIGH", high_mom, univ)
        score_low = scorer.score("LOW", low_mom, univ)
        assert score_high.score >= score_low.score

    def test_missing_features_flagged(self, scorer):
        features = pd.Series({"ret_1d": 0.01})  # only one feature
        universe = make_universe_features(3)
        result = scorer.score("AAPL", features, universe)
        # Should have missing flags for most components
        assert len(result.flags) > 0

    def test_all_missing_features_low_confidence(self, scorer):
        features = pd.Series({})
        universe = make_universe_features(3)
        result = scorer.score("AAPL", features, universe)
        assert result.confidence == 0.0 or len(result.flags) > 0


# ---------------------------------------------------------------------------
# MacroFitScorer
# ---------------------------------------------------------------------------

class TestMacroFitScorer:
    @pytest.fixture
    def scorer(self):
        return MacroFitScorer()

    def test_returns_dimension_score(self, scorer):
        fd = make_fundamentals(sector="technology")
        macro = make_macro()
        result = scorer.score("AAPL", fd, macro, MarketRegime.RISK_ON_BULL)
        assert isinstance(result, DimensionScore)
        assert result.name == "macro_fit"

    def test_score_in_0_100(self, scorer):
        fd = make_fundamentals(sector="technology")
        macro = make_macro()
        result = scorer.score("AAPL", fd, macro, MarketRegime.RISK_ON_BULL)
        assert 0.0 <= result.score <= 100.0

    def test_preferred_sector_scores_above_neutral(self, scorer):
        """Tech in risk_on_bull should score > 50."""
        fd = make_fundamentals(sector="technology")
        macro = make_macro(vix=15.0)
        result = scorer.score("AAPL", fd, macro, MarketRegime.RISK_ON_BULL)
        assert result.score > 50.0

    def test_penalized_sector_scores_below_neutral(self, scorer):
        """Utilities in risk_on_bull should score < 50."""
        fd = make_fundamentals(sector="utilities")
        macro = make_macro(vix=15.0)
        result = scorer.score("XLU", fd, macro, MarketRegime.RISK_ON_BULL)
        assert result.score < 50.0

    def test_vix_spike_penalizes_tech(self, scorer):
        """High VIX should penalize tech sector."""
        fd = make_fundamentals(sector="technology")
        macro_low_vix = make_macro(vix=15.0)
        macro_high_vix = make_macro(vix=45.0)
        score_low = scorer.score("AAPL", fd, macro_low_vix, MarketRegime.RISK_ON_BULL)
        score_high = scorer.score("AAPL", fd, macro_high_vix, MarketRegime.RISK_ON_BULL)
        assert score_high.score < score_low.score

    def test_high_vix_extreme_flag(self, scorer):
        fd = make_fundamentals(sector="technology")
        macro = make_macro(vix=50.0)
        result = scorer.score("AAPL", fd, macro, MarketRegime.RISK_ON_BULL)
        assert "high_vix_penalty_extreme" in result.flags

    def test_unknown_regime_neutral(self, scorer):
        fd = make_fundamentals(sector="technology")
        macro = make_macro()
        result = scorer.score("AAPL", fd, macro, MarketRegime.UNKNOWN)
        assert abs(result.score - 50.0) < 1e-9

    def test_missing_sector_lower_confidence(self, scorer):
        fd = make_fundamentals(sector=None)
        macro = make_macro()
        result = scorer.score("AAPL", fd, macro, MarketRegime.RISK_ON_BULL)
        assert result.confidence <= 0.5

    def test_healthcare_preferred_in_bear(self, scorer):
        fd = make_fundamentals(sector="healthcare")
        macro = make_macro(vix=18.0)
        result = scorer.score("JNJ", fd, macro, MarketRegime.RISK_OFF_BEAR)
        assert result.score > 50.0

    def test_stagflation_prefers_energy(self, scorer):
        fd = make_fundamentals(sector="energy")
        macro = make_macro()
        result = scorer.score("XOM", fd, macro, MarketRegime.STAGFLATION)
        assert result.score > 50.0

    def test_all_regimes_produce_valid_scores(self, scorer):
        fd = make_fundamentals(sector="technology")
        macro = make_macro()
        for regime in MarketRegime:
            result = scorer.score("AAPL", fd, macro, regime)
            assert 0.0 <= result.score <= 100.0


# ---------------------------------------------------------------------------
# CapitalEfficiencyScorer
# ---------------------------------------------------------------------------

class TestCapitalEfficiencyScorer:
    @pytest.fixture
    def scorer(self):
        return CapitalEfficiencyScorer()

    def test_returns_dimension_score(self, scorer):
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, universe)
        assert isinstance(result, DimensionScore)
        assert result.name == "capital_efficiency"

    def test_score_in_0_100(self, scorer):
        fd = make_fundamentals()
        universe = make_universe()
        result = scorer.score("AAPL", fd, universe)
        assert 0.0 <= result.score <= 100.0

    def test_efficient_firm_scores_higher(self, scorer):
        universe = make_universe(10)
        efficient = make_fundamentals(roic=0.40, operating_cash_flow=200_000.0, market_cap=1_000_000.0)
        inefficient = make_fundamentals(roic=0.02, operating_cash_flow=5_000.0, market_cap=1_000_000.0)
        score_eff = scorer.score("EFF", efficient, universe)
        score_ineff = scorer.score("INEFF", inefficient, universe)
        assert score_eff.score >= score_ineff.score

    def test_missing_ocf_flags_missing(self, scorer):
        fd = make_fundamentals(operating_cash_flow=None)
        universe = make_universe(5)
        result = scorer.score("AAPL", fd, universe)
        assert "missing_asset_turnover" in result.flags or "missing_ocf_to_market_cap" in result.flags

    def test_zero_market_cap_flagged(self, scorer):
        fd = make_fundamentals(market_cap=0.0)
        universe = make_universe(5)
        result = scorer.score("AAPL", fd, universe)
        # Should handle gracefully without raising
        assert isinstance(result, DimensionScore)

    def test_all_missing_zero_confidence(self, scorer):
        fd = make_fundamentals(roic=None, operating_cash_flow=None, market_cap=None)
        universe = make_universe(5)
        result = scorer.score("EMPTY", fd, universe)
        assert result.confidence == 0.0
